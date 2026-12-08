"""
The answering function: a question in, the events of the stream contract out.

The route streams these events as they are; the eval harness reads the same
ones. The order is fixed: `status` (searching), `status` (answering), then
for each sentence its `token` events followed by its `citation` events, and
last one `final`. An `error` ends the stream instead, at any point.

The model's output is untrusted. A handle is honoured only if it was shown
for this question, whatever else the model writes (ADR 2).

A question the documents do not answer ends in a `final` that is a refusal,
from one of three places: no passage reaches the re-ranker threshold (the
model is not called), the model says the passages do not answer it, or a
sentence is still without a shown handle after one retry.

The table path. When the best passage is an extracted table's, the question
is taken to be one the table's data answers, a figure or a comparison: a
fixed rule, until an agent chooses (ticket 17). A `status` (querying) comes
between searching and answering. The model writes one query, `query_table`
checks and runs it, and what it returns takes the table passage's place
under the same handle, located at the rows it came from: a spreadsheet
table's at its sheet and those rows, a PDF table's at its page. A query that is
refused or fails leaves the passages as they were, and the question is
answered from them.
"""

import logging
from collections.abc import AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any, override

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, LLMResult
from pydantic import BaseModel
from sqlmodel.ext.asyncio.session import AsyncSession

from app.answering.events import (
    AnswerEvent,
    Citation,
    CitationEvent,
    DocumentTitle,
    ErrorEvent,
    FinalEvent,
    Locator,
    PageLocator,
    Sentence,
    SheetLocator,
    StatusEvent,
    TokenEvent,
    Usage,
)
from app.answering.prompt import (
    ANSWER_SCHEMA,
    QUERY_SCHEMA,
    build_messages,
    build_query_messages,
    build_retry,
    result_text,
)
from app.answering.refusal import refusal
from app.ingestion.embedder import Embedder
from app.ingestion.text import FullTextConfigurations
from app.retrieval.reranker import Reranker
from app.retrieval.service import Passage, SheetLocation, retrieve
from app.tables.query import (
    TableQueryFailedError,
    TableQueryRejectedError,
    catalogue_entry,
    query_table,
)
from app.tables.rows import table_rows

logger = logging.getLogger(__name__)

SNIPPET_CHARACTERS = 200

# Shown to people, so they say nothing of what went wrong inside.
FAILED = "Something went wrong while answering. Please try again."


class _ModelSentence(BaseModel):
    text: str
    handles: list[str]


class _ModelAnswer(BaseModel):
    """The model's finished output, as ANSWER_SCHEMA describes it."""

    answerable: bool
    sentences: list[_ModelSentence]


class _StoppedShortError(Exception):
    """The model's reply ended before the answer did."""


def make_handles(passages: list[Passage]) -> dict[str, Passage]:
    """Label the passages P1, P2, ... for one question, best first."""
    return {f"P{position}": passage for position, passage in enumerate(passages, start=1)}


def snippet(text: str) -> str:
    """The start of a passage, cut between words, for a citation's preview."""
    if len(text) <= SNIPPET_CHARACTERS:
        return text
    cut = text[:SNIPPET_CHARACTERS]
    # Back to the last whole word, unless the text has no spaces to cut at.
    if not text[SNIPPET_CHARACTERS].isspace() and any(c.isspace() for c in cut):
        cut = cut[: max(i for i, c in enumerate(cut) if c.isspace())]
    return cut.rstrip() + "…"


def _locator(passage: Passage) -> Locator:
    location = passage.location
    if isinstance(location, SheetLocation):
        return SheetLocator(
            sheet=location.sheet, first_row=location.first_row, last_row=location.last_row
        )
    return PageLocator(page=location.number, page_label=location.label)


def _citation(handle: str, passage: Passage) -> Citation:
    return Citation(
        handle=handle,
        document_id=passage.document_id,
        document_title=DocumentTitle(en=passage.title_en, ar=passage.title_ar),
        locator=_locator(passage),
        snippet=snippet(passage.text),
    )


class _AnswerInProgress:
    """
    Turns the model's growing output into events.

    The output arrives as a longer and longer part of one JSON object. Text
    is passed on as it grows. A sentence's handles are read only once the
    sentence is finished, that is when the next one starts or the output
    ends: before that a handle may be half written.
    """

    def __init__(self, passages: Mapping[str, Passage]) -> None:
        self._passages = passages
        # Sentences finished so far, and how much of the open one was sent.
        self._finished = 0
        self._sent = 0
        # Whether a sentence with text was left with no shown handle.
        self._uncited = False
        self.sentences: list[Sentence] = []
        self.citations: dict[str, Citation] = {}
        # Set once the output has ended.
        self.output: _ModelAnswer | None = None
        self.usage: Usage | None = None

    @property
    def answerable(self) -> bool:
        return self.output is not None and self.output.answerable

    @property
    def supported(self) -> bool:
        """
        Whether there is an answer a reader can check: at least one sentence,
        and none resting on nothing shown. A reply that says the passages do
        not answer has no sentences, so it is never supported.
        """
        return bool(self.sentences) and not self._uncited

    def grow(self, partial: object) -> Iterator[AnswerEvent]:
        """Events for what `partial` adds. The last sentence stays open."""
        if not isinstance(partial, dict):
            return
        # The model has said the passages do not answer the question: what
        # it writes after that is not streamed as if they did.
        if partial.get("answerable") is False:
            return
        sentences = partial.get("sentences")
        if not isinstance(sentences, list):
            return
        for position in range(self._finished, len(sentences)):
            sentence = sentences[position]
            text = sentence.get("text") if isinstance(sentence, dict) else None
            if isinstance(text, str):
                yield from self._send(text)
            if position < len(sentences) - 1:
                handles = sentence.get("handles") if isinstance(sentence, dict) else None
                yield from self._finish(text, handles)

    def end(self, complete: _ModelAnswer) -> Iterator[AnswerEvent]:
        """Events for the output's end: whatever `grow` left open."""
        self.output = complete
        if not complete.answerable:
            return
        for sentence in complete.sentences[self._finished :]:
            yield from self._send(sentence.text)
            yield from self._finish(sentence.text, sentence.handles)

    def _send(self, text: str) -> Iterator[AnswerEvent]:
        new = text[self._sent :]
        if not new:
            return
        # The space between sentences is ours to add: the model writes
        # sentences, not a paragraph.
        separator = " " if self._sent == 0 and self._finished > 0 else ""
        self._sent = len(text)
        yield TokenEvent(text=separator + new)

    def _finish(self, text: object, handles: object) -> Iterator[AnswerEvent]:
        self._finished += 1
        self._sent = 0
        if not isinstance(text, str) or not text.strip():
            return
        shown: list[str] = []
        for handle in handles if isinstance(handles, list) else []:
            # A handle that was not shown for this question is dropped here,
            # however plausible it looks.
            if isinstance(handle, str) and handle in self._passages and handle not in shown:
                shown.append(handle)
        if not shown:
            # Nothing the sentence rests on was shown. Its text has been
            # streamed; the answer is retried, or refused (ADR 2).
            self._uncited = True
            return
        self.sentences.append(Sentence(text=text.strip(), handles=shown))
        for handle in shown:
            citation = _citation(handle, self._passages[handle])
            self.citations.setdefault(handle, citation)
            yield CitationEvent(**citation.model_dump())


class _Reply(BaseCallbackHandler):
    """
    Keeps the model's finished message. The parsed stream carries only the
    answer; the token counts and why the model stopped are on the message.
    """

    # Called on the event loop, so that the message is here when the stream ends.
    run_inline = True

    def __init__(self) -> None:
        self.message: AIMessage | None = None

    @override
    def on_llm_end(self, response: LLMResult, **kwargs: Any) -> None:
        for generations in response.generations:
            for generation in generations:
                if isinstance(generation, ChatGeneration) and isinstance(
                    generation.message, AIMessage
                ):
                    self.message = generation.message

    def stopped_short(self) -> str | None:
        """
        Why the reply is not a whole answer, if it is not: the output limit
        was reached, or the model declined. None for a normal end, and for a
        model that does not say.
        """
        if self.message is None:
            return None
        metadata = self.message.response_metadata
        # Not every integration normalizes the reason; Ollama's own is
        # `done_reason`, "length" for a reply cut off at its limit.
        reason = metadata.get("normalized_finish_reason") or metadata.get("done_reason")
        return reason if isinstance(reason, str) and reason != "stop" else None

    def usage(self) -> Usage | None:
        counted = self.message.usage_metadata if self.message is not None else None
        if counted is None:
            return None
        return Usage(input_tokens=counted["input_tokens"], output_tokens=counted["output_tokens"])


async def _ask_model(
    chat_model: BaseChatModel, messages: list[BaseMessage], answer: _AnswerInProgress
) -> AsyncIterator[AnswerEvent]:
    """
    One call of the model, its reply turned into events as it arrives.

    Raises `_StoppedShortError` for a reply that ended early, and a validation
    error for one that is not the schema's shape.
    """
    reply = _Reply()
    # The provider's structured output where it has one: the reply is the
    # JSON object itself, streamed as it is written.
    structured = chat_model.with_structured_output(ANSWER_SCHEMA, method="json_schema")
    latest: object = None
    async for latest in structured.astream(messages, config={"callbacks": [reply]}):
        for event in answer.grow(latest):
            yield event
    # A reply that was cut off still parses, as far as it got. It is not an
    # answer: the part that is missing may be a sentence's handles.
    if (reason := reply.stopped_short()) is not None:
        raise _StoppedShortError(reason)
    for event in answer.end(_ModelAnswer.model_validate(latest)):
        yield event
    answer.usage = reply.usage()


class _ModelQuery(BaseModel):
    """The model's query for the table path, as QUERY_SCHEMA describes it."""

    sql: str


# How many of a table's rows the model is shown to write its query from.
SAMPLE_ROWS = 5


async def _query_passage(
    question: str, passage: Passage, session: AsyncSession, chat_model: BaseChatModel
) -> tuple[Passage | None, Usage | None]:
    """
    The table path for one table passage: the passage of what the model's
    query returned, located at its rows, and what the model's call counted.
    None for a query that was refused or failed, which is logged.
    """
    if passage.table_id is None:  # pragma: no cover - only a table passage comes here
        return None, None
    table = await catalogue_entry(session, passage.table_id)
    if table is None:
        # Re-ingested since the search; the passage stands as it is.
        return None, None
    first_rows = await table_rows(
        session, table, table.first_row, table.last_row, limit=SAMPLE_ROWS
    )
    # Not held open while the model writes.
    await session.rollback()

    reply = _Reply()
    structured = chat_model.with_structured_output(QUERY_SCHEMA, method="json_schema")
    latest: object = None
    messages = build_query_messages(question, table, first_rows)
    async for partial in structured.astream(messages, config={"callbacks": [reply]}):
        # Only the whole query is of use; it is not streamed.
        latest = partial
    if (reason := reply.stopped_short()) is not None:
        raise _StoppedShortError(reason)
    statement = _ModelQuery.model_validate(latest).sql
    try:
        # Only the table the model was shown: the locator is that table's.
        result = await query_table(session, statement, only=table.name)
    except (TableQueryRejectedError, TableQueryFailedError) as failure:
        # The model's query, not the person's question: logged in full.
        logger.warning("The table query was not run (%s): %s", failure, statement)
        return None, reply.usage()
    # A PDF table's rows are all on its page, where its passage already is.
    located = (
        SheetLocation(sheet=table.sheet, first_row=result.first_row, last_row=result.last_row)
        if table.sheet is not None
        else passage.location
    )
    return replace(passage, text=result_text(result), location=located), reply.usage()


def _total(usages: Sequence[Usage | None]) -> Usage | None:
    """What every call counted, or None if one of them did not count."""
    if any(usage is None for usage in usages):
        return None
    counted = [usage for usage in usages if usage is not None]
    return Usage(
        input_tokens=sum(usage.input_tokens for usage in counted),
        output_tokens=sum(usage.output_tokens for usage in counted),
    )


async def answer_question(
    question: str,
    *,
    session: AsyncSession,
    embedder: Embedder,
    reranker: Reranker,
    chat_model: BaseChatModel,
    threshold: float,
    configurations: FullTextConfigurations,
) -> AsyncIterator[AnswerEvent]:
    """
    Answer one question from the corpus, as events of the stream contract.

    `threshold` is the re-ranker score at least one passage must reach for
    the model to be asked at all. `configurations` are the full-text
    configurations the settings name.

    Never raises for a failure of the database, the embedder, the re-ranker
    or the model: the failure is logged and the stream ends with an `error`
    event.
    """
    try:
        yield StatusEvent(step="searching")
        passages = make_handles(
            await retrieve(session, embedder, reranker, question, configurations=configurations)
        )
        # `retrieve` has ended its transaction, so the connection is back
        # in the pool and does not wait out the model.
        if not any(passage.score >= threshold for passage in passages.values()):
            # Refusal layer one: nothing found is close enough to the
            # question to answer it from, so the model is not asked.
            yield refusal(question)
            return

        usages: list[Usage | None] = []
        best_handle, best = next(iter(passages.items()))
        if best.table_id is not None:
            # The table path: the best passage is an extracted table's.
            yield StatusEvent(step="querying")
            queried, usage = await _query_passage(question, best, session, chat_model)
            usages.append(usage)
            if queried is not None:
                passages = {**passages, best_handle: queried}

        yield StatusEvent(step="answering")
        messages = build_messages(question, passages)
        answer = _AnswerInProgress(passages)
        async for event in _ask_model(chat_model, messages, answer):
            yield event
        usages.append(answer.usage)

        if answer.answerable and not answer.supported and answer.output is not None:
            # One retry (ADR 2). Not streamed: its text would be added to
            # the first reply's in the client, and `final` replaces both.
            previous = answer.output.model_dump_json()
            answer = _AnswerInProgress(passages)
            async for _ in _ask_model(chat_model, build_retry(messages, previous), answer):
                pass
            usages.append(answer.usage)

        if not answer.supported:
            # Refusal layer two, or a sentence still without a citation.
            yield refusal(question, _total(usages))
            return
        yield FinalEvent(
            refusal=False,
            answer=" ".join(sentence.text for sentence in answer.sentences),
            sentences=answer.sentences,
            citations=list(answer.citations.values()),
            usage=_total(usages),
        )
    except _StoppedShortError as stopped:
        logger.error("The chat model stopped before finishing its answer: %s", stopped)
        yield ErrorEvent(message=FAILED)
    except Exception:
        # Whatever failed, the caller is mid-stream: it gets an event it can
        # show, and the reason goes to the log.
        logger.exception("Answering a question failed")
        yield ErrorEvent(message=FAILED)
