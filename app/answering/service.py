"""
Answering: passages in, the events of the stream contract out.

The agent (``app.agent``) finds the passages, with `search_documents` and
`query_table`, and hands them here under their passage handles. What is here
turns them into an answer: the events `token`, `citation` and `final`, in
that order for each sentence, and last one `final`. The route streams them;
the eval harness reads the same ones.

The model's output is untrusted. A handle is honoured only if it was shown
for this question, whatever else the model writes (ADR 2).

A question the documents do not answer ends in a `final` that is a refusal,
from one of three places: no passage reaches the re-ranker threshold (the
answer model is not called), the model says the passages do not answer it,
or a sentence is still without a shown handle after one retry.

`query_passage` is the table path for one table passage: the model writes
one query from the table's columns and first rows, `query_table` checks and
runs it, and what it returns becomes a passage located at the rows it came
from: a spreadsheet table's at its sheet and those rows, a PDF table's at its
page. The fixed router uses it; with free tool choice the agent writes its
queries itself.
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
from app.answering.refusal import Language, refusal
from app.retrieval.service import Passage, SheetLocation
from app.tables.query import (
    CatalogueEntry,
    TableQueryFailedError,
    TableQueryRejectedError,
    TableResult,
    catalogue_entry,
    query_table,
)
from app.tables.rows import table_rows

logger = logging.getLogger(__name__)

SNIPPET_CHARACTERS = 200


class _ModelSentence(BaseModel):
    text: str
    handles: list[str]


class _ModelAnswer(BaseModel):
    """The model's finished output, as ANSWER_SCHEMA describes it."""

    answerable: bool
    sentences: list[_ModelSentence]


class StoppedShortError(Exception):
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


def cite(handle: str, passage: Passage) -> Citation:
    """What a handle shown for this question stands for: its passage's document and place."""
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

    def __init__(
        self, passages: Mapping[str, Passage], citing: Mapping[str, Passage] | None = None
    ) -> None:
        self._passages = passages
        # What a shown handle is cited as: the passage itself, unless what
        # the model was shown under it was written from another (a summary's
        # notes, from a chunk of the document).
        self._citing = passages if citing is None else citing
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
            citation = cite(handle, self._citing[handle])
            self.citations.setdefault(handle, citation)
            yield CitationEvent(**citation.model_dump())


class Reply(BaseCallbackHandler):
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

    Raises `StoppedShortError` for a reply that ended early, and a validation
    error for one that is not the schema's shape.
    """
    reply = Reply()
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
        raise StoppedShortError(reason)
    for event in answer.end(_ModelAnswer.model_validate(latest)):
        yield event
    answer.usage = reply.usage()


class _ModelQuery(BaseModel):
    """The model's query for the table path, as QUERY_SCHEMA describes it."""

    sql: str


# How many of a table's rows the model is shown to write its query from.
SAMPLE_ROWS = 5


async def query_passage(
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

    reply = Reply()
    structured = chat_model.with_structured_output(QUERY_SCHEMA, method="json_schema")
    latest: object = None
    messages = build_query_messages(question, table, first_rows)
    async for partial in structured.astream(messages, config={"callbacks": [reply]}):
        # Only the whole query is of use; it is not streamed.
        latest = partial
    if (reason := reply.stopped_short()) is not None:
        raise StoppedShortError(reason)
    statement = _ModelQuery.model_validate(latest).sql
    try:
        # Only the table the model was shown: the locator is that table's.
        result = await query_table(session, statement, only={table.name})
    except (TableQueryRejectedError, TableQueryFailedError) as failure:
        # The model's query, not the person's question: logged in full.
        logger.warning("The table query was not run (%s): %s", failure, statement)
        return None, reply.usage()
    return passage_located(passage, result, table), reply.usage()


def total_usage(usages: Sequence[Usage | None]) -> Usage | None:
    """
    What every call counted: None if one of them did not count, or if no
    model was called.
    """
    if not usages or any(usage is None for usage in usages):
        return None
    counted = [usage for usage in usages if usage is not None]
    return Usage(
        input_tokens=sum(usage.input_tokens for usage in counted),
        output_tokens=sum(usage.output_tokens for usage in counted),
    )


def passage_located(passage: Passage, result: TableResult, table: CatalogueEntry) -> Passage:
    """What a query of a table passage's table returned, as a passage located at its rows."""
    # A PDF table's rows are all on its page, where its passage already is.
    located = (
        SheetLocation(sheet=table.sheet, first_row=result.first_row, last_row=result.last_row)
        if table.sheet is not None
        else passage.location
    )
    return replace(passage, text=result_text(result), location=located)


async def answer_from_passages(
    question: str,
    passages: Mapping[str, Passage],
    chat_model: BaseChatModel,
    *,
    threshold: float,
    usages: list[Usage | None],
    language: Language,
    messages: list[BaseMessage] | None = None,
    citing: Mapping[str, Passage] | None = None,
) -> AsyncIterator[AnswerEvent]:
    """
    The answer from the passages found for the question, under their
    handles: the `answering` status, each sentence's `token` and `citation`
    events, and the `final`. Or, with no passage at the threshold, only a
    refusal, without calling the model.

    `usages` holds what the calls before this one counted (the agent's);
    this step adds its own, and the `final` reports the total. `language`
    is the one the answer, or the refusal, is written in.

    `messages` is the conversation to ask in place of the question's,
    for an answer that is not to a question (a summary); its reply is
    checked the same way. `citing` is what each handle is cited as, when
    that is not the passage shown under it; it must hold every handle in
    `passages`.

    Raises `StoppedShortError` for a reply cut off, and what the model
    raises.
    """
    if not any(passage.score >= threshold for passage in passages.values()):
        # Refusal layer one: nothing found is close enough to the question
        # to answer it from, so the answer model is not asked.
        yield refusal(language, total_usage(usages))
        return

    yield StatusEvent(step="answering")
    if messages is None:
        messages = build_messages(question, passages, language)
    answer = _AnswerInProgress(passages, citing)
    async for event in _ask_model(chat_model, messages, answer):
        yield event
    usages.append(answer.usage)

    if answer.answerable and not answer.supported and answer.output is not None:
        # One retry (ADR 2). Not streamed: its text would be added to the
        # first reply's in the client, and `final` replaces both.
        previous = answer.output.model_dump_json()
        answer = _AnswerInProgress(passages, citing)
        async for _ in _ask_model(chat_model, build_retry(messages, previous), answer):
            pass
        usages.append(answer.usage)

    if not answer.supported:
        # Refusal layer two, or a sentence still without a citation.
        yield refusal(language, total_usage(usages))
        return
    yield FinalEvent(
        refusal=False,
        answer=" ".join(sentence.text for sentence in answer.sentences),
        sentences=answer.sentences,
        citations=list(answer.citations.values()),
        usage=total_usage(usages),
    )
