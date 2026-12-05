"""
The answering function: a question in, the events of the stream contract out.

The route streams these events as they are; the eval harness reads the same
ones. The order is fixed: `status` (searching), `status` (answering), then
for each sentence its `token` events followed by its `citation` events, and
last one `final`. An `error` ends the stream instead, at any point.

The model's output is untrusted. A handle is honoured only if it was shown
for this question, whatever else the model writes (ADR 2).
"""

import logging
from collections.abc import AsyncIterator, Iterator, Mapping
from typing import Any, override

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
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
    PageLocator,
    Sentence,
    StatusEvent,
    TokenEvent,
    Usage,
)
from app.answering.prompt import ANSWER_SCHEMA, build_messages
from app.ingestion.embedder import Embedder
from app.retrieval.reranker import Reranker
from app.retrieval.service import Passage, retrieve

logger = logging.getLogger(__name__)

SNIPPET_CHARACTERS = 200

# Shown to people, so they say nothing of what went wrong inside.
FAILED = "Something went wrong while answering. Please try again."
NO_SUPPORTED_ANSWER = "No answer could be supported by the documents."


class _ModelSentence(BaseModel):
    text: str
    handles: list[str]


class _ModelAnswer(BaseModel):
    """The model's finished output, as ANSWER_SCHEMA describes it."""

    sentences: list[_ModelSentence]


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


def _citation(handle: str, passage: Passage) -> Citation:
    return Citation(
        handle=handle,
        document_id=passage.document_id,
        document_title=DocumentTitle(en=passage.title_en, ar=passage.title_ar),
        locator=PageLocator(page=passage.page_number, page_label=passage.page_label),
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
        self.sentences: list[Sentence] = []
        self.citations: dict[str, Citation] = {}

    def grow(self, partial: object) -> Iterator[AnswerEvent]:
        """Events for what `partial` adds. The last sentence stays open."""
        sentences = partial.get("sentences") if isinstance(partial, dict) else None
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
            # Nothing the sentence rests on was shown, so it is not part of
            # the answer. Its text has been streamed; `final` leaves it out.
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
        reason = self.message.response_metadata.get("normalized_finish_reason")
        return reason if isinstance(reason, str) and reason != "stop" else None

    def usage(self) -> Usage | None:
        counted = self.message.usage_metadata if self.message is not None else None
        if counted is None:
            return None
        return Usage(input_tokens=counted["input_tokens"], output_tokens=counted["output_tokens"])


async def answer_question(
    question: str,
    *,
    session: AsyncSession,
    embedder: Embedder,
    reranker: Reranker,
    chat_model: BaseChatModel,
) -> AsyncIterator[AnswerEvent]:
    """
    Answer one question from the corpus, as events of the stream contract.

    Never raises for a failure of the database, the embedder, the re-ranker
    or the model: the failure is logged and the stream ends with an `error`
    event.
    """
    try:
        yield StatusEvent(step="searching")
        passages = make_handles(await retrieve(session, embedder, reranker, question))
        # `retrieve` has ended its transaction, so the connection is back
        # in the pool and does not wait out the model.
        if not passages:
            yield ErrorEvent(message=NO_SUPPORTED_ANSWER)
            return

        yield StatusEvent(step="answering")
        answer = _AnswerInProgress(passages)
        reply = _Reply()
        # The provider's structured output where it has one: the reply is
        # the JSON object itself, streamed as it is written.
        structured = chat_model.with_structured_output(ANSWER_SCHEMA, method="json_schema")
        latest: object = None
        async for latest in structured.astream(
            build_messages(question, passages), config={"callbacks": [reply]}
        ):
            for event in answer.grow(latest):
                yield event
        # A reply that was cut off still parses, as far as it got. It is not
        # an answer: the part that is missing may be a sentence's handles.
        if (reason := reply.stopped_short()) is not None:
            logger.error("The chat model stopped before finishing its answer: %s", reason)
            yield ErrorEvent(message=FAILED)
            return
        # Raises for output that is not the schema's shape.
        for event in answer.end(_ModelAnswer.model_validate(latest)):
            yield event

        if not answer.sentences:
            yield ErrorEvent(message=NO_SUPPORTED_ANSWER)
            return
        yield FinalEvent(
            answer=" ".join(sentence.text for sentence in answer.sentences),
            sentences=answer.sentences,
            citations=list(answer.citations.values()),
            usage=reply.usage(),
        )
    except Exception:
        # Whatever failed, the caller is mid-stream: it gets an event it can
        # show, and the reason goes to the log.
        logger.exception("Answering a question failed")
        yield ErrorEvent(message=FAILED)
