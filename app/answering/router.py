"""
The question endpoint: the agent's answer over server-sent events, each
answered question kept as a turn of its conversation.
"""

import logging
import uuid
from collections.abc import AsyncIterable
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, Field, StringConstraints

from app.agent.graph import FAILED, answer_question
from app.agent.rewrite import PastTurn
from app.answering.chat_model import ChatModelDep, chat_model_name
from app.answering.events import ErrorEvent, FinalEvent
from app.conversations.service import ConversationNotFoundError, history, record_turn
from app.core.database import SessionDep
from app.core.settings import SettingsDep
from app.core.tracing import TracerDep
from app.ingestion.embedder import EmbedderDep
from app.ingestion.text import FullTextConfigurations
from app.retrieval.reranker import RerankerDep

# A question is a sentence or two. The limit is what keeps one request from
# making the embedder and the chat model read a megabyte.
MAX_QUESTION_CHARACTERS = 2000

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/questions", tags=["questions"])

NO_CONVERSATION = "No conversation has this thread id"


class QuestionRequest(BaseModel):
    question: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARACTERS),
    ]
    thread_id: uuid.UUID | None = Field(
        default=None,
        description=(
            "The conversation to continue, from an earlier answer's `final` event. "
            "Without one, the question starts a new conversation."
        ),
    )


async def _earlier_turns(body: QuestionRequest, session: SessionDep) -> list[PastTurn]:
    """The turns a follow-up is read against; none for a new conversation."""
    if body.thread_id is None:
        return []
    try:
        turns = await history(session, body.thread_id)
    except ConversationNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, NO_CONVERSATION) from error
    # Not held open while the model rewrites the follow-up.
    await session.rollback()
    return turns


EarlierTurnsDep = Annotated[list[PastTurn], Depends(_earlier_turns)]


@router.post("", response_class=EventSourceResponse)
async def ask(
    body: QuestionRequest,
    session: SessionDep,
    earlier: EarlierTurnsDep,
    embedder: EmbedderDep,
    reranker: RerankerDep,
    chat_model: ChatModelDep,
    settings: SettingsDep,
    tracer: TracerDep,
) -> AsyncIterable[ServerSentEvent]:
    """
    Ask a question about the documents, in Arabic or English.

    Send `thread_id` from an earlier answer to ask a follow-up in that
    conversation ("and in 2022?"): it is read against the conversation's
    latest turns, and answered in the language it is written in. Without
    `thread_id` the question starts a new conversation. 404 when no
    conversation has the `thread_id` sent.

    The response is a stream of server-sent events, each with JSON data:

    - `status`: the step that is running: `searching` for each search of
      the documents, `querying` for each query of a table found,
      `summarizing` for each run of a document's pages read for a summary
      (with `done` and `total`, pages read so far and pages in all; null
      for the other steps), and `answering` once the answer is being
      written.
    - `token`: a piece of answer text, in order.
    - `citation`: a citation of the sentence just streamed: the passage's
      handle, the document's id and title, the locator (the physical page,
      and the page label the document prints) and a snippet of the passage.
    - `final`: the complete answer as text and as sentences with their
      handles, every citation once, and token usage. It replaces the
      streamed text: a sentence whose citations did not hold is left out.
      `refusal` is true when the documents do not contain the answer:
      `answer` then says so in the language of the question, with no
      sentences and no citations. `thread_id` is the conversation the
      question and its answer are now kept in: send it with the next
      question to continue the conversation.
    - `error`: the question could not be answered; the message is safe to
      show. Nothing follows it.

    Asked for a report on a topic ("Write a report on ..."), the answer is
    a report: a `searching` status for each section's search, and each
    paragraph streamed with its citations once checked. `final.answer` is
    the report's Markdown, `final.sentences` its paragraphs, and
    `final.report` its sections, each a heading and its cited paragraphs.
    A section the documents do not support is left out; with none left,
    the answer is a refusal. `report` is null for any other answer. Only
    with free tool choice (`FASTAPI_AGENT_MODE=tools`); with the router a
    report request is answered as a question.

    Asked for a summary of one document ("Summarise the water authority's
    annual report"), the answer is that document's summary, each sentence
    cited to its page: a `searching` status for finding the document, a
    `summarizing` status for each run of its pages, then the summary as an
    answer is sent. The document is the one whose passage best matches the
    name given; with none close enough, the answer is a refusal. A summary
    is kept per document, chat model and language, so the same request
    again is sent at once, until the document is re-ingested. Only with
    free tool choice; with the router a summary request is answered as a
    question.

    A stream ends with exactly one `final` or one `error`. A question that
    ends in an `error` is not kept: without `thread_id`, no conversation is
    started.
    """
    # One trace per question, when tracing is on.
    with tracer.question(body.question) as trace:
        async for event in answer_question(
            body.question,
            session=session,
            embedder=embedder,
            reranker=reranker,
            chat_model=chat_model,
            threshold=settings.reranker_threshold,
            name_threshold=settings.document_name_threshold,
            configurations=FullTextConfigurations.from_settings(settings),
            mode=settings.agent_mode,
            history=earlier,
            chat_model_name=chat_model_name(settings),
        ):
            if isinstance(event, FinalEvent):
                try:
                    thread_id = await record_turn(session, body.thread_id, body.question, event)
                except Exception:
                    logger.exception("Keeping an answered question in its conversation failed")
                    failed = ErrorEvent(message=FAILED)
                    trace.finish({"error": FAILED}, failed=True)
                    yield ServerSentEvent(event=failed.event, data=failed)
                    return
                event = event.model_copy(update={"thread_id": thread_id})
                trace.finish(
                    {"answer": event.answer, "refusal": event.refusal, "thread_id": str(thread_id)}
                )
            elif isinstance(event, ErrorEvent):
                trace.finish({"error": event.message}, failed=True)
            yield ServerSentEvent(event=event.event, data=event)
