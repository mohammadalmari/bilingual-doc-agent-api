"""The question endpoint: the agent's answer over server-sent events."""

from collections.abc import AsyncIterable
from typing import Annotated

from fastapi import APIRouter
from fastapi.sse import EventSourceResponse, ServerSentEvent
from pydantic import BaseModel, StringConstraints

from app.agent.graph import answer_question
from app.answering.chat_model import ChatModelDep
from app.core.database import SessionDep
from app.core.settings import SettingsDep
from app.ingestion.embedder import EmbedderDep
from app.ingestion.text import FullTextConfigurations
from app.retrieval.reranker import RerankerDep

# A question is a sentence or two. The limit is what keeps one request from
# making the embedder and the chat model read a megabyte.
MAX_QUESTION_CHARACTERS = 2000

router = APIRouter(prefix="/questions", tags=["questions"])


class QuestionRequest(BaseModel):
    question: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_CHARACTERS),
    ]


@router.post("", response_class=EventSourceResponse)
async def ask(
    body: QuestionRequest,
    session: SessionDep,
    embedder: EmbedderDep,
    reranker: RerankerDep,
    chat_model: ChatModelDep,
    settings: SettingsDep,
) -> AsyncIterable[ServerSentEvent]:
    """
    Ask a question about the documents, in Arabic or English.

    The response is a stream of server-sent events, each with JSON data:

    - `status`: the step that is running: `searching` for each search of
      the documents, `querying` for each query of a table found, and
      `answering` once the answer is being written.
    - `token`: a piece of answer text, in order.
    - `citation`: a citation of the sentence just streamed: the passage's
      handle, the document's id and title, the locator (the physical page,
      and the page label the document prints) and a snippet of the passage.
    - `final`: the complete answer as text and as sentences with their
      handles, every citation once, and token usage. It replaces the
      streamed text: a sentence whose citations did not hold is left out.
      `refusal` is true when the documents do not contain the answer:
      `answer` then says so in the language of the question, with no
      sentences and no citations.
    - `error`: the question could not be answered; the message is safe to
      show. Nothing follows it.

    A stream ends with exactly one `final` or one `error`.
    """
    async for event in answer_question(
        body.question,
        session=session,
        embedder=embedder,
        reranker=reranker,
        chat_model=chat_model,
        threshold=settings.reranker_threshold,
        configurations=FullTextConfigurations.from_settings(settings),
        mode=settings.agent_mode,
    ):
        yield ServerSentEvent(event=event.event, data=event)
