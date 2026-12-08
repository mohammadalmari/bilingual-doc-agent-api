"""
A follow-up, read against its conversation: rewritten into a standalone
question before anything is searched, and the language its answer is in.

"And in 2022?" searches for nothing on its own. The model is shown the
conversation's latest turns and the follow-up, and writes the question the
follow-up means ("What was the revenue in 2022?"). Retrieval, the agent and
the answering step all work from that question. The answer's language is
still the follow-up's, as the person wrote it: a model asked to rewrite can
drift into the language of the earlier turns.
"""

import logging
from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, Field, ValidationError

from app.agent.prompt import REWRITE_SCHEMA, build_rewrite_messages
from app.agent.tools import MAX_SEARCH_CHARACTERS
from app.answering.events import Usage
from app.answering.refusal import Language, question_language
from app.answering.service import Reply, StoppedShortError
from app.ingestion.text import word_scripts

logger = logging.getLogger(__name__)

# How much of an earlier answer the model is shown. What a follow-up leans
# on is near the start; a long answer would only lengthen the prompt.
ANSWER_CHARACTERS = 1000


@dataclass(frozen=True)
class PastTurn:
    """An earlier turn of the conversation, as a follow-up is read against it."""

    question: str
    answer: str


class _ModelRewrite(BaseModel):
    """The model's rewrite, as REWRITE_SCHEMA describes it."""

    question: str = Field(min_length=1, max_length=MAX_SEARCH_CHARACTERS)


async def standalone_question(
    follow_up: str, turns: Sequence[PastTurn], chat_model: BaseChatModel
) -> tuple[str, Usage | None]:
    """
    The follow-up as a question that stands without the conversation, and
    what the model's call counted. A reply that is not a question leaves the
    follow-up as it was asked.

    Raises `StoppedShortError` for a reply cut off, and what the model raises.
    """
    reply = Reply()
    structured = chat_model.with_structured_output(REWRITE_SCHEMA, method="json_schema")
    shown = [(turn.question, turn.answer[:ANSWER_CHARACTERS]) for turn in turns]
    latest: object = None
    async for partial in structured.astream(
        build_rewrite_messages(follow_up, shown), config={"callbacks": [reply]}
    ):
        latest = partial
    if (reason := reply.stopped_short()) is not None:
        raise StoppedShortError(reason)
    try:
        rewritten = _ModelRewrite.model_validate(latest).question.strip()
    except ValidationError:
        rewritten = ""
    if not rewritten:
        # Searched as written, the follow-up may still find something.
        logger.warning("The chat model's rewrite of a follow-up was not a question")
        return follow_up, reply.usage()
    return rewritten, reply.usage()


def follow_up_language(follow_up: str, turns: Sequence[PastTurn]) -> Language:
    """
    The language a follow-up is answered in: its own. A follow-up with no
    words to read ("2022?") takes the language of the question before it.
    """
    if word_scripts(follow_up) == (0, 0) and turns:
        return question_language(turns[-1].question)
    return question_language(follow_up)
