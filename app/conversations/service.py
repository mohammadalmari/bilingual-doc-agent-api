"""
Conversations: what earlier turns a follow-up is read against, keeping each
turn once it is answered, and reading conversations back.

A conversation exists once its first question is answered: a question that
ends in an `error` leaves nothing behind, and one asked without a thread id
that ends in an `error` makes no conversation.
"""

import uuid
from dataclasses import dataclass
from datetime import datetime

from pydantic import TypeAdapter
from sqlalchemy import func, update
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.agent.rewrite import PastTurn
from app.answering.events import Citation, FinalEvent, Report, Sentence
from app.conversations.models import Conversation, Turn

# The turns a follow-up is read against: the latest ones. A follow-up leans
# on the last question or two; older turns only lengthen the prompt.
HISTORY_TURNS = 5

_SENTENCES = TypeAdapter(list[Sentence])
_CITATIONS = TypeAdapter(list[Citation])


class ConversationNotFoundError(Exception):
    """No conversation has this thread id."""


async def history(session: AsyncSession, thread_id: uuid.UUID) -> list[PastTurn]:
    """
    The latest turns of a conversation, oldest first, for reading a
    follow-up. `ConversationNotFoundError` when there is no such conversation.
    """
    if await session.get(Conversation, thread_id) is None:
        raise ConversationNotFoundError(thread_id)
    latest = await session.exec(
        select(Turn)
        .where(Turn.conversation_id == thread_id)
        .order_by(col(Turn.position).desc())
        .limit(HISTORY_TURNS)
    )
    return [PastTurn(question=turn.question, answer=turn.answer) for turn in reversed(latest.all())]


async def record_turn(
    session: AsyncSession, thread_id: uuid.UUID | None, question: str, final: FinalEvent
) -> uuid.UUID:
    """
    Keep an answered question as the next turn of its conversation, or of a
    new one when `thread_id` is None, and commit. Gives the thread id.
    """
    if thread_id is None:
        conversation = Conversation()
        session.add(conversation)
        await session.flush()
        position = 1
    else:
        # Locked, so that two questions answered at once on one thread
        # cannot both take the same position.
        locked = await session.exec(
            select(Conversation).where(Conversation.id == thread_id).with_for_update()
        )
        conversation = locked.one_or_none()
        if conversation is None:
            # Deleted while the question was answered.
            raise ConversationNotFoundError(thread_id)
        last = await session.exec(
            select(func.max(Turn.position)).where(Turn.conversation_id == thread_id)
        )
        position = (last.one() or 0) + 1
        await session.exec(
            update(Conversation)
            .where(col(Conversation.id) == thread_id)
            .values(updated_at=func.now())
        )
    session.add(
        Turn(
            conversation_id=conversation.id,
            position=position,
            question=question,
            answer=final.answer,
            refusal=final.refusal,
            sentences=[sentence.model_dump(mode="json") for sentence in final.sentences],
            citations=[citation.model_dump(mode="json") for citation in final.citations],
            report=None if final.report is None else final.report.model_dump(mode="json"),
        )
    )
    await session.commit()
    return conversation.id


@dataclass(frozen=True)
class ConversationSummary:
    """A conversation as a list shows it."""

    thread_id: uuid.UUID
    # Its first question, as asked.
    title: str
    turns: int
    created_at: datetime
    updated_at: datetime


async def list_conversations(session: AsyncSession, limit: int) -> list[ConversationSummary]:
    """The conversations, the one with the latest turn first."""
    first = (
        select(Turn.question)
        .where(Turn.conversation_id == Conversation.id, Turn.position == 1)
        .scalar_subquery()
    )
    turns = (
        select(func.count())
        .select_from(Turn)
        .where(Turn.conversation_id == Conversation.id)
        .scalar_subquery()
    )
    rows = await session.exec(
        select(Conversation, first, turns)
        .order_by(col(Conversation.updated_at).desc(), col(Conversation.id))
        .limit(limit)
    )
    return [
        ConversationSummary(
            thread_id=conversation.id,
            title=title or "",
            turns=count,
            created_at=_set(conversation.created_at),
            updated_at=_set(conversation.updated_at),
        )
        for conversation, title, count in rows.all()
    ]


@dataclass(frozen=True)
class RecordedTurn:
    """One turn as it was answered."""

    position: int
    question: str
    answer: str
    refusal: bool
    sentences: list[Sentence]
    citations: list[Citation]
    report: Report | None
    asked_at: datetime


@dataclass(frozen=True)
class RecordedConversation:
    thread_id: uuid.UUID
    created_at: datetime
    updated_at: datetime
    turns: list[RecordedTurn]


async def find_conversation(session: AsyncSession, thread_id: uuid.UUID) -> RecordedConversation:
    """A conversation with all its turns, in order, or `ConversationNotFoundError`."""
    conversation = await session.get(Conversation, thread_id)
    if conversation is None:
        raise ConversationNotFoundError(thread_id)
    turns = await session.exec(
        select(Turn).where(Turn.conversation_id == thread_id).order_by(col(Turn.position))
    )
    return RecordedConversation(
        thread_id=conversation.id,
        created_at=_set(conversation.created_at),
        updated_at=_set(conversation.updated_at),
        turns=[
            RecordedTurn(
                position=turn.position,
                question=turn.question,
                answer=turn.answer,
                refusal=turn.refusal,
                sentences=_SENTENCES.validate_python(turn.sentences),
                citations=_CITATIONS.validate_python(turn.citations),
                report=None if turn.report is None else Report.model_validate(turn.report),
                asked_at=_set(turn.created_at),
            )
            for turn in turns.all()
        ],
    )


def _set(moment: datetime | None) -> datetime:
    """A timestamp the database fills in, read back: never None."""
    if moment is None:  # pragma: no cover - the columns are NOT NULL
        raise ValueError("A timestamp the database sets was not read")
    return moment
