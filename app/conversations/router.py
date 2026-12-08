"""The conversation endpoints: earlier conversations, listed and fetched."""

import uuid
from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel

from app.answering.events import Citation, Report, Sentence
from app.conversations.service import (
    ConversationNotFoundError,
    find_conversation,
    list_conversations,
)
from app.core.database import SessionDep

router = APIRouter(prefix="/conversations", tags=["conversations"])

_NOT_FOUND = "No conversation has this thread id"

# A page of the list. A web app's side bar shows a few dozen.
DEFAULT_LIMIT = 50
MAX_LIMIT = 100


class ConversationListItem(BaseModel):
    thread_id: uuid.UUID
    # The conversation's first question, as it was asked.
    title: str
    # How many questions it has.
    turns: int
    created_at: datetime
    # When its latest question was answered.
    updated_at: datetime


class TurnDetails(BaseModel):
    # 1 for the first question.
    position: int
    # As the person wrote it: a follow-up as it was sent.
    question: str
    # As the `final` event gave them: the answer, or the refusal's wording;
    # the sentences with their handles; and each citation once.
    answer: str
    refusal: bool
    sentences: list[Sentence]
    citations: list[Citation]
    # A drafted report's sections, as the `final` event gave them; null for
    # an answer or a refusal.
    report: Report | None
    asked_at: datetime


class ConversationDetails(BaseModel):
    thread_id: uuid.UUID
    created_at: datetime
    updated_at: datetime
    turns: list[TurnDetails]


@router.get("")
async def get_conversations(
    session: SessionDep,
    limit: Annotated[
        int, Query(ge=1, le=MAX_LIMIT, description="How many conversations to list.")
    ] = DEFAULT_LIMIT,
) -> list[ConversationListItem]:
    """
    The conversations, the one asked in most recently first: each one's
    thread id, its first question as a title, how many questions it has,
    and when it was started and last asked in.
    """
    summaries = await list_conversations(session, limit)
    return [
        ConversationListItem(
            thread_id=summary.thread_id,
            title=summary.title,
            turns=summary.turns,
            created_at=summary.created_at,
            updated_at=summary.updated_at,
        )
        for summary in summaries
    ]


@router.get("/{thread_id}")
async def get_conversation(thread_id: uuid.UUID, session: SessionDep) -> ConversationDetails:
    """
    A conversation by its thread id, with each of its turns in order: the
    question as asked, the answer, its sentences and citations as the
    `final` event gave them (citations in the stream contract's shape),
    whether it was a refusal, and for a drafted report its sections.

    404 when no conversation has this thread id.
    """
    try:
        conversation = await find_conversation(session, thread_id)
    except ConversationNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, _NOT_FOUND) from error
    return ConversationDetails(
        thread_id=conversation.thread_id,
        created_at=conversation.created_at,
        updated_at=conversation.updated_at,
        turns=[
            TurnDetails(
                position=turn.position,
                question=turn.question,
                answer=turn.answer,
                refusal=turn.refusal,
                sentences=turn.sentences,
                citations=turn.citations,
                report=turn.report,
                asked_at=turn.asked_at,
            )
            for turn in conversation.turns
        ],
    )
