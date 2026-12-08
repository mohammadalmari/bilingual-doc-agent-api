"""
The tables of conversations: one row per conversation, under its thread id,
and one per turn, in the order they were asked.

A turn keeps its citations as the answer gave them (document id, title,
locator, snippet), not as references to chunks: re-ingesting a document
replaces its chunks, and a conversation must still show what was cited.

The question endpoint writes these; the conversation endpoints read them.
The tables themselves are created by the migrations in ``migrations/``,
which must be changed together with this module.
"""

import uuid
from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, Column, DateTime, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, SQLModel


class Conversation(SQLModel, table=True):
    """A conversation: the questions asked under one thread id."""

    # Made by the server, random: a thread id cannot be guessed from another.
    id: uuid.UUID = Field(default_factory=uuid.uuid4, primary_key=True)
    created_at: datetime | None = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=False, server_default=func.now()),
    )
    # When its last turn was added: conversations are listed by it.
    updated_at: datetime | None = Field(
        default=None,
        sa_column=Column(
            DateTime(timezone=True), nullable=False, server_default=func.now(), index=True
        ),
    )


class Turn(SQLModel, table=True):
    """One question of a conversation and the answer it got."""

    __table_args__ = (
        UniqueConstraint("conversation_id", "position", name="turn_once_per_position"),
        CheckConstraint("position >= 1", name="turn_position_from_one"),
    )

    id: int | None = Field(default=None, primary_key=True)
    # No index of its own: the unique constraint starts with this column.
    conversation_id: uuid.UUID = Field(foreign_key="conversation.id", ondelete="CASCADE")
    # 1 for the conversation's first question.
    position: int
    # As the person wrote it: a follow-up stays a follow-up here.
    question: str
    # The `final` event's answer: the answer's text, or the refusal.
    answer: str
    refusal: bool
    # The `final` event's sentences and citations, as the stream gave them.
    sentences: list[dict[str, Any]] = Field(sa_column=Column(JSONB, nullable=False))
    citations: list[dict[str, Any]] = Field(sa_column=Column(JSONB, nullable=False))
    # The `final` event's report, for a drafted report; null for an answer.
    report: dict[str, Any] | None = Field(default=None, sa_column=Column(JSONB, nullable=True))
    created_at: datetime | None = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=False, server_default=func.now()),
    )
