"""
The summary cache: one summary per document, chat model and language, as
`summarize_document` wrote it.

`summarize_document` (``app.agent.summary``) reads and writes it.
Re-ingesting a document deletes its rows (`clear_summaries`), and the
database deletes them with the document. The table is created by the
migrations in ``migrations/``, which must be changed together with this
module.
"""

from datetime import datetime
from typing import Any

from sqlalchemy import CheckConstraint, Column, DateTime, Integer, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlmodel import Field, SQLModel, col, delete
from sqlmodel.ext.asyncio.session import AsyncSession


class Summary(SQLModel, table=True):
    """A document's summary, written by one chat model in one language."""

    __table_args__ = (
        UniqueConstraint("document_id", "chat_model", "language", name="summary_once_per_key"),
        CheckConstraint("language IN ('ar', 'en')", name="summary_language_known"),
    )

    id: int | None = Field(default=None, primary_key=True)
    # No index of its own: the unique constraint starts with this column.
    document_id: str = Field(foreign_key="document.id", ondelete="CASCADE")
    # The provider and the model's name, as `chat_model_name` gives them.
    chat_model: str
    # The language of the request it was written for.
    language: str
    # The `final` event's answer, sentences and citations, as they were sent.
    answer: str
    sentences: list[dict[str, Any]] = Field(sa_column=Column(JSONB, nullable=False))
    citations: list[dict[str, Any]] = Field(sa_column=Column(JSONB, nullable=False))
    # The chunks its citations are from. A summary whose chunks are gone was
    # written from text the document no longer has, and is not served.
    chunk_ids: list[int] = Field(sa_column=Column(ARRAY(Integer), nullable=False))
    created_at: datetime | None = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=False, server_default=func.now()),
    )


async def clear_summaries(session: AsyncSession, document_id: str) -> None:
    """Delete the document's cached summaries, in the caller's transaction."""
    await session.exec(delete(Summary).where(col(Summary.document_id) == document_id))
