"""
The tables ingestion fills: documents, their pages, the chunks cut from each
page, and one embedding per chunk and embedding model.

Only ingestion writes these. Retrieval reads them. The tables themselves are
created by the migrations in ``migrations/``, which must be changed together
with this module.
"""

from datetime import date

from pgvector.sqlalchemy import Vector
from sqlalchemy import CheckConstraint, Column, Index, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import TSVECTOR
from sqlmodel import Field, SQLModel

# BGE-M3 and multilingual-e5 are both 1024-dimensional, so one vector column
# serves both (ADR 4).
EMBEDDING_DIMENSIONS = 1024

PDF = "pdf"
SPREADSHEET = "spreadsheet"


class Document(SQLModel, table=True):
    """One file of the corpus. Its id is the one the sources manifest gives it."""

    __table_args__ = (
        CheckConstraint("kind IN ('pdf', 'spreadsheet')", name="document_kind_known"),
        CheckConstraint(
            "title_en IS NOT NULL OR title_ar IS NOT NULL", name="document_has_a_title"
        ),
    )

    # Stable across re-ingestion: eval items and citations point at it.
    id: str = Field(primary_key=True)
    title_en: str | None = None
    title_ar: str | None = None
    kind: str
    publisher: str | None = None
    publication_date: date | None = None
    origin_url: str | None = None
    # SHA-256 of the file the pages were read from.
    checksum: str


class Page(SQLModel, table=True):
    """One physical page of a PDF document."""

    __table_args__ = (
        UniqueConstraint("document_id", "number", name="page_once_per_document"),
        CheckConstraint("number >= 1", name="page_number_from_one"),
        CheckConstraint(
            "extraction_grade IN ('usable', 'empty', 'scanned', 'unexpected_script', 'reversed')",
            name="page_extraction_grade_known",
        ),
    )

    id: int | None = Field(default=None, primary_key=True)
    # No index of its own: the unique constraint starts with this column.
    document_id: str = Field(foreign_key="document.id", ondelete="CASCADE")
    # Position in the file, from 1. This identifies the page; the label does
    # not (ADR 1).
    number: int
    # What the document calls the page ("iv", "12"). For display only.
    label: str | None = None
    # Paragraphs separated by a blank line, after Unicode NFKC. Shown to
    # people and to the chat model. Chunk offsets index into this.
    text: str
    # The same text as search reads it (`app.ingestion.text.normalise`):
    # no diacritics or tatweel, one alef, Western digits.
    normalised_text: str
    # Whether the text is usable (`app.ingestion.grade`). A document with a
    # failing page gets no chunks, and so is not in the corpus (ADR 8).
    extraction_grade: str


class Chunk(SQLModel, table=True):
    """A run of text from exactly one page: the unit that is searched."""

    __table_args__ = (
        CheckConstraint(
            "start_offset >= 0 AND end_offset > start_offset", name="chunk_offsets_in_order"
        ),
        CheckConstraint("language IN ('ar', 'en', 'mixed')", name="chunk_language_known"),
        # The full-text search of retrieval.
        Index("ix_chunk_search_vector", "search_vector", postgresql_using="gin"),
    )

    id: int | None = Field(default=None, primary_key=True)
    page_id: int = Field(foreign_key="page.id", ondelete="CASCADE", index=True)
    # Character offsets into the page's text: text == page.text[start:end].
    start_offset: int
    end_offset: int
    text: str
    # The nearest heading at or before the chunk, for the embedding input.
    heading: str | None = None
    # Arabic, English or mixed, by the script of its words.
    language: str
    # The normalised text as full-text search sees it: its Arabic words
    # under the Arabic configuration, the rest under the English one (both
    # settings), stemmed and without stop words. Written by the chunk stage
    # in SQL, never from a Python value (`app.ingestion.chunk`).
    search_vector: str | None = Field(default=None, sa_column=Column(TSVECTOR, nullable=False))


class Embedding(SQLModel, table=True):
    """The vector of one chunk under one embedding model (ADR 4)."""

    __table_args__ = (
        # The nearest-neighbour search of retrieval. One index per model:
        # vectors of two models must not be neighbours in one graph, so a
        # second model gets an index of its own, here and in a migration.
        Index(
            "ix_embedding_vector_bge_m3",
            "vector",
            postgresql_using="hnsw",
            postgresql_ops={"vector": "vector_cosine_ops"},
            postgresql_where=text("model = 'BAAI/bge-m3'"),
        ),
    )

    chunk_id: int = Field(foreign_key="chunk.id", ondelete="CASCADE", primary_key=True)
    # The embedding model's name, as in the settings.
    model: str = Field(primary_key=True)
    vector: list[float] = Field(sa_column=Column(Vector(EMBEDDING_DIMENSIONS), nullable=False))
