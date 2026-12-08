"""
The tables ingestion fills: documents, their pages and sheets, the table
catalogue, the chunks cut from each page or made for each extracted table,
and one embedding per chunk and embedding model.

The extracted tables themselves are not here: each is a table of its own in
the `extracted` schema, made by ingestion (`app.tables.extract`) and listed
in the catalogue (ADR 3).

Only ingestion writes these. Retrieval reads them. The tables themselves are
created by the migrations in ``migrations/``, which must be changed together
with this module.
"""

from datetime import date
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import CheckConstraint, Column, Index, UniqueConstraint, text
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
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


class Sheet(SQLModel, table=True):
    """One worksheet of a spreadsheet document: the spreadsheet's page."""

    __table_args__ = (
        UniqueConstraint("document_id", "position", name="sheet_once_per_document"),
        UniqueConstraint("document_id", "name", name="sheet_name_once_per_document"),
        CheckConstraint("position >= 1", name="sheet_position_from_one"),
    )

    id: int | None = Field(default=None, primary_key=True)
    # No index of its own: the unique constraints start with this column.
    document_id: str = Field(foreign_key="document.id", ondelete="CASCADE")
    # As the workbook names it. A sheet locator names the sheet by this.
    name: str
    # Its place among the workbook's sheets, from 1.
    position: int


class ExtractedTable(SQLModel, table=True):
    """
    The table catalogue: one row per extracted table, saying where it came
    from and what its columns were called in the source (ADR 3).
    """

    __tablename__ = "extracted_table"
    __table_args__ = (
        CheckConstraint("first_row >= 1 AND last_row >= first_row", name="table_rows_in_order"),
        # A table is on a spreadsheet's sheet or on a PDF's page, and a page
        # can hold several, told apart by their place on it.
        CheckConstraint(
            "num_nonnulls(sheet_id, page_id) = 1 AND (page_id IS NULL) = (page_position IS NULL)",
            name="table_on_a_sheet_or_a_page",
        ),
        UniqueConstraint("page_id", "page_position", name="table_once_per_page_position"),
    )

    id: int | None = Field(default=None, primary_key=True)
    document_id: str = Field(foreign_key="document.id", ondelete="CASCADE", index=True)
    # The sheet its rows were read from: with the row range, its locator.
    sheet_id: int | None = Field(
        default=None, foreign_key="sheet.id", ondelete="CASCADE", unique=True
    )
    # Or the PDF page it was found on, which is its locator, and its place
    # among that page's tables, from 1. No index of its own: the unique
    # constraint starts with it.
    page_id: int | None = Field(default=None, foreign_key="page.id", ondelete="CASCADE")
    page_position: int | None = None
    # Its name in the `extracted` schema, which a query names it by.
    name: str = Field(unique=True)
    # Each column in order, as {"name", "header", "type"}: its sanitised
    # name in the table, the header the sheet gives it (Arabic or English,
    # as written), and its SQL type. `source_row` is not listed.
    columns: list[dict[str, Any]] = Field(sa_column=Column(JSONB, nullable=False))
    # The rows its rows came from: as the spreadsheet numbers them, or for
    # a PDF table, as the table finder does, from 1.
    first_row: int
    last_row: int
    row_count: int
    # What search finds it by: its sheet or page, headers and values. The
    # table's chunk is this text.
    description: str


class Chunk(SQLModel, table=True):
    """
    A run of text from exactly one page, or the description of one extracted
    table on a sheet or a page: the unit that is searched.
    """

    __table_args__ = (
        CheckConstraint(
            "start_offset >= 0 AND end_offset > start_offset", name="chunk_offsets_in_order"
        ),
        # A chunk belongs to exactly one page or one sheet (ADR 1). A sheet's
        # chunk is its extracted table's; a page's is its text's or one of
        # its tables'.
        CheckConstraint(
            "num_nonnulls(page_id, sheet_id) = 1 AND (sheet_id IS NULL OR table_id IS NOT NULL)",
            name="chunk_on_a_page_or_a_sheet",
        ),
        CheckConstraint("language IN ('ar', 'en', 'mixed')", name="chunk_language_known"),
        # The full-text search of retrieval.
        Index("ix_chunk_search_vector", "search_vector", postgresql_using="gin"),
    )

    id: int | None = Field(default=None, primary_key=True)
    page_id: int | None = Field(default=None, foreign_key="page.id", ondelete="CASCADE", index=True)
    sheet_id: int | None = Field(
        default=None, foreign_key="sheet.id", ondelete="CASCADE", index=True
    )
    table_id: int | None = Field(
        default=None, foreign_key="extracted_table.id", ondelete="CASCADE", index=True
    )
    # Character offsets into the page's text, text == page.text[start:end],
    # or, for a table's chunk, into the extracted table's description.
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
        Index(
            "ix_embedding_vector_multilingual_e5_large",
            "vector",
            postgresql_using="hnsw",
            postgresql_ops={"vector": "vector_cosine_ops"},
            postgresql_where=text("model = 'intfloat/multilingual-e5-large'"),
        ),
    )

    chunk_id: int = Field(foreign_key="chunk.id", ondelete="CASCADE", primary_key=True)
    # The embedding model's name, as in the settings.
    model: str = Field(primary_key=True)
    vector: list[float] = Field(sa_column=Column(Vector(EMBEDDING_DIMENSIONS), nullable=False))
