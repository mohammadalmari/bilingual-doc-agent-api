"""
Stage two: cut each page's text into chunks, tag each with its language and
index it for full-text search. Each extracted table, of a spreadsheet's
sheet or a PDF's page, becomes one chunk too, of its description, on its
sheet or page, so that search can find the table.

A chunk never leaves its page (ADR 1), so a citation to a chunk is a
citation to one page. A document with a page that failed its extraction
grade gets no chunks: it is not in the corpus (ADR 8). Running the stage
again replaces the chunks, and with them their embeddings; it does not read
the PDF again. `reindex` only parses the chunks again under other full-text
configurations, keeping the chunks and their embeddings.
"""

import re
import unicodedata
from dataclasses import dataclass, field
from itertools import accumulate

from sqlalchemy import ColumnElement, func, insert, literal, type_coerce
from sqlalchemy.dialects.postgresql import REGCONFIG, TSVECTOR
from sqlmodel import col, delete, select, update
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.grade import FAILING
from app.ingestion.models import Chunk, Document, ExtractedTable, Page, Sheet
from app.ingestion.text import (
    FullTextConfigurations,
    chunk_language,
    is_arabic_letter,
    normalise,
    split_scripts,
)

# Chunks are kept to roughly 300-400 tokens so that they fit the 512-token
# limit of the smaller embedding model (ADR 4).
MAX_CHUNK_TOKENS = 400

# Tokens are estimated from the characters, because counting them needs the
# embedding model's tokenizer, and the chunks are shared by every model.
# What one character costs, measured with BGE-M3's tokenizer (multilingual-e5
# has the same vocabulary) and rounded up: an Arabic letter 0.31, a vowel
# mark 1.52 (the tokenizer has few pieces with marks in them), an English
# letter 0.25, and anything else (spaces, digits, punctuation) less than 0.2.
# See "Chunk size" in docs/features/ingestion.md.
_ARABIC_LETTER_TOKENS = 1 / 3
_MARK_TOKENS = 1.6
_LETTER_TOKENS = 1 / 4
_OTHER_TOKENS = 1 / 5


def _character_tokens(character: str) -> float:
    if unicodedata.category(character).startswith("M"):
        return _MARK_TOKENS
    if is_arabic_letter(character):
        return _ARABIC_LETTER_TOKENS
    if character.isalpha():
        return _LETTER_TOKENS
    return _OTHER_TOKENS


def estimated_tokens(text: str) -> float:
    """About how many tokens a text is: a few percent over, on the text it was measured on."""
    return sum(_character_tokens(character) for character in text)


# Where text may be cut, best first: between paragraphs, then after a
# sentence, then between words. The sentence marks include the Arabic
# question mark; the Arabic full stop is the Latin one.
_BOUNDARIES = (
    re.compile(r"\n\s*\n"),
    re.compile(r"(?<=[.!?؟…])\s+"),
    re.compile(r"\s+"),
)

# A paragraph this short that does not end a sentence is taken as a heading.
_MAX_HEADING_CHARACTERS = 80
_SENTENCE_ENDINGS = ".!?؟…:;،؛,"


@dataclass(frozen=True)
class Span:
    """A run of a page's text: text[start:end]."""

    start: int
    end: int


@dataclass(frozen=True)
class _Costs:
    """The estimated tokens of any run of one text, from running totals."""

    text: str
    totals: list[float] = field(init=False)

    def __post_init__(self) -> None:
        costs = (_character_tokens(character) for character in self.text)
        object.__setattr__(self, "totals", [0.0, *accumulate(costs)])

    def fits(self, start: int, end: int) -> bool:
        return self.totals[end] - self.totals[start] <= MAX_CHUNK_TOKENS

    def longest_from(self, start: int, end: int) -> int:
        """Where the longest run from `start` that fits ends; at least one character."""
        stop = start + 1
        while stop < end and self.fits(start, stop + 1):
            stop += 1
        return stop


def split_page(text: str) -> list[Span]:
    """
    Cut a page's text into spans of at most MAX_CHUNK_TOKENS, as estimated.

    Whole paragraphs are packed together while they fit. Only a paragraph
    too long on its own is cut inside, at the best boundary that works.
    """
    return _split(text, _Costs(text), Span(0, len(text)), level=0)


def _split(text: str, costs: _Costs, within: Span, level: int) -> list[Span]:
    spans: list[Span] = []
    current: Span | None = None
    for piece in _pieces(text, within, _BOUNDARIES[level]):
        if current is not None and costs.fits(current.start, piece.end):
            current = Span(current.start, piece.end)
            continue
        if current is not None:
            spans.append(current)
            current = None
        if costs.fits(piece.start, piece.end):
            current = piece
        elif level + 1 < len(_BOUNDARIES):
            spans.extend(_split(text, costs, piece, level + 1))
        else:
            # One unbroken run longer than a chunk: nothing left but length.
            start = piece.start
            while start < piece.end:
                end = costs.longest_from(start, piece.end)
                spans.append(Span(start, end))
                start = end
    if current is not None:
        spans.append(current)
    return spans


def _pieces(text: str, within: Span, boundary: re.Pattern[str]) -> list[Span]:
    """The non-blank runs of `within` between matches of `boundary`."""
    pieces: list[Span] = []
    start = within.start
    for match in boundary.finditer(text, within.start, within.end):
        pieces.append(Span(start, match.start()))
        start = match.end()
    pieces.append(Span(start, within.end))
    return [trimmed for piece in pieces if (trimmed := _trim(text, piece)) is not None]


def _trim(text: str, span: Span) -> Span | None:
    """The span without the whitespace at its ends; None when nothing is left."""
    piece = text[span.start : span.end]
    stripped = piece.strip()
    if not stripped:
        return None
    start = span.start + len(piece) - len(piece.lstrip())
    return Span(start, start + len(stripped))


def find_headings(text: str) -> list[tuple[int, str]]:
    """
    The paragraphs of a page that look like headings, as (offset, text).

    By shape alone, since all that is stored of a page is its text: short,
    and not ending the way a sentence does. Wrong guesses are cheap. A
    heading only prefixes the text given to the embedding model.
    """
    headings: list[tuple[int, str]] = []
    for paragraph in _pieces(text, Span(0, len(text)), _BOUNDARIES[0]):
        content = text[paragraph.start : paragraph.end]
        if len(content) <= _MAX_HEADING_CHARACTERS and content[-1] not in _SENTENCE_ENDINGS:
            headings.append((paragraph.start, content))
    return headings


@dataclass(frozen=True)
class ChunkReport:
    """How many chunks were made, and the documents left out, with why."""

    chunks: int
    # Document id to its failing pages, as (number, grade).
    excluded: dict[str, list[tuple[int, str]]]

    def describe(self) -> str:
        """What the stage did, for the person running it."""
        lines = [f"{self.chunks} chunks"]
        for document_id, pages in self.excluded.items():
            failing = ", ".join(
                f"page {number} {grade.replace('_', ' ')}" for number, grade in pages
            )
            lines.append(f"{document_id}: excluded from the corpus ({failing})")
        return "\n".join(lines)


def search_vector(text: str, configurations: FullTextConfigurations) -> ColumnElement[str]:
    """
    The full-text search vector of a text, as a SQL expression: its
    normalised Arabic words parsed under the Arabic configuration, the rest
    under the English one. The text is bound as a value.
    """
    arabic, other = split_scripts(normalise(text))
    combined = func.to_tsvector(literal(configurations.arabic, REGCONFIG), arabic).op("||")(
        func.to_tsvector(literal(configurations.english, REGCONFIG), other)
    )
    return type_coerce(combined, TSVECTOR)


async def chunk(
    session: AsyncSession,
    document_id: str | None = None,
    *,
    configurations: FullTextConfigurations,
) -> ChunkReport:
    """
    Replace the chunks of one document, or of every document, and commit.
    `configurations` are the full-text configurations the settings name.
    """
    statement = select(Document.id).order_by(col(Document.id))
    if document_id is not None:
        statement = statement.where(Document.id == document_id)
    made = 0
    excluded: dict[str, list[tuple[int, str]]] = {}
    for id_ in (await session.exec(statement)).all():
        made_here, failing = await _chunk_document(session, id_, configurations)
        made += made_here
        if failing:
            excluded[id_] = failing
        await session.commit()
    return ChunkReport(chunks=made, excluded=excluded)


async def reindex(
    session: AsyncSession,
    document_id: str | None = None,
    *,
    configurations: FullTextConfigurations,
) -> int:
    """
    Index the chunks of one document, or of every document, for full-text
    search again under `configurations`, and commit. Returns how many.

    Nothing else changes: the chunks keep their ids, text and embeddings.
    This is how one corpus is compared under two configurations without
    embedding it again (ADR 4).
    """
    statement = select(Chunk.id, Chunk.text).order_by(col(Chunk.id))
    if document_id is not None:
        pages = select(Page.id).where(Page.document_id == document_id)
        sheets = select(Sheet.id).where(Sheet.document_id == document_id)
        statement = statement.where(col(Chunk.page_id).in_(pages) | col(Chunk.sheet_id).in_(sheets))
    chunks = (await session.exec(statement)).all()
    for chunk_id, text in chunks:
        await session.exec(
            update(Chunk)
            .where(col(Chunk.id) == chunk_id)
            .values(search_vector=search_vector(text, configurations))
        )
    await session.commit()
    return len(chunks)


async def _chunk_document(
    session: AsyncSession, document_id: str, configurations: FullTextConfigurations
) -> tuple[int, list[tuple[int, str]]]:
    """The chunks made, and the failing pages that kept the document from having any."""
    pages = (
        await session.exec(
            select(Page).where(Page.document_id == document_id).order_by(col(Page.number))
        )
    ).all()
    page_ids = [page.id for page in pages]
    sheet_ids = select(Sheet.id).where(Sheet.document_id == document_id)
    # The database cascades this to the chunks' embeddings.
    await session.exec(
        delete(Chunk).where(col(Chunk.page_id).in_(page_ids) | col(Chunk.sheet_id).in_(sheet_ids))
    )

    failing = [
        (page.number, page.extraction_grade) for page in pages if page.extraction_grade in FAILING
    ]
    if failing:
        # One wrong page poisons search and citations alike; the document
        # stays out whole (ADR 8). Its chunks, if it had any, are gone.
        return 0, failing

    made = 0
    # The nearest heading may be on an earlier page, so it is carried along.
    heading: str | None = None
    for page in pages:
        if page.id is None:  # pragma: no cover - a stored page has an id
            continue
        headings = find_headings(page.text)
        rows: list[dict[str, object]] = []
        for span in split_page(page.text):
            while headings and headings[0][0] <= span.start:
                heading = headings.pop(0)[1]
            text = page.text[span.start : span.end]
            rows.append(
                {
                    "page_id": page.id,
                    "start_offset": span.start,
                    "end_offset": span.end,
                    "text": text,
                    "heading": heading,
                    "language": chunk_language(text),
                    "search_vector": search_vector(text, configurations),
                }
            )
        if rows:
            await session.exec(insert(Chunk).values(rows))
        made += len(rows)
        if headings:
            heading = headings[-1][1]
    return made + await _chunk_tables(session, document_id, configurations), []


async def _chunk_tables(
    session: AsyncSession, document_id: str, configurations: FullTextConfigurations
) -> int:
    """
    One chunk per extracted table of the document: its description, which
    already fits in one, on the table's sheet or page. A sheet's name is its
    table's heading; a page's table has none.
    """
    tables = (
        await session.exec(
            select(ExtractedTable, Sheet)
            .outerjoin(Sheet, col(Sheet.id) == col(ExtractedTable.sheet_id))
            .where(ExtractedTable.document_id == document_id)
            .order_by(
                col(Sheet.position), col(ExtractedTable.page_id), col(ExtractedTable.page_position)
            )
        )
    ).all()
    rows = [
        {
            "sheet_id": table.sheet_id,
            "page_id": table.page_id,
            "table_id": table.id,
            "start_offset": 0,
            "end_offset": len(table.description),
            "text": table.description,
            "heading": sheet.name if sheet is not None else None,
            "language": chunk_language(table.description),
            "search_vector": search_vector(table.description, configurations),
        }
        for table, sheet in tables
    ]
    if rows:
        await session.exec(insert(Chunk).values(rows))
    return len(rows)
