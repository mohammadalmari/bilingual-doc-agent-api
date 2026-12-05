"""
Stage two: cut each page's text into chunks.

A chunk never leaves its page (ADR 1), so a citation to a chunk is a
citation to one page. Running the stage again replaces the chunks, and with
them their embeddings; it does not read the PDF again.
"""

import re
from dataclasses import dataclass

from sqlmodel import col, delete, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.models import Chunk, Document, Page

# Chunks are kept to roughly 300-400 tokens so that they fit the 512-token
# limit of the smaller embedding model (ADR 4).
MAX_CHUNK_TOKENS = 400

# Tokens are estimated from length, because counting them needs the
# embedding model's tokenizer, and the chunks are shared by every model.
# Four holds for English (4.3 measured) and not for Arabic (3.1, and 1.2
# with vowel marks); see "Known costs and limits" in
# docs/features/ingestion.md.
CHARACTERS_PER_TOKEN = 4

MAX_CHUNK_CHARACTERS = MAX_CHUNK_TOKENS * CHARACTERS_PER_TOKEN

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


def split_page(text: str) -> list[Span]:
    """
    Cut a page's text into spans of at most MAX_CHUNK_CHARACTERS.

    Whole paragraphs are packed together while they fit. Only a paragraph
    too long on its own is cut inside, at the best boundary that works.
    """
    return _split(text, Span(0, len(text)), level=0)


def _split(text: str, within: Span, level: int) -> list[Span]:
    spans: list[Span] = []
    current: Span | None = None
    for piece in _pieces(text, within, _BOUNDARIES[level]):
        if current is not None and piece.end - current.start <= MAX_CHUNK_CHARACTERS:
            current = Span(current.start, piece.end)
            continue
        if current is not None:
            spans.append(current)
            current = None
        if piece.end - piece.start <= MAX_CHUNK_CHARACTERS:
            current = piece
        elif level + 1 < len(_BOUNDARIES):
            spans.extend(_split(text, piece, level + 1))
        else:
            # One unbroken run longer than a chunk: nothing left but length.
            spans.extend(
                Span(start, min(start + MAX_CHUNK_CHARACTERS, piece.end))
                for start in range(piece.start, piece.end, MAX_CHUNK_CHARACTERS)
            )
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


async def chunk(session: AsyncSession, document_id: str | None = None) -> int:
    """
    Replace the chunks of one document, or of every document, and commit.
    Returns how many chunks were made.
    """
    statement = select(Document.id)
    if document_id is not None:
        statement = statement.where(Document.id == document_id)
    made = 0
    for id_ in (await session.exec(statement)).all():
        made += await _chunk_document(session, id_)
        await session.commit()
    return made


async def _chunk_document(session: AsyncSession, document_id: str) -> int:
    pages = (
        await session.exec(
            select(Page).where(Page.document_id == document_id).order_by(col(Page.number))
        )
    ).all()
    page_ids = [page.id for page in pages]
    # The database cascades this to the chunks' embeddings.
    await session.exec(delete(Chunk).where(col(Chunk.page_id).in_(page_ids)))

    made = 0
    # The nearest heading may be on an earlier page, so it is carried along.
    heading: str | None = None
    for page in pages:
        if page.id is None:  # pragma: no cover - a stored page has an id
            continue
        headings = find_headings(page.text)
        for span in split_page(page.text):
            while headings and headings[0][0] <= span.start:
                heading = headings.pop(0)[1]
            session.add(
                Chunk(
                    page_id=page.id,
                    start_offset=span.start,
                    end_offset=span.end,
                    text=page.text[span.start : span.end],
                    heading=heading,
                )
            )
            made += 1
        if headings:
            heading = headings[-1][1]
    return made
