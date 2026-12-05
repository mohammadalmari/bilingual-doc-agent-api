"""
Stage one: read a PDF into a document row and one row per page.

Running it again for the same document id replaces that document's pages,
and with them its chunks and embeddings, which belong to pages that no
longer exist. It runs neither of the later stages.
"""

import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pymupdf
from asyncer import asyncify
from sqlmodel import col, delete
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.models import PDF, Document, Page

# A paragraph break in a page's text. The chunk stage splits on it.
PARAGRAPH_BREAK = "\n\n"


@dataclass(frozen=True)
class DocumentDetails:
    """What is known about a document before it is read."""

    id: str
    title_en: str | None = None
    title_ar: str | None = None
    publisher: str | None = None
    publication_date: date | None = None
    origin_url: str | None = None


@dataclass(frozen=True)
class ExtractedPage:
    number: int
    label: str | None
    text: str


@dataclass(frozen=True)
class ExtractedPdf:
    checksum: str
    pages: list[ExtractedPage]


def read_pdf(path: Path) -> ExtractedPdf:
    """Read every page of a PDF. Blocking: touches the disk and parses."""
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    # Named as a PDF, so that PyMuPDF does not open whatever else it can
    # read (text, images, e-books) and store it as one.
    with pymupdf.open(path, filetype="pdf") as pdf:
        pages = [
            ExtractedPage(
                number=number,
                # An empty label means the PDF defines none for this page.
                label=page.get_label() or None,
                text=_page_text(page),
            )
            for number, page in enumerate(pdf, start=1)
        ]
    return ExtractedPdf(checksum=checksum, pages=pages)


def _page_text(page: pymupdf.Page) -> str:
    """
    The page's text blocks as paragraphs, one per line, a blank line between.

    A block is what PyMuPDF sees set apart by vertical space, which is how a
    paragraph looks on a page. Line breaks inside one are layout, not text,
    so they become spaces.
    """
    paragraphs: list[str] = []
    for block in page.get_text("blocks"):
        # (x0, y0, x1, y1, text, block number, block type); type 0 is text.
        if block[6] != 0:
            continue
        paragraph = " ".join(str(block[4]).split())
        if paragraph:
            paragraphs.append(paragraph)
    return PARAGRAPH_BREAK.join(paragraphs)


async def extract(session: AsyncSession, path: Path, details: DocumentDetails) -> int:
    """
    Store the document and its pages, and commit. Returns the page count.

    The document row is updated in place when it exists, so its id, which
    citations and eval items point at, survives re-ingestion.
    """
    if details.title_en is None and details.title_ar is None:
        raise ValueError("A document needs a title in at least one language")

    extracted = await asyncify(read_pdf)(path)

    document = await session.get(Document, details.id)
    if document is None:
        document = Document(id=details.id, kind=PDF, checksum=extracted.checksum)
        session.add(document)
    document.title_en = details.title_en
    document.title_ar = details.title_ar
    document.publisher = details.publisher
    document.publication_date = details.publication_date
    document.origin_url = details.origin_url
    document.checksum = extracted.checksum
    # The document must exist before pages can point at it.
    await session.flush()

    # The database cascades this to the pages' chunks and their embeddings.
    await session.exec(delete(Page).where(col(Page.document_id) == details.id))
    session.add_all(
        Page(document_id=details.id, number=page.number, label=page.label, text=page.text)
        for page in extracted.pages
    )
    await session.commit()
    return len(extracted.pages)
