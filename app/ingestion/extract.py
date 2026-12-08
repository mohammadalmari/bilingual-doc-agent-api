"""
Stage one: read a PDF into a document row and one row per page.

Every page's text is put through Unicode NFKC, stored beside its normalised
copy, and graded. Each table PyMuPDF's table finder finds on a page becomes
an extracted table located at that page (`app.tables.pdf`).

A document with a failing page is stored all the same, so that what failed
can be looked up, but the chunk stage makes no chunks of it: it stays out
of the corpus (ADR 8). The stage reports which pages fail and why.

Running it again for the same document id replaces that document's pages
and tables, and with them its chunks and embeddings, which belong to pages
and tables that no longer exist, and its cached summaries. It runs neither
of the later stages.
"""

import hashlib
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import pymupdf
from asyncer import asyncify
from sqlmodel import col, delete
from sqlmodel.ext.asyncio.session import AsyncSession

from app.agent.models import clear_summaries
from app.ingestion.grade import PageGrade, grade_page
from app.ingestion.models import PDF, Document, Page, Sheet
from app.ingestion.text import normalise
from app.tables.extract import drop_tables
from app.tables.pdf import FoundTable, find_tables, store_page_tables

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
    grade: PageGrade
    # The tables found on it; none when they were not looked for.
    tables: list[FoundTable] = field(default_factory=list)


@dataclass(frozen=True)
class FailingPage:
    number: int
    grade: PageGrade


@dataclass(frozen=True)
class ExtractionReport:
    """What the stage stored, and the pages that keep the document out."""

    document_id: str
    pages: int
    failing: list[FailingPage]
    tables: int = 0

    @property
    def excluded(self) -> bool:
        return bool(self.failing)

    def describe(self) -> str:
        """One line for the person running the stage."""
        line = f"{self.document_id}: {self.pages} pages"
        if self.tables:
            line += f", {self.tables} tables"
        if not self.excluded:
            return line
        reasons = "; ".join(
            f"page {page.number} is {page.grade.grade.replace('_', ' ')}: {page.grade.reason}"
            for page in self.failing
        )
        return f"{line}, excluded from the corpus: {reasons}"


@dataclass(frozen=True)
class ExtractedPdf:
    checksum: str
    pages: list[ExtractedPage]


def read_pdf(path: Path, *, tables: bool = True) -> ExtractedPdf:
    """
    Read every page of a PDF, and with `tables` the tables on each. Blocking:
    touches the disk and parses.
    """
    checksum = hashlib.sha256(path.read_bytes()).hexdigest()
    # Named as a PDF, so that PyMuPDF does not open whatever else it can
    # read (text, images, e-books) and store it as one.
    with pymupdf.open(path, filetype="pdf") as pdf:
        pages: list[ExtractedPage] = []
        for number, page in enumerate(pdf, start=1):
            text = _page_text(page)
            pages.append(
                ExtractedPage(
                    number=number,
                    # An empty label means the PDF defines none for this page.
                    label=unicodedata.normalize("NFKC", page.get_label()) or None,
                    text=text,
                    grade=grade_page(text, _image_coverage(page)),
                    tables=find_tables(page, number) if tables else [],
                )
            )
    return ExtractedPdf(checksum=checksum, pages=pages)


def _image_coverage(page: pymupdf.Page) -> float:
    """
    The share of the page's area that images cover, from 0 to 1. Overlapping
    images are counted twice, which matters only past the point where the
    page is covered anyway.
    """
    area = page.rect.get_area()
    if area <= 0:  # pragma: no cover - PyMuPDF gives every page a size
        return 0.0
    covered = sum(
        (pymupdf.Rect(image["bbox"]) & page.rect).get_area() for image in page.get_image_info()
    )
    return min(covered / area, 1.0)


def _page_text(page: pymupdf.Page) -> str:
    """
    The page's text blocks as paragraphs, one per line, a blank line between.

    A block is what PyMuPDF sees set apart by vertical space, which is how a
    paragraph looks on a page. Line breaks inside one are layout, not text,
    so they become spaces.

    The text is put through Unicode NFKC first. Arabic often comes out of a
    PDF as presentation forms, one code point per shape a letter takes
    (initial, medial, final), and NFKC turns each back into its letter; it
    also makes a no-break space a space and splits ligatures.
    """
    paragraphs: list[str] = []
    for block in page.get_text("blocks"):
        # (x0, y0, x1, y1, text, block number, block type); type 0 is text.
        if block[6] != 0:
            continue
        paragraph = " ".join(unicodedata.normalize("NFKC", str(block[4])).split())
        if paragraph:
            paragraphs.append(paragraph)
    return PARAGRAPH_BREAK.join(paragraphs)


async def extract(session: AsyncSession, path: Path, details: DocumentDetails) -> ExtractionReport:
    """
    Store the document and its pages with their grades, and commit. Returns
    how many pages there were, and the failing ones.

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
    # A document once registered as a spreadsheet by mistake becomes a PDF.
    document.kind = PDF
    document.title_en = details.title_en
    document.title_ar = details.title_ar
    document.publisher = details.publisher
    document.publication_date = details.publication_date
    document.origin_url = details.origin_url
    document.checksum = extracted.checksum
    # The document must exist before pages can point at it.
    await session.flush()

    await drop_tables(session, details.id)
    # Written from the pages about to be replaced.
    await clear_summaries(session, details.id)
    # The database cascades these to the catalogue, the chunks and their
    # embeddings. A sheet is left only by a document once a spreadsheet.
    await session.exec(delete(Page).where(col(Page.document_id) == details.id))
    await session.exec(delete(Sheet).where(col(Sheet.document_id) == details.id))
    stored = [
        (
            Page(
                document_id=details.id,
                number=page.number,
                label=page.label,
                text=page.text,
                normalised_text=normalise(page.text),
                extraction_grade=page.grade.grade,
            ),
            page.tables,
        )
        for page in extracted.pages
    ]
    session.add_all(page for page, _ in stored)
    # The tables point at their pages.
    await session.flush()
    tables = 0
    for page, found in stored:
        tables += await store_page_tables(session, details.id, page, found)
    await session.commit()
    return ExtractionReport(
        document_id=details.id,
        pages=len(extracted.pages),
        tables=tables,
        failing=[
            FailingPage(number=page.number, grade=page.grade)
            for page in extracted.pages
            if page.grade.failing
        ],
    )
