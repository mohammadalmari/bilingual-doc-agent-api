"""
The documents of the sources manifest, graded and ingested.

`grade_documents` is the grader report: every listed document read from the
sources folder and graded page by page, with nothing stored, so that the
corpus can be chosen from candidates before any of them is ingested
(ADR 8). `ingest_documents` puts the listed documents through the three
stages, with the details the manifest gives.

Both read only files whose checksum is the manifest's: a file that changed
since it was downloaded is refused, not graded or ingested.

A spreadsheet's first stage makes each sheet's table an extracted table
(`app.tables.extract`); the chunk and embed stages then make it searchable,
as they do a PDF's pages.
"""

import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pymupdf

# openpyxl parses the workbook's XML with defusedxml when it is installed,
# which is why that is a dependency: it is never imported here.
from openpyxl import load_workbook
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.chunk import chunk
from app.ingestion.download import is_verified
from app.ingestion.embed import describe_embedded, embed
from app.ingestion.embedder import Embedder
from app.ingestion.extract import DocumentDetails, extract, read_pdf
from app.ingestion.manifest import ManifestDocument
from app.ingestion.models import SPREADSHEET
from app.ingestion.text import FullTextConfigurations
from app.tables.extract import extract_spreadsheet


class NotDownloadedError(Exception):
    """A listed document is not in the sources folder as the manifest lists it."""


def verified_path(document: ManifestDocument, folder: Path) -> Path:
    path = folder / document.file_name
    if not path.is_file():
        raise NotDownloadedError(f"{document.id}: not downloaded; run `download` first")
    if not is_verified(path, document):
        raise NotDownloadedError(
            f"{document.id}: {path} is not the file the manifest lists (its checksum "
            "differs); run `download` again"
        )
    return path


# --- the grader report -------------------------------------------------------


@dataclass(frozen=True)
class DocumentGrade:
    """Whether one document would be in the corpus, and if not, why."""

    document_id: str
    passed: bool
    # What the document is: "12 pages", "3 sheets".
    size: str
    # Why it fails: one line per failing page, or what is wrong with the file.
    reasons: list[str]

    def describe(self) -> str:
        if self.passed:
            return f"{self.document_id}: pass ({self.size})"
        return f"{self.document_id}: FAIL ({self.size}): " + "; ".join(self.reasons)


def _grade_pdf(document: ManifestDocument, path: Path) -> DocumentGrade:
    try:
        pages = read_pdf(path, tables=False).pages
    except (pymupdf.FileDataError, RuntimeError, ValueError) as error:
        # Corrupt, cut off or encrypted. One such candidate must not hide
        # the report on the others.
        return DocumentGrade(document.id, False, "not a readable PDF", [str(error)])
    failing = [
        f"page {page.number} is {page.grade.grade.replace('_', ' ')}: {page.grade.reason}"
        for page in pages
        if page.grade.failing
    ]
    return DocumentGrade(document.id, not failing, f"{len(pages)} pages", failing)


def _grade_spreadsheet(document: ManifestDocument, path: Path) -> DocumentGrade:
    # A sheet without a table is not a failing one, as a page can be: all
    # there is to grade is that it is a workbook with a sheet in it.
    try:
        workbook = load_workbook(path, read_only=True)
    except (zipfile.BadZipFile, KeyError, OSError, ValueError) as error:
        return DocumentGrade(document.id, False, "not a workbook", [str(error)])
    try:
        sheets = len(workbook.sheetnames)
    finally:
        workbook.close()
    if not sheets:
        return DocumentGrade(document.id, False, "0 sheets", ["it has no sheets"])
    return DocumentGrade(document.id, True, f"{sheets} sheets", [])


def grade_document(document: ManifestDocument, folder: Path) -> DocumentGrade:
    """
    Grade one downloaded document without storing anything. Blocking.
    Raises `NotDownloadedError` when the file is missing or not the listed one.
    """
    path = verified_path(document, folder)
    if document.kind == SPREADSHEET:
        return _grade_spreadsheet(document, path)
    return _grade_pdf(document, path)


def grade_documents(documents: Sequence[ManifestDocument], folder: Path) -> list[str]:
    """
    The grader report: a line per document, pass or fail with its failing
    pages, and a last line counting both. A document that is not
    downloaded gets its own line and counts as failing.
    """
    lines: list[str] = []
    passed = 0
    for document in documents:
        try:
            grade = grade_document(document, folder)
        except NotDownloadedError as error:
            lines.append(str(error))
            continue
        passed += grade.passed
        lines.append(grade.describe())
    lines.append(f"{passed} of {len(documents)} pass")
    return lines


# --- ingestion ---------------------------------------------------------------


def _details(document: ManifestDocument) -> DocumentDetails:
    return DocumentDetails(
        id=document.id,
        title_en=document.title_en,
        title_ar=document.title_ar,
        publisher=document.publisher,
        publication_date=document.publication_date,
        origin_url=document.origin_url,
    )


async def ingest_documents(
    session: AsyncSession,
    documents: Sequence[ManifestDocument],
    folder: Path,
    *,
    embedder: Embedder,
    configurations: FullTextConfigurations,
) -> list[str]:
    """
    Put each document through extract, chunk and embed, one document at a
    time, and say what was done, a line or more per document. Other
    documents in the database are not touched.

    Every file is checked before any is ingested: one that is missing or
    changed raises `NotDownloadedError` and nothing is stored.
    """
    paths = {document.id: verified_path(document, folder) for document in documents}
    lines: list[str] = []
    embedded = 0
    for document in documents:
        if document.kind == SPREADSHEET:
            read = await extract_spreadsheet(session, paths[document.id], _details(document))
            lines.append(read.describe())
        else:
            report = await extract(session, paths[document.id], _details(document))
            lines.append(report.describe())
        chunked = await chunk(session, document.id, configurations=configurations)
        if chunked.chunks:
            lines.append(f"{document.id}: {chunked.chunks} chunks")
        embedded += await embed(session, embedder, document.id)
    lines.append(describe_embedded(embedded, embedder))
    return lines
