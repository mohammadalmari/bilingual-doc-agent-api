"""
Source documents: the original file of a document in the corpus, and what a
viewer needs to show it at a page (its titles, and its pages with their
labels).

A document is found by its manifest id in the database, never by a path:
the id picks a row, and the file is then the one the download step names
after that row, in the sources folder and nowhere else. A document with a
failing page is not in the corpus (ADR 8), so it is not found either.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.grade import FAILING
from app.ingestion.manifest import DOCUMENT_ID_MAX_LENGTH, DOCUMENT_ID_PATTERN, EXTENSIONS
from app.ingestion.models import PDF, SPREADSHEET, Document, Page

logger = logging.getLogger(__name__)

# What a file is served as, by document kind. Its name is the one the
# download step gives it (`EXTENSIONS`).
_MEDIA_TYPES: dict[str, str] = {
    PDF: "application/pdf",
    SPREADSHEET: "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
}


class DocumentNotFoundError(Exception):
    """No document of the corpus has this id, or its file is not here."""


@dataclass(frozen=True)
class SourceFile:
    path: Path
    media_type: str
    # What a browser saving it would call it.
    file_name: str


async def find_document(session: AsyncSession, document_id: str) -> Document:
    """The corpus document with this manifest id, or `DocumentNotFoundError`."""
    # Refused before any lookup: only an id the manifest could list is one.
    if len(document_id) > DOCUMENT_ID_MAX_LENGTH or not re.fullmatch(
        DOCUMENT_ID_PATTERN, document_id
    ):
        raise DocumentNotFoundError(document_id)
    document = await session.get(Document, document_id)
    if document is None:
        raise DocumentNotFoundError(document_id)
    failing = await session.exec(
        select(Page.id)
        .where(Page.document_id == document_id, col(Page.extraction_grade).in_(FAILING))
        .limit(1)
    )
    if failing.first() is not None:
        raise DocumentNotFoundError(document_id)
    return document


async def page_labels(session: AsyncSession, document_id: str) -> list[tuple[int, str | None]]:
    """
    Each page's number and label, in the order of the file. None for a
    spreadsheet. Not whole rows: a page's text is kilobytes, read for nothing.
    """
    pages = await session.exec(
        select(Page.number, Page.label)
        .where(Page.document_id == document_id)
        .order_by(col(Page.number))
    )
    return list(pages)


def source_file(document: Document, folder: Path) -> SourceFile:
    """
    The downloaded file of a document. Raises `DocumentNotFoundError` when it
    is not in the sources folder. Blocking: touches the disk.
    """
    kind = PDF if document.kind == PDF else SPREADSHEET
    file_name = document.id + EXTENSIONS[kind]
    root = folder.resolve()
    path = (root / file_name).resolve()
    # The id was checked when the row was found; this holds even for a row
    # that was not written by ingestion, and for a link in the folder that
    # points elsewhere.
    if path.parent != root or not path.is_file():
        logger.warning("The file of document %s is not in the sources folder", document.id)
        raise DocumentNotFoundError(document.id)
    return SourceFile(path=path, media_type=_MEDIA_TYPES[kind], file_name=file_name)
