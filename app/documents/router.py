"""The source document endpoints: a corpus document's file and its details."""

from typing import Annotated, Literal

from asyncer import asyncify
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.database import SessionDep, get_session
from app.core.settings import SettingsDep
from app.documents.service import (
    DocumentNotFoundError,
    find_document,
    page_labels,
    source_file,
)

router = APIRouter(prefix="/documents", tags=["documents"])

_NOT_FOUND = "No document of the corpus has this id"

# Closed once the route returns, not once the response is sent: a file can
# take minutes to send, and a viewer asks for many ranges at once, which
# would otherwise each keep a connection of the pool idle in a transaction.
LookupSessionDep = Annotated[AsyncSession, Depends(get_session, scope="function")]


class PageDetails(BaseModel):
    # The physical page, from 1: what a citation's locator names.
    number: int
    # What the document prints on the page ("iv", "١٢"), if it defines one.
    label: str | None


class DocumentDetails(BaseModel):
    id: str
    kind: Literal["pdf", "spreadsheet"]
    title_en: str | None
    title_ar: str | None
    # 0 for a spreadsheet, which has sheets instead.
    page_count: int
    pages: list[PageDetails]


@router.get("/{document_id}")
async def get_document(document_id: str, session: SessionDep) -> DocumentDetails:
    """
    The details of a document of the corpus, by its manifest id: its titles
    in English and Arabic (either may be null), its kind, and for a PDF each
    physical page with the page label the document prints on it.

    404 when no document of the corpus has this id.
    """
    try:
        document = await find_document(session, document_id)
    except DocumentNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, _NOT_FOUND) from error
    pages = await page_labels(session, document.id)
    return DocumentDetails(
        id=document.id,
        kind="spreadsheet" if document.kind == "spreadsheet" else "pdf",
        title_en=document.title_en,
        title_ar=document.title_ar,
        page_count=len(pages),
        pages=[PageDetails(number=number, label=label) for number, label in pages],
    )


@router.get(
    "/{document_id}/file",
    response_class=FileResponse,
    responses={
        status.HTTP_200_OK: {
            "content": {
                "application/pdf": {},
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet": {},
            }
        },
        status.HTTP_206_PARTIAL_CONTENT: {"description": "The byte ranges asked for"},
    },
)
async def get_document_file(
    document_id: str, session: LookupSessionDep, settings: SettingsDep
) -> FileResponse:
    """
    The original file of a document of the corpus, by its manifest id: a PDF
    (`application/pdf`) or a spreadsheet (`.xlsx`).

    Byte ranges are served (`Range: bytes=0-65535`, answered with 206), so a
    viewer can load a large PDF a part at a time.

    404 when no document of the corpus has this id, or its file is not on
    this server.
    """
    try:
        document = await find_document(session, document_id)
        file = await asyncify(source_file)(document, settings.sources_dir)
    except DocumentNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, _NOT_FOUND) from error
    return FileResponse(
        file.path,
        media_type=file.media_type,
        filename=file.file_name,
        # Shown in the browser rather than saved.
        content_disposition_type="inline",
    )
