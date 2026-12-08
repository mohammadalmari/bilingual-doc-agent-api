"""The source document endpoints: a corpus document's file and its details."""

from typing import Annotated, Literal, Self

from asyncer import asyncify
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field, model_validator
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.database import SessionDep, get_session
from app.core.settings import SettingsDep
from app.documents.service import (
    DocumentNotFoundError,
    find_document,
    page_labels,
    source_file,
)
from app.tables.rows import CellValue, SheetNotFoundError, sheet_rows

router = APIRouter(prefix="/documents", tags=["documents"])

_NOT_FOUND = "No document of the corpus has this id"
_NO_SHEET = "The document has no sheet of this name with a table"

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


class RowRange(BaseModel):
    """A sheet locator's rows, as the spreadsheet numbers them, both included."""

    first_row: int = Field(ge=1)
    last_row: int = Field(ge=1)

    @model_validator(mode="after")
    def _in_order(self) -> Self:
        if self.last_row < self.first_row:
            raise ValueError("last_row comes before first_row")
        return self


class ColumnDetails(BaseModel):
    # Its name in the extracted table, which a query uses.
    name: str
    # The header the sheet gives it, Arabic or English as written; empty
    # when it has none.
    header: str
    # numeric, date, timestamp or text.
    type: str


class SheetRow(BaseModel):
    # The row's number in the sheet.
    source_row: int
    # In the order of the columns: numbers as numbers, dates as ISO text.
    values: list[CellValue]


class SheetRows(BaseModel):
    document_id: str
    sheet: str
    # The range asked for, cut to the rows the table has.
    first_row: int
    last_row: int
    columns: list[ColumnDetails]
    rows: list[SheetRow]
    # True when the range has more rows than were returned.
    truncated: bool


@router.get("/{document_id}/sheets/{sheet}/rows")
async def get_sheet_rows(
    document_id: str,
    sheet: str,
    rows: Annotated[RowRange, Query()],
    session: SessionDep,
) -> SheetRows:
    """
    The rows a sheet locator points at: the extracted table of the named
    sheet, from `first_row` to `last_row` (both included, as the
    spreadsheet numbers its rows), with each column's sheet header.

    Rows of the range that are empty in the sheet are not in the table and
    are not returned. At most 500 rows are returned; `truncated` says there
    were more.

    404 when no document of the corpus has this id, or it has no sheet of
    this name with a table. 422 when the range is not one.
    """
    try:
        document = await find_document(session, document_id)
        found = await sheet_rows(session, document.id, sheet, rows.first_row, rows.last_row)
    except DocumentNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, _NOT_FOUND) from error
    except SheetNotFoundError as error:
        raise HTTPException(status.HTTP_404_NOT_FOUND, _NO_SHEET) from error
    return SheetRows(
        document_id=document.id,
        # The entry was found by this name, so it is the sheet's own.
        sheet=sheet,
        first_row=found.first_row,
        last_row=found.last_row,
        columns=[
            ColumnDetails(name=column.name, header=column.header, type=column.type)
            for column in found.table.columns
        ],
        rows=[SheetRow(source_row=number, values=values) for number, values in found.rows],
        truncated=found.truncated,
    )
