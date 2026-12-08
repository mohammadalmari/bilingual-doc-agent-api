"""
Tables in a PDF's pages, as PyMuPDF's table finder sees them.

The finder gives each table's place on the page and the place of each of
its cells. A cell's text is then read the way a page's text is
(`page.get_text`, clipped to the cell), not with the finder's own `extract`:
that orders a cell's characters left to right, so Arabic comes out
reversed, letter by letter.

What a table becomes from there is a spreadsheet sheet's rule
(`app.tables.extract.table_region`): its header is the first row with two
or more filled cells, and a column is numeric or a date only when every
value in it reads as one. A row's `source_row` is its place in the table as
found, from 1.

Columns are kept in the finder's order, left to right on the page, for a
table in either language.
"""

import unicodedata
from dataclasses import dataclass

import pymupdf
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.models import Page
from app.tables.extract import (
    TableRegion,
    catalogue_row,
    describe_table,
    page_table_name,
    store_table,
    table_region,
)

# The finder's (x0, y0, x1, y1) of a table or a cell, in points.
type Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class FoundTable:
    """One table the finder found on a page, with its cells' text."""

    # The physical page, from 1.
    page: int
    # Its place among the page's tables, from 1, in the finder's order.
    position: int
    box: Box
    # Each row's cells, left to right; None where the finder saw no cell
    # (one merged with its neighbour).
    cells: list[list[str | None]]
    # What it is stored as, or None when it has no table region.
    table: TableRegion | None
    # Why it has no table region, when it has none.
    reason: str | None = None


def _box(rect: object) -> Box:
    box = pymupdf.Rect(rect)
    return (float(box.x0), float(box.y0), float(box.x1), float(box.y1))


def _cell_text(page: pymupdf.Page, box: Box) -> str | None:
    """A cell's text as a page's: NFKC, its lines joined by spaces. None when empty."""
    text = page.get_text("text", clip=pymupdf.Rect(box))
    return " ".join(unicodedata.normalize("NFKC", text).split()) or None


def find_tables(page: pymupdf.Page, number: int) -> list[FoundTable]:
    """
    Every table the finder finds on the page, which is page `number` of its
    document. Blocking: parses the page.
    """
    found: list[FoundTable] = []
    for position, finder_table in enumerate(page.find_tables().tables, start=1):
        cells: list[list[str | None]] = [
            [None if cell is None else _cell_text(page, _box(cell)) for cell in row.cells]
            for row in finder_table.rows
        ]
        region = table_region([(index, list[object](row)) for index, row in enumerate(cells, 1)])
        found.append(
            FoundTable(
                page=number,
                position=position,
                box=_box(finder_table.bbox),
                cells=cells,
                table=region if not isinstance(region, str) else None,
                reason=region if isinstance(region, str) else None,
            )
        )
    return found


async def store_page_tables(
    session: AsyncSession, document_id: str, page: Page, found: list[FoundTable]
) -> int:
    """
    Store the tables found on a stored page as extracted tables located at
    the page, and add their catalogue rows to the session. Returns how many
    there were; a table with no table region is not one.
    """
    if page.id is None:  # pragma: no cover - a flushed page has an id
        raise ValueError("The page must be stored before its tables")
    stored = 0
    for table in found:
        if table.table is None:
            continue
        catalogue = catalogue_row(
            document_id,
            page_table_name(document_id, page.number, table.position),
            table.table,
            describe_table(f"page {page.number}", table.table),
        )
        catalogue.page_id = page.id
        catalogue.page_position = table.position
        await store_table(session, catalogue, table.table)
        stored += 1
    return stored
