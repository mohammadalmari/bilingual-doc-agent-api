"""
The rows a sheet locator points at: what a person checks a spreadsheet
citation against. Also the first rows of any extracted table, which the
model is shown to write a query from.

Read as the app, not through `query_table`: the statement is ours, built
from the catalogue's own table and column names, and the only values from
the caller are the document id, the sheet's name and the row range, all
bound as parameters.
"""

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

from sqlalchemy import Column, Integer, MetaData, Table, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.tables.extract import TableColumn
from app.tables.query import CatalogueEntry, sheet_entry
from app.tables.schema import EXTRACTED_SCHEMA, SOURCE_ROW

# The most rows one request returns. A citation of a computed answer is a
# whole table, which can be thousands of rows; the first ones are returned
# and the rest are said to be there.
MAX_ROWS = 500

type CellValue = int | float | str | None


class SheetNotFoundError(Exception):
    """The document has no sheet of this name with an extracted table."""


@dataclass(frozen=True)
class TableRows:
    table: CatalogueEntry
    # The range asked for, cut to the table's own rows.
    first_row: int
    last_row: int
    # (source row, values in the order of the table's columns).
    rows: list[tuple[int, list[CellValue]]]
    # Whether rows of the range were left out, past the limit.
    truncated: bool


def cell_value(value: object) -> CellValue:
    """A stored value as JSON shows it: a whole number as one, a date as ISO text."""
    if value is None or isinstance(value, bool):
        return None if value is None else str(value)
    if isinstance(value, Decimal):
        return int(value) if value == value.to_integral_value() else float(value)
    if isinstance(value, int | float):
        return value
    if isinstance(value, datetime | date):
        return value.isoformat()
    return str(value)


def _table(name: str, columns: list[TableColumn]) -> Table:
    # Types do not matter for reading; the names are the catalogue's own.
    return Table(
        name,
        MetaData(),
        Column(SOURCE_ROW, Integer),
        *(Column(column.name) for column in columns),
        schema=EXTRACTED_SCHEMA,
    )


async def sheet_rows(
    session: AsyncSession,
    document_id: str,
    sheet: str,
    first_row: int,
    last_row: int,
    *,
    limit: int = MAX_ROWS,
) -> TableRows:
    """
    The extracted table's rows from `first_row` to `last_row` of the named
    sheet, both included, in the sheet's order: at most `limit` of them.
    Raises `SheetNotFoundError`.
    """
    entry = await sheet_entry(session, document_id, sheet)
    if entry is None:
        raise SheetNotFoundError(sheet)
    return await table_rows(session, entry, first_row, last_row, limit=limit)


async def table_rows(
    session: AsyncSession, entry: CatalogueEntry, first_row: int, last_row: int, *, limit: int
) -> TableRows:
    """
    An extracted table's rows from `first_row` to `last_row` by source row,
    both included, in order: at most `limit` of them.
    """
    first, last = max(first_row, entry.first_row), min(last_row, entry.last_row)
    if first > last:
        # Outside the table: the range as asked, with no rows in it.
        return TableRows(entry, first_row, last_row, [], truncated=False)
    table = _table(entry.name, entry.columns)
    source = table.c[SOURCE_ROW]
    connection = await session.connection()
    result = await connection.execute(
        select(table).where(source >= first, source <= last).order_by(source).limit(limit + 1)
    )
    fetched = result.all()
    rows = [(int(row[0]), [cell_value(value) for value in row[1:]]) for row in fetched[:limit]]
    return TableRows(
        table=entry,
        first_row=first,
        last_row=last,
        rows=rows,
        truncated=len(fetched) > limit,
    )
