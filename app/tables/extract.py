"""
Stage one for a spreadsheet: read each sheet's table region into an
extracted table, list it in the table catalogue, and store the sheets.

A sheet's table region is found by a fixed rule. Its header row is the first
row with at least two filled cells, so a title in one cell above the table
is passed over. Its rows are every row below the header with a filled cell,
and its columns every column with a filled cell in the header or below. A
sheet with no such header row, or nothing under it, has no table.

Each table becomes a real Postgres table in the `extracted` schema (ADR 3):
one column per source column, under a sanitised name, typed numeric or date
when every value in it reads as one, and a `source_row` on every row, the
row's number in the sheet. The catalogue keeps the original headers, Arabic
or English as written, and a description that search finds the table by.

Running it again for the same document id replaces the document's sheets,
tables and catalogue rows, and with them their chunks. It runs neither of
the later stages.
"""

import hashlib
import math
import re
import unicodedata
import zipfile
from dataclasses import dataclass
from datetime import date, datetime, time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import TYPE_CHECKING

import sqlglot
from asyncer import asyncify
from openpyxl import load_workbook
from openpyxl.utils.exceptions import InvalidFileException
from sqlalchemy import Column, Date, DateTime, Integer, MetaData, Numeric, Table, Text, insert
from sqlalchemy import text as sql_text
from sqlalchemy.schema import CreateTable, DropTable
from sqlglot.tokens import TokenType
from sqlmodel import col, delete, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.agent.models import clear_summaries
from app.ingestion.chunk import MAX_CHUNK_TOKENS, estimated_tokens
from app.ingestion.models import SPREADSHEET, Document, ExtractedTable, Page, Sheet
from app.ingestion.text import normalise
from app.tables.schema import (
    DATE,
    EXTRACTED_SCHEMA,
    NUMERIC,
    SOURCE_ROW,
    TABLE_READER_ROLE,
    TEXT,
    TIMESTAMP,
)

if TYPE_CHECKING:
    # Only named in a signature: `app.ingestion.extract` imports the PDF
    # tables, which import this module.
    from app.ingestion.extract import DocumentDetails

# Past these a sheet is not made into a table: the workbook is a file from
# outside, and a sheet claiming a million rows or thousands of columns
# would be read whole. Postgres allows 1600 columns.
MAX_SHEET_ROWS = 100_000
MAX_COLUMNS = 200

# Postgres cuts identifiers at 63 bytes; names are kept under that.
_MAX_TABLE_NAME = 63
_MAX_COLUMN_NAME = 50

# How many rows go to the database in one statement.
_INSERT_BATCH = 1000

type Value = Decimal | date | datetime | str | None


@dataclass(frozen=True)
class TableColumn:
    """One column of an extracted table."""

    # Its name in the table: lowercase ASCII letters, digits and underscores.
    name: str
    # The header the sheet gives it, as written. Empty when it has none.
    header: str
    # NUMERIC, DATE, TIMESTAMP or TEXT.
    type: str


@dataclass(frozen=True)
class TableRegion:
    """A table found in a sheet or on a PDF page: its columns and rows."""

    columns: list[TableColumn]
    # (source row, values in column order), in the source's order.
    rows: list[tuple[int, list[Value]]]


@dataclass(frozen=True)
class ReadSheet:
    name: str
    # Its place in the workbook, from 1.
    position: int
    table: TableRegion | None
    # Why it has no table, when it has none.
    reason: str | None = None


@dataclass(frozen=True)
class ReadWorkbook:
    checksum: str
    sheets: list[ReadSheet]


class UnreadableWorkbookError(Exception):
    """The file is not a workbook openpyxl can read."""

    def __init__(self, checksum: str, reason: str) -> None:
        super().__init__(reason)
        self.checksum = checksum
        self.reason = reason


# --- reading ----------------------------------------------------------------

# A number as text, after `normalise` has made its digits Western.
_NUMBER = re.compile(r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?")


def _cell(value: object) -> object:
    """A cell's value with empty text as no value, and text NFKC and trimmed."""
    if isinstance(value, str):
        text = unicodedata.normalize("NFKC", value).strip()
        return text or None
    return value


def _number(value: object) -> Decimal | None:
    """The value as a number, if it is one or is text that reads as one."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, float):
        return Decimal(repr(value)) if math.isfinite(value) else None
    if isinstance(value, str):
        # Arabic-Indic digits and separators as Western ones.
        text = normalise(value)
        if _NUMBER.fullmatch(text):
            try:
                return Decimal(text.replace(",", ""))
            except InvalidOperation:  # pragma: no cover - the pattern allows only numbers
                return None
    return None


def _moment(value: object) -> date | datetime | None:
    """The value as a date or a date and time, if it is one or reads as one in ISO form."""
    if isinstance(value, datetime | date):
        return value
    if isinstance(value, str):
        # Arabic-Indic digits as Western ones, as for a number.
        text = normalise(value)
        try:
            return date.fromisoformat(text) if len(text) == 10 else None
        except ValueError:
            return None
    return None


def _text(value: object) -> str:
    """How a value reads as text: a whole number without a decimal point."""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    if isinstance(value, datetime | date | time):
        return value.isoformat()
    return str(value)


def _column_type(values: list[object]) -> str:
    present = [value for value in values if value is not None]
    if not present:
        return TEXT
    if all(_number(value) is not None for value in present):
        return NUMERIC
    moments = [_moment(value) for value in present]
    if all(moment is not None for moment in moments):
        if all(not isinstance(moment, datetime) or moment.time() == time() for moment in moments):
            return DATE
        return TIMESTAMP
    return TEXT


def _typed(value: object, type_: str) -> Value:
    if value is None:
        return None
    if type_ == NUMERIC:
        return _number(value)
    if type_ in (DATE, TIMESTAMP):
        moment = _moment(value)
        if type_ == DATE and isinstance(moment, datetime):
            return moment.date()
        if type_ == TIMESTAMP and not isinstance(moment, datetime) and moment is not None:
            return datetime.combine(moment, time())
        return moment
    return _text(value)


def _is_plain_column(name: str) -> bool:
    """Whether a query can name the column as it is, unquoted: not a keyword."""
    tokens = sqlglot.tokenize(name, dialect="postgres")
    return len(tokens) == 1 and tokens[0].token_type == TokenType.VAR


def column_names(headers: list[str]) -> list[str]:
    """
    A name for each column a query can write unquoted: the header's ASCII
    letters and digits, lowercase, joined by underscores. A header with
    none (an Arabic one, or none at all) gives `column_<n>`, numbered from
    1. One that starts with a digit (a year) is prefixed `c_`; one that is
    an SQL keyword gets `_col`. Names are unique, and never `source_row`.
    """
    names: list[str] = []
    taken = {SOURCE_ROW}
    for position, header in enumerate(headers, start=1):
        name = re.sub(r"[^a-z0-9]+", "_", header.casefold()).strip("_")[:_MAX_COLUMN_NAME]
        name = name.strip("_")
        if not name or not name.isascii():
            name = f"column_{position}"
        elif name[0].isdigit():
            name = f"c_{name}"
        if not _is_plain_column(name):
            name = f"{name}_col"
        unique, suffix = name, 2
        while unique in taken:
            unique = f"{name}_{suffix}"
            suffix += 1
        taken.add(unique)
        names.append(unique)
    return names


def table_region(rows: list[tuple[int, list[object]]]) -> TableRegion | str:
    """The sheet's table, or why it has none."""
    header_at = next(
        (
            index
            for index, (_, cells) in enumerate(rows)
            if sum(cell is not None for cell in cells) >= 2
        ),
        None,
    )
    if header_at is None:
        return "no row has two or more filled cells"
    header_cells = rows[header_at][1]
    # A cell holding 0 is filled: `any` would drop a row of zeros.
    body = [
        (number, cells)
        for number, cells in rows[header_at + 1 :]
        if any(cell is not None for cell in cells)
    ]
    if not body:
        return "nothing is under its header row"
    width = max(len(cells) for _, cells in [rows[header_at], *body])
    used = [
        index
        for index in range(width)
        if (index < len(header_cells) and header_cells[index] is not None)
        or any(index < len(cells) and cells[index] is not None for _, cells in body)
    ]
    if len(used) > MAX_COLUMNS:
        return f"it has more than {MAX_COLUMNS} columns"

    def at(cells: list[object], index: int) -> object:
        return cells[index] if index < len(cells) else None

    headers = [
        "" if (header := at(header_cells, index)) is None else _text(header) for index in used
    ]
    types = [_column_type([at(cells, index) for _, cells in body]) for index in used]
    columns = [
        TableColumn(name=name, header=header, type=type_)
        for name, header, type_ in zip(column_names(headers), headers, types, strict=True)
    ]
    table_rows = [
        (
            number,
            [_typed(at(cells, index), type_) for index, type_ in zip(used, types, strict=True)],
        )
        for number, cells in body
    ]
    return TableRegion(columns=columns, rows=table_rows)


def read_workbook(path: Path) -> ReadWorkbook:
    """
    Read every sheet's table region. Blocking: touches the disk and parses.
    Raises `UnreadableWorkbookError` for a file that is not a workbook.
    """
    content = path.read_bytes()
    checksum = hashlib.sha256(content).hexdigest()
    try:
        # Cached values of formulas, not the formulas.
        workbook = load_workbook(path, read_only=True, data_only=True)
    except (InvalidFileException, zipfile.BadZipFile, KeyError, OSError, ValueError) as error:
        raise UnreadableWorkbookError(checksum, str(error)) from error
    try:
        sheets: list[ReadSheet] = []
        for position, worksheet in enumerate(workbook.worksheets, start=1):
            name = unicodedata.normalize("NFKC", worksheet.title)
            rows: list[tuple[int, list[object]]] = []
            too_large: str | None = None
            # The size a sheet declares pads every row to it: a few bytes
            # declaring 16,384 columns would fill memory. Rows as written.
            worksheet.reset_dimensions()
            for number, values in enumerate(worksheet.iter_rows(values_only=True), start=1):
                if number > MAX_SHEET_ROWS:
                    too_large = f"it has more than {MAX_SHEET_ROWS} rows"
                    break
                cells = [_cell(value) for value in values]
                while cells and cells[-1] is None:
                    cells.pop()
                # Refused as it is read, before a sheet's worth is held.
                if len(cells) > MAX_COLUMNS:
                    too_large = f"it has more than {MAX_COLUMNS} columns"
                    break
                rows.append((number, cells))
            if too_large is not None:
                sheets.append(ReadSheet(name, position, None, too_large))
                continue
            region = table_region(rows)
            if isinstance(region, str):
                sheets.append(ReadSheet(name, position, None, region))
            else:
                sheets.append(ReadSheet(name, position, region))
    finally:
        workbook.close()
    return ReadWorkbook(checksum=checksum, sheets=sheets)


# --- the description --------------------------------------------------------


def describe_table(place: str, table: TableRegion) -> str:
    """
    What search finds a table by, and the text of its chunk: where it is
    (`place`, such as `sheet "Spending"` or `page 12`), the headers, the row
    range and the distinct text values, as many as fit in one chunk.
    """
    first, last = table.rows[0][0], table.rows[-1][0]
    headers = [column.header or column.name for column in table.columns]
    text = (
        f"Table on {place}, rows {first} to {last} ({len(table.rows)} rows). "
        f"Columns: {'; '.join(headers)}."
    )
    # Collected only until they fill the chunk: a sheet may have 100,000
    # rows of distinct names, and `_fit` cuts what is left word by word.
    values: dict[str, None] = {}
    room = MAX_CHUNK_TOKENS - estimated_tokens(text)
    for index, column in enumerate(table.columns):
        if column.type != TEXT or room < 0:
            continue
        for _, row in table.rows:
            value = row[index]
            if isinstance(value, str) and value not in values:
                values[value] = None
                room -= estimated_tokens(value) + 1
                if room < 0:
                    break
    if not values:
        return _fit(text)
    return _fit(f"{text} Values: {'; '.join(values)}.")


def _fit(text: str) -> str:
    """The text cut between words to what one chunk holds."""
    if estimated_tokens(text) <= MAX_CHUNK_TOKENS:
        return text
    words = text.split(" ")
    while words and estimated_tokens(" ".join(words) + " …") > MAX_CHUNK_TOKENS:
        words.pop()
    return " ".join(words) + " …"


# --- storing ----------------------------------------------------------------


def table_name(document_id: str, position: int) -> str:
    """A sheet's table's name in the extracted schema: the document id and the sheet's place."""
    return _named(document_id, f"_sheet_{position}")


def page_table_name(document_id: str, page: int, position: int) -> str:
    """A PDF table's name in the extracted schema: the document id, its page and its place there."""
    return _named(document_id, f"_page_{page}_table_{position}")


def _named(document_id: str, suffix: str) -> str:
    base = re.sub(r"[^a-z0-9]+", "_", document_id.casefold()).strip("_")
    if len(base) + len(suffix) > _MAX_TABLE_NAME:
        # Two long ids can share their start; the hash keeps them apart.
        digest = hashlib.sha256(document_id.encode()).hexdigest()[:8]
        base = f"{base[: _MAX_TABLE_NAME - len(suffix) - 9]}_{digest}"
    return base + suffix


_SQL_TYPES = {NUMERIC: Numeric, DATE: Date, TIMESTAMP: DateTime, TEXT: Text}


def _sql_table(name: str, columns: list[TableColumn]) -> Table:
    return Table(
        name,
        MetaData(),
        Column(SOURCE_ROW, Integer, primary_key=True, autoincrement=False),
        *(Column(column.name, _SQL_TYPES[column.type]()) for column in columns),
        schema=EXTRACTED_SCHEMA,
    )


async def drop_tables(session: AsyncSession, document_id: str) -> None:
    """
    Drop the document's extracted tables. Their catalogue rows go with the
    document's sheets and pages, which the caller deletes.
    """
    names = await session.exec(
        select(ExtractedTable.name).where(ExtractedTable.document_id == document_id)
    )
    connection = await session.connection()
    for name in names.all():
        await connection.execute(DropTable(Table(name, MetaData(), schema=EXTRACTED_SCHEMA)))


async def store_table(session: AsyncSession, catalogue: ExtractedTable, table: TableRegion) -> None:
    """
    Make the extracted table `catalogue` names, fill it, let `table_reader`
    read it, and add the catalogue row to the session.
    """
    name = catalogue.name
    sql_table = _sql_table(name, table.columns)
    # A table of this name that the catalogue does not list (one left by a
    # run that failed half-way) is replaced too.
    connection = await session.connection()
    await connection.execute(DropTable(sql_table, if_exists=True))
    await connection.execute(CreateTable(sql_table))
    # Quoted, though a table name is only ever ASCII letters, digits and _.
    await connection.execute(
        sql_text(f'GRANT SELECT ON {EXTRACTED_SCHEMA}."{name}" TO {TABLE_READER_ROLE}')
    )
    rows = [
        {
            SOURCE_ROW: number,
            **{column.name: value for column, value in zip(table.columns, values, strict=True)},
        }
        for number, values in table.rows
    ]
    for start in range(0, len(rows), _INSERT_BATCH):
        await connection.execute(insert(sql_table), rows[start : start + _INSERT_BATCH])
    session.add(catalogue)


def catalogue_row(
    document_id: str, name: str, table: TableRegion, description: str
) -> ExtractedTable:
    """The catalogue row of a table, without its sheet or page."""
    return ExtractedTable(
        document_id=document_id,
        name=name,
        columns=[
            {"name": column.name, "header": column.header, "type": column.type}
            for column in table.columns
        ],
        first_row=table.rows[0][0],
        last_row=table.rows[-1][0],
        row_count=len(table.rows),
        description=description,
    )


@dataclass(frozen=True)
class SpreadsheetReport:
    """What the stage stored: the sheets, and why a sheet has no table."""

    document_id: str
    sheets: int
    tables: int
    # Sheet name to why it has no table.
    without_table: dict[str, str]
    # Why the file could not be read, when it could not.
    unreadable: str | None = None

    def describe(self) -> str:
        if self.unreadable is not None:
            return f"{self.document_id}: not a readable workbook, so no tables: {self.unreadable}"
        line = f"{self.document_id}: {self.sheets} sheets, {self.tables} tables"
        if not self.without_table:
            return line
        reasons = "; ".join(
            f'sheet "{sheet}" has no table: {reason}'
            for sheet, reason in self.without_table.items()
        )
        return f"{line} ({reasons})"


async def extract_spreadsheet(
    session: AsyncSession, path: Path, details: DocumentDetails
) -> SpreadsheetReport:
    """
    Store the document, its sheets and each sheet's extracted table, and
    commit. A file that is not a workbook leaves the document with no sheets.

    The document row is updated in place when it exists, so its id, which
    citations and eval items point at, survives re-ingestion.
    """
    if details.title_en is None and details.title_ar is None:
        raise ValueError("A document needs a title in at least one language")
    try:
        read: ReadWorkbook | None = await asyncify(read_workbook)(path)
        checksum, unreadable = read.checksum, None
    except UnreadableWorkbookError as error:
        read, checksum, unreadable = None, error.checksum, error.reason

    document = await session.get(Document, details.id)
    if document is None:
        document = Document(id=details.id, kind=SPREADSHEET, checksum=checksum)
        session.add(document)
    # A document once stored as a PDF under this id becomes a spreadsheet.
    document.kind = SPREADSHEET
    document.title_en = details.title_en
    document.title_ar = details.title_ar
    document.publisher = details.publisher
    document.publication_date = details.publication_date
    document.origin_url = details.origin_url
    document.checksum = checksum
    await session.flush()

    await drop_tables(session, details.id)
    # Written from the sheets about to be replaced.
    await clear_summaries(session, details.id)
    # The database cascades these to the catalogue and the chunks.
    await session.exec(delete(Sheet).where(col(Sheet.document_id) == details.id))
    await session.exec(delete(Page).where(col(Page.document_id) == details.id))

    tables = 0
    without_table: dict[str, str] = {}
    for sheet_read in read.sheets if read is not None else []:
        sheet = Sheet(document_id=details.id, name=sheet_read.name, position=sheet_read.position)
        session.add(sheet)
        await session.flush()
        if sheet_read.table is None:
            without_table[sheet_read.name] = sheet_read.reason or "no table"
            continue
        catalogue = catalogue_row(
            details.id,
            table_name(details.id, sheet_read.position),
            sheet_read.table,
            describe_table(f'sheet "{sheet_read.name}"', sheet_read.table),
        )
        catalogue.sheet_id = sheet.id
        await store_table(session, catalogue, sheet_read.table)
        tables += 1
    await session.commit()
    return SpreadsheetReport(
        document_id=details.id,
        sheets=len(read.sheets) if read is not None else 0,
        tables=tables,
        without_table=without_table,
        unreadable=unreadable,
    )
