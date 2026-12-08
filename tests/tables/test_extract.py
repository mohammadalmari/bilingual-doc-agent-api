"""
Spreadsheet extraction: what the first stage leaves in the database for the
fixture spreadsheet (the extracted tables, the table catalogue, the sheets),
the chunk the next stage makes of each table, and how sheets are read.
Against the test database, with the real stages; reading and naming are
unit tests with no database.
"""

import re
import time
import tracemalloc
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from openpyxl import Workbook
from sqlalchemy import MetaData, Table, text
from sqlalchemy import select as sa_select
from sqlmodel import col, func, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.chunk import MAX_CHUNK_TOKENS, chunk, estimated_tokens
from app.ingestion.models import Chunk, Document, ExtractedTable, Sheet
from app.retrieval.service import SheetLocation, retrieve
from app.tables import extract as extract_module
from app.tables.extract import column_names, describe_table, extract_spreadsheet, read_workbook
from tests.helpers import (
    ENGLISH_REPORT_PDF,
    FULL_TEXT,
    REGIONAL_FIGURES,
    SPREADSHEET,
    HashingEmbedder,
    OrderKeepingReranker,
)

pytestmark = pytest.mark.anyio


async def _columns(db: AsyncSession, table: str) -> list[tuple[str, str]]:
    found = await (await db.connection()).execute(
        text(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'extracted' AND table_name = :table ORDER BY ordinal_position"
        ),
        {"table": table},
    )
    return [(row[0], row[1]) for row in found]


async def _all_rows(db: AsyncSession, table: str) -> list[tuple[Any, ...]]:
    """Every row of an extracted table, in the order of its source rows."""
    connection = await db.connection()
    reflected = await connection.run_sync(
        lambda sync: Table(table, MetaData(), autoload_with=sync, schema="extracted")
    )
    found = await connection.execute(sa_select(reflected).order_by(reflected.c.source_row))
    return [tuple(row) for row in found]


async def _extracted_tables(db: AsyncSession) -> list[str]:
    """
    The fixture spreadsheet's tables in the extracted schema. Other tests'
    tables are there too: rows are emptied between tests, tables are not.
    """
    found = await (await db.connection()).execute(
        text(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'extracted'"
            " AND tablename LIKE 'example_regional_figures_2023%' ORDER BY 1"
        )
    )
    return list(found.scalars())


# --- the extracted tables ---


async def test_each_sheet_s_table_becomes_a_typed_table_with_its_source_rows(
    db: AsyncSession, regional_figures: str
) -> None:
    table = "example_regional_figures_2023_sheet_1"

    rows = await _all_rows(db, table)

    assert await _columns(db, table) == [
        ("source_row", "integer"),
        ("region", "text"),
        ("spending_million_dinars", "numeric"),
        ("customers", "numeric"),
        ("report_date", "date"),
    ]
    # Row 7 of the sheet is empty, and rows 1 to 3 are its title and header.
    assert [row[0] for row in rows] == [4, 5, 6, 8, 9]
    # "18,400" was text in the sheet; it reads as a number.
    assert [float(row[3]) for row in rows] == [18400, 12100, 9800, 21300, 5200]


async def test_an_arabic_sheet_s_table_gets_ascii_column_names_and_numbers_from_arabic_digits(
    db: AsyncSession, regional_figures: str
) -> None:
    table = "example_regional_figures_2023_sheet_2"

    rows = await _all_rows(db, table)

    assert await _columns(db, table) == [
        ("source_row", "integer"),
        ("column_1", "text"),
        ("column_2", "numeric"),
        ("column_3", "numeric"),
    ]
    assert [(row[0], row[1], int(row[2])) for row in rows] == [
        (2, "عمّان", 12000),
        (3, "الزرقاء", 3400),
        (4, "إربد", 2800),
    ]


async def test_the_catalogue_records_each_table_s_document_sheet_headers_and_description(
    db: AsyncSession, regional_figures: str
) -> None:
    found = await db.exec(
        select(ExtractedTable, Sheet)
        .join(Sheet, col(Sheet.id) == col(ExtractedTable.sheet_id))
        .order_by(col(Sheet.position))
    )

    [(spending, spending_sheet), (cities, cities_sheet)] = found.all()
    assert spending.document_id == cities.document_id == regional_figures
    assert (spending_sheet.name, spending.first_row, spending.last_row) == ("Spending", 4, 9)
    assert [column["header"] for column in spending.columns] == [
        "Region",
        "Spending (million dinars)",
        "Customers",
        "Report date",
    ]
    assert "Spending" in spending.description
    assert (cities_sheet.name, cities.first_row, cities.last_row) == ("المدن", 2, 4)
    assert [column["header"] for column in cities.columns] == ["المدينة", "عدد الركاب", "السنة"]
    assert "الزرقاء" in cities.description


async def test_a_sheet_without_a_table_is_stored_with_none_and_the_report_says_why(
    db: AsyncSession,
) -> None:
    report = await extract_spreadsheet(db, SPREADSHEET, REGIONAL_FIGURES)

    sheets = (await db.exec(select(Sheet.name).order_by(col(Sheet.position)))).all()
    assert sheets == ["Spending", "المدن", "Notes"]
    assert (report.sheets, report.tables) == (3, 2)
    assert "Notes" in report.without_table
    assert 'sheet "Notes" has no table' in report.describe()


async def test_extracting_again_replaces_the_tables_and_their_chunks(
    db: AsyncSession, regional_figures: str, embedder: HashingEmbedder
) -> None:
    before = (await db.exec(select(Chunk.id))).all()

    await extract_spreadsheet(db, SPREADSHEET, REGIONAL_FIGURES)
    await chunk(db, REGIONAL_FIGURES.id, configurations=FULL_TEXT)

    after = (await db.exec(select(Chunk.id))).all()
    assert len(after) == len(before) == 2
    assert not set(after) & set(before)
    assert (await db.exec(select(func.count()).select_from(ExtractedTable))).one() == 2
    assert await _extracted_tables(db) == [
        "example_regional_figures_2023_sheet_1",
        "example_regional_figures_2023_sheet_2",
    ]


async def test_a_sheet_gone_from_the_workbook_takes_its_table_with_it(
    db: AsyncSession, regional_figures: str, tmp_path: Path
) -> None:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    for row in [["Region", "Customers"], ["North", 18400]]:
        sheet.append(row)
    path = tmp_path / "one-sheet.xlsx"
    workbook.save(path)

    await extract_spreadsheet(db, path, REGIONAL_FIGURES)

    assert await _extracted_tables(db) == ["example_regional_figures_2023_sheet_1"]
    assert (await db.exec(select(func.count()).select_from(ExtractedTable))).one() == 1


async def test_a_file_that_is_not_a_workbook_is_stored_with_no_sheets(
    db: AsyncSession, tmp_path: Path
) -> None:
    path = tmp_path / "figures.xlsx"
    path.write_bytes(ENGLISH_REPORT_PDF.read_bytes())

    report = await extract_spreadsheet(db, path, REGIONAL_FIGURES)

    assert report.unreadable is not None
    assert "not a readable workbook" in report.describe()
    document = await db.get_one(Document, REGIONAL_FIGURES.id)
    assert document.kind == "spreadsheet"
    assert (await db.exec(select(func.count()).select_from(Sheet))).one() == 0


# --- the chunk of each table ---


async def test_each_table_is_one_chunk_on_its_sheet_that_search_finds(
    db: AsyncSession,
    regional_figures: str,
    embedder: HashingEmbedder,
    reranker: OrderKeepingReranker,
) -> None:
    chunks = (
        await db.exec(select(Chunk.table_id, Chunk.page_id).where(col(Chunk.sheet_id).is_not(None)))
    ).all()

    passages = await retrieve(
        db, embedder, reranker, "customers of each region", configurations=FULL_TEXT
    )

    assert len(chunks) == 2
    assert all(table_id is not None and page_id is None for table_id, page_id in chunks)
    best = passages[0]
    assert best.document_id == regional_figures
    assert best.location == SheetLocation(sheet="Spending", first_row=4, last_row=9)
    assert best.table_id is not None


# --- reading a sheet ---


@pytest.mark.parametrize(
    ("headers", "names"),
    [
        pytest.param(["Region", "Customers"], ["region", "customers"], id="english"),
        pytest.param(["المدينة", "السنة"], ["column_1", "column_2"], id="arabic"),
        # A year as a header: a name cannot start with a digit.
        pytest.param(["2017", "2016"], ["c_2017", "c_2016"], id="years"),
        pytest.param(["Spending (million $)"], ["spending_million"], id="punctuation"),
        # An SQL keyword would have to be quoted in every query.
        pytest.param(["Select", "From"], ["select_col", "from_col"], id="keywords"),
        pytest.param(["Unit", "unit", "UNIT"], ["unit", "unit_2", "unit_3"], id="repeated"),
        # The table's own column is not given to a header.
        pytest.param(["Source row"], ["source_row_2"], id="source-row"),
        pytest.param(["", "Unit"], ["column_1", "unit"], id="no-header"),
    ],
)
def test_column_names_are_ascii_unquoted_and_unique(headers: list[str], names: list[str]) -> None:
    assert column_names(headers) == names


def test_a_sheet_with_more_columns_than_allowed_has_no_table(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.append([f"Column {n}" for n in range(extract_module.MAX_COLUMNS + 1)])
    sheet.append(list(range(extract_module.MAX_COLUMNS + 1)))
    path = tmp_path / "wide.xlsx"
    workbook.save(path)

    [read] = read_workbook(path).sheets

    assert read.table is None
    assert read.reason == f"it has more than {extract_module.MAX_COLUMNS} columns"


def test_a_sheet_with_more_rows_than_allowed_has_no_table(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(extract_module, "MAX_SHEET_ROWS", 3)
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    for row in [["Region", "Customers"], ["North", 1], ["South", 2], ["East", 3]]:
        sheet.append(row)
    path = tmp_path / "long.xlsx"
    workbook.save(path)

    [read] = read_workbook(path).sheets

    assert read.table is None
    assert read.reason == "it has more than 3 rows"


def test_dates_and_zeros_are_read_whatever_digits_they_are_written_in(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    for row in [
        ["Opened", "Customers", "Branches"],
        ["\u0662\u0660\u0662\u0664-\u0660\u0661-\u0661\u0665", 12, 3],  # 2024-01-15
        # A row of zeros is a row, not an empty one.
        [None, 0, 0],
        ["2024-02-01", 7, 1],
    ]:
        sheet.append(row)
    path = tmp_path / "dates.xlsx"
    workbook.save(path)

    [read] = read_workbook(path).sheets

    assert read.table is not None
    assert [column.type for column in read.table.columns] == ["date", "numeric", "numeric"]
    assert [number for number, _ in read.table.rows] == [2, 3, 4]
    assert read.table.rows[0][1][0] == date(2024, 1, 15)


def test_a_sheet_of_many_distinct_names_is_described_in_one_chunk_quickly(
    tmp_path: Path,
) -> None:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    sheet.append(["Customer", "Orders"])
    for number in range(20_000):
        sheet.append([f"customer-{number}", number])
    path = tmp_path / "customers.xlsx"
    workbook.save(path)
    [read] = read_workbook(path).sheets
    assert read.table is not None

    started = time.monotonic()
    description = describe_table('sheet "Customers"', read.table)

    assert time.monotonic() - started < 2
    assert estimated_tokens(description) <= MAX_CHUNK_TOKENS
    assert "customer-0" in description


def test_a_sheet_that_declares_a_huge_size_is_read_as_the_rows_it_has(tmp_path: Path) -> None:
    """
    A sheet's XML may declare its size: a few bytes saying 16,384 columns
    by 2,000 rows would have every row padded to it, 32 million cells.
    """
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    for row in [["Region", "Customers"], ["North", 18400]]:
        sheet.append(row)
    sheet["A2000"] = "South"
    written = tmp_path / "written.xlsx"
    workbook.save(written)
    path = tmp_path / "padded.xlsx"
    with zipfile.ZipFile(written) as source, zipfile.ZipFile(path, "w") as target:
        for entry in source.infolist():
            content = source.read(entry)
            if entry.filename == "xl/worksheets/sheet1.xml":
                content = re.sub(
                    rb'<dimension ref="[^"]*"', b'<dimension ref="A1:XFD2000"', content
                )
            target.writestr(entry, content)

    tracemalloc.start()
    try:
        [read] = read_workbook(path).sheets
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak < 20_000_000
    assert read.table is not None
    assert [number for number, _ in read.table.rows] == [2, 2000]


def test_a_column_of_numbers_with_a_word_in_it_is_text(tmp_path: Path) -> None:
    workbook = Workbook()
    sheet = workbook.active
    assert sheet is not None
    for row in [
        ["Region", "Customers", "Opened"],
        ["North", 12, "2021-03-01"],
        ["South", "n/a", "soon"],
    ]:
        sheet.append(row)
    path = tmp_path / "mixed.xlsx"
    workbook.save(path)

    [read] = read_workbook(path).sheets

    assert read.table is not None
    assert [column.type for column in read.table.columns] == ["text", "text", "text"]
    assert read.table.rows[0][1] == ["North", "12", "2021-03-01"]
