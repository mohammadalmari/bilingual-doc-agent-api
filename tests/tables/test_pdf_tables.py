"""
PDF tables: what the first stage leaves in the database for the fixture PDF
with ruled tables (extracted tables located at their pages, their catalogue
rows), the chunk the next stage makes of each, and how a page's tables are
read. Against the test database, with the real stages.
"""

import unicodedata
from decimal import Decimal

import pymupdf
import pytest
from sqlalchemy import text
from sqlmodel import col, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.chunk import chunk
from app.ingestion.embed import embed
from app.ingestion.extract import extract
from app.ingestion.models import Chunk, ExtractedTable, Page, Sheet
from app.retrieval.service import PageLocation, retrieve
from app.tables.extract import extract_spreadsheet, table_region
from app.tables.pdf import FoundTable, find_tables, store_page_tables
from tests.helpers import (
    ARABIC_PLANTS_TABLE,
    ENGLISH_REPORT_PDF,
    FULL_TEXT,
    PLANTS_TABLE,
    SPREADSHEET,
    TABLES_REPORT,
    TABLES_REPORT_PDF,
    HashingEmbedder,
    OrderKeepingReranker,
)

pytestmark = pytest.mark.anyio


async def _catalogue(db: AsyncSession) -> list[tuple[ExtractedTable, Page]]:
    found = await db.exec(
        select(ExtractedTable, Page)
        .join(Page, col(Page.id) == col(ExtractedTable.page_id))
        .order_by(col(Page.number))
    )
    return [(table, page) for table, page in found.all()]


async def _extracted_tables(db: AsyncSession) -> list[str]:
    """The fixture document's tables in the extracted schema. Other tests' outlive their rows."""
    connection = await db.connection()
    found = await connection.scalars(
        text(
            "SELECT tablename FROM pg_tables WHERE schemaname = 'extracted' "
            "AND tablename LIKE 'example_treatment_report_2023%' ORDER BY 1"
        )
    )
    return list(found)


async def test_each_ruled_table_becomes_an_extracted_table_whose_catalogue_entry_is_its_page(
    db: AsyncSession,
) -> None:
    report = await extract(db, TABLES_REPORT_PDF, TABLES_REPORT)

    assert report.tables == 2
    [(plants, english_page), (arabic, arabic_page)] = await _catalogue(db)
    assert (english_page.number, english_page.label) == (3, "2")
    assert (arabic_page.number, arabic_page.label) == (4, "3")
    assert plants.document_id == TABLES_REPORT.id
    assert plants.sheet_id is None
    assert (plants.name, plants.page_position) == (PLANTS_TABLE, 1)
    assert plants.columns == [
        {"name": "plant", "header": "Plant", "type": "text"},
        {"name": "capacity_m3_per_day", "header": "Capacity (m3 per day)", "type": "numeric"},
        {"name": "output_2023_m3_per_day", "header": "Output 2023 (m3 per day)", "type": "numeric"},
    ]
    assert (plants.first_row, plants.last_row, plants.row_count) == (2, 4, 3)
    assert "page 3" in plants.description
    assert "Northgate" in plants.description
    assert arabic.name == ARABIC_PLANTS_TABLE


async def test_a_pdf_table_s_numbers_are_numbers_the_table_reader_can_sum(
    db: AsyncSession,
) -> None:
    await extract(db, TABLES_REPORT_PDF, TABLES_REPORT)

    connection = await db.connection()
    await connection.execute(text("SET LOCAL ROLE table_reader"))
    total = await connection.scalar(
        text(
            "SELECT sum(capacity_m3_per_day) "
            "FROM extracted.example_treatment_report_2023_page_3_table_1"
        )
    )

    assert total == Decimal(245_000)


async def test_an_arabic_table_reads_letter_for_letter_with_columns_kept_as_on_the_page(
    db: AsyncSession,
) -> None:
    """
    The finder's own text reverses each Arabic cell letter by letter; the
    cells are read as page text is. Columns stay in their order on the
    page, from the left, so the first one read is the last one stored.
    """
    await extract(db, TABLES_REPORT_PDF, TABLES_REPORT)

    [_, (arabic, _)] = await _catalogue(db)
    assert arabic.columns == [
        {"name": "column_1", "header": "الطاقة اليومية", "type": "numeric"},
        {"name": "column_2", "header": "المحطة", "type": "text"},
    ]
    connection = await db.connection()
    rows = await connection.execute(
        text(
            "SELECT source_row, column_1, column_2 "
            "FROM extracted.example_treatment_report_2023_page_4_table_1 ORDER BY 1"
        )
    )
    assert [tuple(row) for row in rows] == [
        (2, Decimal(1200), "الشمالية"),
        (3, Decimal(800), "الجنوبية"),
        # Written ٤٥٠ on the page.
        (4, Decimal(450), "الغربية"),
    ]


async def test_each_pdf_table_is_one_chunk_on_its_page_that_search_finds_at_that_page(
    db: AsyncSession, embedder: HashingEmbedder
) -> None:
    await extract(db, TABLES_REPORT_PDF, TABLES_REPORT)
    await chunk(db, TABLES_REPORT.id, configurations=FULL_TEXT)
    await embed(db, embedder, TABLES_REPORT.id)

    tables = await db.exec(
        select(Chunk, ExtractedTable).join(
            ExtractedTable, col(ExtractedTable.id) == col(Chunk.table_id)
        )
    )
    found = tables.all()
    assert len(found) == 2
    for table_chunk, table in found:
        assert table_chunk.page_id == table.page_id
        assert table_chunk.sheet_id is None
        assert table_chunk.text == table.description

    passages = await retrieve(
        db,
        embedder,
        OrderKeepingReranker(),
        "Northgate capacity",
        configurations=FULL_TEXT,
    )
    [table_passage] = [passage for passage in passages if passage.table_id is not None][:1]
    assert table_passage.location == PageLocation(number=3, label="2")


async def test_extracting_again_replaces_the_tables_and_leaves_no_old_one_behind(
    db: AsyncSession,
) -> None:
    await extract(db, TABLES_REPORT_PDF, TABLES_REPORT)
    await extract(db, TABLES_REPORT_PDF, TABLES_REPORT)

    assert len(await _catalogue(db)) == 2
    assert await _extracted_tables(db) == sorted([PLANTS_TABLE, ARABIC_PLANTS_TABLE])


async def test_a_spreadsheet_extracted_again_as_a_pdf_keeps_none_of_its_sheet_tables(
    db: AsyncSession,
) -> None:
    await extract_spreadsheet(db, SPREADSHEET, TABLES_REPORT)
    await extract(db, TABLES_REPORT_PDF, TABLES_REPORT)

    assert (await db.exec(select(Sheet))).all() == []
    assert await _extracted_tables(db) == sorted([PLANTS_TABLE, ARABIC_PLANTS_TABLE])


async def test_a_pdf_with_no_ruled_table_has_no_extracted_table(db: AsyncSession) -> None:
    report = await extract(db, ENGLISH_REPORT_PDF, TABLES_REPORT)

    assert report.tables == 0
    assert "tables" not in report.describe()
    assert await _catalogue(db) == []


def test_the_finder_s_own_text_would_reverse_the_arabic_cells() -> None:
    """Why cells are read as page text: kept so a PyMuPDF that fixes it is noticed."""
    with pymupdf.open(TABLES_REPORT_PDF) as pdf:
        page = pdf[3]
        [finder_table] = page.find_tables().tables
        [found] = find_tables(page, 4)

    finder_header = unicodedata.normalize("NFKC", finder_table.extract()[0][1] or "")
    assert finder_header == "المحطة"[::-1]
    assert found.cells[0][1] == "المحطة"


async def test_a_found_table_with_no_table_region_is_not_stored(db: AsyncSession) -> None:
    """A finder table no row of which has two filled cells, as a list of figures can be."""
    await extract(db, ENGLISH_REPORT_PDF, TABLES_REPORT)
    page = (await db.exec(select(Page).where(Page.number == 1))).one()
    cells: list[list[str | None]] = [["Plant", None], ["Northgate", None]]
    region = table_region([(index, list[object](row)) for index, row in enumerate(cells, 1)])
    assert region == "no row has two or more filled cells"
    found = FoundTable(page=1, position=1, box=(0, 0, 1, 1), cells=cells, table=None, reason=region)

    assert await store_page_tables(db, TABLES_REPORT.id, page, [found]) == 0
    assert await _catalogue(db) == []
