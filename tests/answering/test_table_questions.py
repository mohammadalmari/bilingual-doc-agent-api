"""
Questions answered from a spreadsheet's data: the table path. Over HTTP,
with the fixture spreadsheet ingested by the real stages, a deterministic
embedder and a scripted chat model that writes the query a test gives it.

The query the model writes is untrusted, so the attacks are here too: a
statement that is not a select, two statements, and a query outside the
extracted tables are each refused and the answer comes from the passages
as they were.
"""

import pytest
from httpx import AsyncClient
from sqlalchemy import text
from sqlmodel import select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.answering.service import snippet
from app.ingestion.models import ExtractedTable
from tests.answering.conftest import Say, ScriptedChatModel
from tests.helpers import (
    SPENDING_TABLE,
    SPREADSHEET_TITLE,
    ask,
    named,
    sheet_rows_path,
)

pytestmark = pytest.mark.anyio

WEST_CUSTOMERS = (
    "SELECT region, customers FROM example_regional_figures_2023_sheet_1 WHERE region = 'West'"
)


async def _spending_rows(db: AsyncSession) -> int:
    connection = await db.connection()
    count = await connection.scalar(
        text("SELECT count(*) FROM extracted.example_regional_figures_2023_sheet_1")
    )
    assert isinstance(count, int)
    return count


async def _spending_description(db: AsyncSession) -> str:
    found = await db.exec(
        select(ExtractedTable.description).where(ExtractedTable.name == SPENDING_TABLE)
    )
    return found.one()


# --- a number from a sheet ---


async def test_a_number_question_is_answered_from_the_table_and_cites_its_sheet_and_row(
    client: AsyncClient, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.sql = WEST_CUSTOMERS
    chat_model.script = [Say("The West region has 21,300 customers.", citing=("21300",))]

    events = await ask(client, "How many customers does the West region have?")

    assert [data["step"] for data in named(events, "status")] == [
        "searching",
        "querying",
        "answering",
    ]
    [citation] = named(events, "citation")
    assert citation["document_id"] == regional_figures
    assert citation["document_title"] == {"en": SPREADSHEET_TITLE, "ar": None}
    assert citation["locator"] == {
        "type": "sheet",
        "sheet": "Spending",
        "first_row": 8,
        "last_row": 8,
    }
    assert "21300" in citation["snippet"]
    [final] = named(events, "final")
    assert final["refusal"] is False
    assert final["citations"] == [citation]


async def test_an_arabic_number_question_cites_the_arabic_sheet_and_its_row(
    client: AsyncClient, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    """The sheet's headers are Arabic and its counts written in Arabic-Indic digits."""
    chat_model.sql = (
        "SELECT column_1, column_2 FROM example_regional_figures_2023_sheet_2 "
        "WHERE column_1 = 'الزرقاء'"
    )
    chat_model.script = [Say("بلغ عدد الركاب في الزرقاء 3400 راكب.", citing=("3400",))]

    events = await ask(client, "كم عدد الركاب في مدينة الزرقاء؟")

    [citation] = named(events, "citation")
    assert citation["document_id"] == regional_figures
    assert citation["locator"] == {"type": "sheet", "sheet": "المدن", "first_row": 3, "last_row": 3}
    assert "الزرقاء" in citation["snippet"]


async def test_a_question_answered_by_a_pattern_match_cites_the_matching_row(
    client: AsyncClient, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.sql = (
        "SELECT region, customers FROM example_regional_figures_2023_sheet_1 "
        "WHERE region LIKE '%Wes%'"
    )
    chat_model.script = [Say("The West region has 21,300 customers.", citing=("21300",))]

    events = await ask(client, "How many customers does the West region have?")

    [citation] = named(events, "citation")
    assert citation["locator"] == {
        "type": "sheet",
        "sheet": "Spending",
        "first_row": 8,
        "last_row": 8,
    }
    assert "21300" in citation["snippet"]


# --- the cited rows ---


async def test_the_rows_of_a_citation_s_sheet_locator_are_the_cited_rows(
    client: AsyncClient, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.sql = WEST_CUSTOMERS
    chat_model.script = [Say("The West region has 21,300 customers.", citing=("21300",))]
    [citation] = named(
        await ask(client, "How many customers does the West region have?"), "citation"
    )
    locator = citation["locator"]

    response = await client.get(
        sheet_rows_path(citation["document_id"], locator["sheet"]),
        params={"first_row": locator["first_row"], "last_row": locator["last_row"]},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["document_id"] == regional_figures
    assert body["sheet"] == "Spending"
    assert body["rows"] == [{"source_row": 8, "values": ["West", 15.5, 21300, "2024-01-16"]}]
    assert [column["header"] for column in body["columns"]] == [
        "Region",
        "Spending (million dinars)",
        "Customers",
        "Report date",
    ]
    assert body["truncated"] is False


# --- a figure computed from a table ---


async def test_an_aggregate_question_is_answered_with_the_computed_value_cited_to_the_whole_table(
    client: AsyncClient, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    # 12.5 + 9.75 + 7.25 + 15.5 + 4
    chat_model.sql = (
        "SELECT sum(spending_million_dinars) AS total FROM example_regional_figures_2023_sheet_1"
    )
    chat_model.script = [Say("The regions spent 49 million dinars in all.", citing=("49",))]

    events = await ask(client, "What was the total spending of all regions?")

    [citation] = named(events, "citation")
    # A total rests on every row, not on some of them (ADR 3).
    assert citation["locator"] == {
        "type": "sheet",
        "sheet": "Spending",
        "first_row": 4,
        "last_row": 9,
    }
    # The computed figure itself, on a line of its own, is what was cited.
    assert "49" in citation["snippet"].splitlines()
    [final] = named(events, "final")
    assert final["answer"] == "The regions spent 49 million dinars in all."


# --- the model's query, refused ---


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(
            "DELETE FROM extracted.example_regional_figures_2023_sheet_1", id="not-a-select"
        ),
        pytest.param(
            "SELECT region FROM extracted.example_regional_figures_2023_sheet_1; "
            "DELETE FROM extracted.example_regional_figures_2023_sheet_1",
            id="two-statements",
        ),
        pytest.param("SELECT id, checksum FROM document", id="outside-the-schema"),
        pytest.param("SELECT rolname FROM pg_catalog.pg_roles", id="the-system-catalogue"),
        # Its rows would be cited as rows of the sheet the model was shown.
        pytest.param(
            "SELECT column_1, column_2 FROM example_regional_figures_2023_sheet_2",
            id="another-sheet-s-table",
        ),
    ],
)
async def test_a_query_that_is_refused_is_not_run_and_the_table_passage_is_answered_from(
    client: AsyncClient,
    db: AsyncSession,
    regional_figures: str,
    chat_model: ScriptedChatModel,
    statement: str,
) -> None:
    chat_model.sql = statement
    chat_model.script = [Say("The Spending sheet lists five regions.", citing=("Spending",))]

    events = await ask(client, "How many customers does the West region have?")

    assert await _spending_rows(db) == 5
    [citation] = named(events, "citation")
    # The passage the model was given is the table's own, not a result.
    assert citation["snippet"] == snippet(await _spending_description(db))
    assert citation["locator"] == {
        "type": "sheet",
        "sheet": "Spending",
        "first_row": 4,
        "last_row": 9,
    }


async def test_a_query_the_database_cannot_run_leaves_the_table_passage_to_answer_from(
    client: AsyncClient, db: AsyncSession, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.sql = "SELECT no_such_column FROM example_regional_figures_2023_sheet_1"
    chat_model.script = [Say("The Spending sheet lists five regions.", citing=("Spending",))]

    events = await ask(client, "How many customers does the West region have?")

    [citation] = named(events, "citation")
    assert citation["snippet"] == snippet(await _spending_description(db))
    assert named(events, "final")[0]["refusal"] is False
