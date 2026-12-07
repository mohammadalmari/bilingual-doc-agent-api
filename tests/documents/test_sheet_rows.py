"""
The rows endpoint: the rows a sheet locator points at. Over HTTP, with the
fixture spreadsheet ingested by the real stages. That a citation's locator
leads to its rows is in tests/answering/test_table_questions.py.

Not covered here because it does not exist yet: a caller who is not signed
in (the API does not check a login before ticket 29).
"""

import pytest
from httpx import AsyncClient

from tests.helpers import sheet_rows_path

pytestmark = pytest.mark.anyio


async def test_a_range_gives_the_table_s_rows_in_it_without_the_sheet_s_empty_ones(
    client: AsyncClient, regional_figures: str
) -> None:
    """Row 7 of the sheet is empty; row 1 is the sheet's title, above the table."""
    response = await client.get(
        sheet_rows_path(regional_figures, "Spending"), params={"first_row": 1, "last_row": 8}
    )

    assert response.status_code == 200
    assert [row["source_row"] for row in response.json()["rows"]] == [4, 5, 6, 8]


async def test_the_rows_of_an_arabic_sheet_come_with_its_arabic_headers_and_numbers(
    client: AsyncClient, regional_figures: str
) -> None:
    response = await client.get(
        sheet_rows_path(regional_figures, "المدن"), params={"first_row": 2, "last_row": 4}
    )

    assert response.status_code == 200
    body = response.json()
    assert [column["header"] for column in body["columns"]] == ["المدينة", "عدد الركاب", "السنة"]
    # Counts written in Arabic-Indic digits are numbers.
    assert body["rows"][1] == {"source_row": 3, "values": ["الزرقاء", 3400, 2021]}


@pytest.mark.parametrize(
    ("document_id", "sheet"),
    [
        pytest.param("example-regional-figures-2023", "Nowhere", id="no-such-sheet"),
        # A sheet with one line of text has no table.
        pytest.param("example-regional-figures-2023", "Notes", id="a-sheet-without-a-table"),
        pytest.param("no-such-document", "Spending", id="no-such-document"),
        pytest.param("..", "Spending", id="not-a-document-id"),
    ],
)
async def test_the_rows_of_a_sheet_that_is_not_there_are_not_found(
    client: AsyncClient, regional_figures: str, document_id: str, sheet: str
) -> None:
    response = await client.get(
        sheet_rows_path(document_id, sheet), params={"first_row": 1, "last_row": 9}
    )

    assert response.status_code == 404


@pytest.mark.parametrize(
    "params",
    [
        pytest.param({"first_row": 9, "last_row": 4}, id="reversed"),
        pytest.param({"first_row": 0, "last_row": 4}, id="row-zero"),
        pytest.param({"first_row": 4}, id="no-last-row"),
        pytest.param({"first_row": "four", "last_row": 9}, id="not-a-number"),
    ],
)
async def test_a_range_that_is_not_one_is_refused(
    client: AsyncClient, regional_figures: str, params: dict[str, str | int]
) -> None:
    response = await client.get(sheet_rows_path(regional_figures, "Spending"), params=params)

    assert response.status_code == 422


async def test_a_range_outside_the_table_has_no_rows(
    client: AsyncClient, regional_figures: str
) -> None:
    response = await client.get(
        sheet_rows_path(regional_figures, "Spending"), params={"first_row": 50, "last_row": 60}
    )

    assert response.status_code == 200
    body = response.json()
    assert (body["first_row"], body["last_row"]) == (50, 60)
    assert body["rows"] == []
