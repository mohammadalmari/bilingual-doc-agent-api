"""
Questions answered from a table in a PDF: the table path, cited to the
page the table is on. Over HTTP, with the fixture PDF of ruled tables
ingested by the real stages, a deterministic embedder and a scripted chat
model that writes the query a test gives it.
"""

import pytest
from httpx import AsyncClient

from tests.answering.conftest import Say, ScriptedChatModel
from tests.helpers import TABLES_REPORT_TITLE, ask, named

pytestmark = pytest.mark.anyio


async def test_a_number_question_is_answered_from_a_pdf_table_and_cites_its_page(
    client: AsyncClient, tables_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.sql = (
        "SELECT plant, output_2023_m3_per_day FROM example_treatment_report_2023_page_3_table_1 "
        "WHERE plant = 'Southmere'"
    )
    chat_model.script = [
        Say("The Southmere plant put out 71,200 cubic metres a day in 2023.", citing=("71200",))
    ]

    events = await ask(client, "What was the Southmere plant's output in 2023?")

    assert [data["step"] for data in named(events, "status")] == [
        "searching",
        "querying",
        "answering",
    ]
    [citation] = named(events, "citation")
    assert citation["document_id"] == tables_report
    assert citation["document_title"] == {"en": TABLES_REPORT_TITLE, "ar": None}
    # The physical page the table is on, with the label printed on it.
    assert citation["locator"] == {"type": "page", "page": 3, "page_label": "2"}
    assert "71200" in citation["snippet"]
    [final] = named(events, "final")
    assert final["refusal"] is False
    assert final["citations"] == [citation]
