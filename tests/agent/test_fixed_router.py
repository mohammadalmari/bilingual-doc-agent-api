"""
The agent's fixed router, over HTTP: the question is searched as asked, the
model says whether it is one for a table when a table was found, and a
table question queries the best table once. The table route itself (a
search, then a query) is covered by tests/answering, which run in this
mode; here is how the router decides. The fixture documents are ingested by
the real stages; the chat model is scripted, its route included.
"""

from typing import Any

import pytest
from httpx import AsyncClient

from tests.answering.conftest import Say, ScriptedChatModel
from tests.helpers import ask, named

pytestmark = pytest.mark.anyio

PIPELINE = Say("The authority replaced 42 kilometres of pipeline.", citing=("42 kilometres",))


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    # The router as the setting names it, not as the tests' default.
    return {"agent_mode": "router"}


def steps(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    return [data["step"] for data in named(events, "status")]


@pytest.mark.parametrize(
    "route",
    [
        pytest.param("documents", id="documents"),
        # Not a route: the question is answered from the passages as they are.
        pytest.param("spreadsheet", id="not-a-route"),
    ],
)
async def test_a_question_the_router_sends_to_the_documents_is_answered_without_a_query(
    client: AsyncClient,
    english_report: str,
    regional_figures: str,
    chat_model: ScriptedChatModel,
    route: str,
) -> None:
    chat_model.route = route
    chat_model.script = [PIPELINE]

    events = await ask(client, "How much pipeline did the authority replace?")

    assert steps(events) == ["searching", "answering"]
    # Asked for the route once: a table was among the passages found.
    assert len(chat_model.decisions) == 1
    assert len(chat_model.prompts) == 1
    [citation] = named(events, "citation")
    assert citation["document_id"] == english_report


async def test_with_no_table_found_the_router_asks_the_model_nothing_before_answering(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.script = [PIPELINE]

    events = await ask(client, "How much pipeline did the authority replace?")

    assert steps(events) == ["searching", "answering"]
    assert chat_model.decisions == []


async def test_a_table_question_queries_one_table_once(
    client: AsyncClient, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.sql = (
        "SELECT region, customers FROM example_regional_figures_2023_sheet_1 WHERE region = 'West'"
    )
    chat_model.script = [Say("The West region has 21,300 customers.", citing=("21300",))]

    events = await ask(client, "How many customers does the West region have?")

    assert steps(events) == ["searching", "querying", "answering"]
    # The route, then the query and the answer.
    assert len(chat_model.decisions) == 1
    assert len(chat_model.prompts) == 2
    [final] = named(events, "final")
    assert final["usage"] == {"input_tokens": 3 * 120, "output_tokens": 3 * 30}


async def test_a_report_asked_of_the_router_is_answered_as_a_question(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    """The router has no `draft_report`: a report request gets an ordinary answer."""
    chat_model.script = [PIPELINE]
    chat_model.report_plan = [("Network maintenance", "kilometres")]

    events = await ask(client, "Write a report on the authority's pipeline work.")

    assert steps(events) == ["searching", "answering"]
    [final] = named(events, "final")
    assert final["refusal"] is False
    assert final["report"] is None
    assert chat_model.plans_asked == []


async def test_a_summary_asked_of_the_router_is_answered_as_a_question(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    """The router has no `summarize_document`: a summary request gets an ordinary answer."""
    chat_model.script = [PIPELINE]
    chat_model.summary_notes = [PIPELINE]

    events = await ask(client, "Summarise the authority's report on its pipeline work.")

    assert steps(events) == ["searching", "answering"]
    [final] = named(events, "final")
    assert final["refusal"] is False
    assert chat_model.notes_asked == []
