"""
The agent with free tool choice, over HTTP: the model chooses which of
`search_documents` and `query_table` to call, and how often, and the answer
is written from what they found. The fixture documents are ingested by the
real stages; the embedder is deterministic and the chat model scripted,
tool calls included.

The model's tool arguments are untrusted, so the attacks are here too: a
query that is not a select, that reads outside the extracted tables, or that
reads a table no search has shown.
"""

import logging
from collections.abc import Sequence
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy import text
from sqlmodel.ext.asyncio.session import AsyncSession

from app.agent.graph import MAX_TOOL_ROUNDS
from app.agent.tools import MAX_PASSAGES, MAX_TOOL_CALLS
from app.answering.service import snippet
from app.ingestion.text import word_scripts
from app.retrieval.reranker import get_reranker
from tests.answering.conftest import Say, ScriptedChatModel, shown_passages
from tests.helpers import SPENDING_TABLE, OrderKeepingReranker, ask, named

pytestmark = pytest.mark.anyio

EVENT_NAMES = {"status", "token", "citation", "final", "error"}
WEST_CUSTOMERS = (
    "SELECT region, customers FROM example_regional_figures_2023_sheet_1 WHERE region = 'West'"
)
WEST_QUESTION = "How many customers does the West region have?"
PIPELINE = Say("The authority replaced 42 kilometres of pipeline.", citing=("42 kilometres",))
REVENUE = Say("Revenue was 58.3 million dinars.", citing=("58.3 million dinars",))


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    return {"agent_mode": "tools"}


def search(question: str, **narrowed: Any) -> tuple[str, dict[str, Any]]:
    return ("search_documents", {"question": question, **narrowed})


def query(sql: str) -> tuple[str, dict[str, Any]]:
    return ("query_table", {"sql": sql})


def steps(events: list[tuple[str, dict[str, Any]]]) -> list[str]:
    return [data["step"] for data in named(events, "status")]


async def _spending_description(db: AsyncSession) -> str:
    connection = await db.connection()
    found = await connection.scalar(
        text("SELECT description FROM extracted_table WHERE name = :name"),
        {"name": SPENDING_TABLE},
    )
    assert isinstance(found, str)
    return found


# --- a search, then a table query ---


@pytest.mark.parametrize(
    ("question", "sql", "said", "locator"),
    [
        pytest.param(
            WEST_QUESTION,
            WEST_CUSTOMERS,
            Say("The West region has 21,300 customers.", citing=("21300",)),
            {"type": "sheet", "sheet": "Spending", "first_row": 8, "last_row": 8},
            id="english",
        ),
        # The sheet's headers are Arabic and its counts in Arabic-Indic digits.
        pytest.param(
            "كم عدد الركاب في مدينة الزرقاء؟",
            "SELECT column_1, column_2 FROM example_regional_figures_2023_sheet_2 "
            "WHERE column_1 = 'الزرقاء'",
            Say("بلغ عدد الركاب في الزرقاء 3400 راكب.", citing=("3400",)),
            {"type": "sheet", "sheet": "المدن", "first_row": 3, "last_row": 3},
            id="arabic",
        ),
    ],
)
async def test_a_question_needing_a_search_then_a_table_query_cites_the_rows_the_query_returned(
    client: AsyncClient,
    regional_figures: str,
    chat_model: ScriptedChatModel,
    question: str,
    sql: str,
    said: Say,
    locator: dict[str, Any],
) -> None:
    chat_model.tool_calls = [[search(question)], [query(sql)]]
    chat_model.script = [said]

    events = await ask(client, question)

    names = [name for name, _ in events]
    assert set(names) <= EVENT_NAMES
    assert steps(events) == ["searching", "querying", "answering"]
    [citation] = named(events, "citation")
    assert citation["document_id"] == regional_figures
    assert citation["locator"] == locator
    [final] = named(events, "final")
    assert names[-1] == "final"
    assert final["refusal"] is False
    assert final["citations"] == [citation]
    # Asked three times which tool to call (the third: none), and once to answer.
    assert len(chat_model.decisions) == 3
    assert len(chat_model.prompts) == 1
    assert final["usage"] == {"input_tokens": 4 * 120, "output_tokens": 4 * 30}


async def test_a_question_split_into_two_searches_is_answered_from_both_each_passage_shown_once(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.tool_calls = [[search("pipeline replaced"), search("revenue")]]
    chat_model.script = [PIPELINE, REVENUE]

    events = await ask(client, "How much pipeline was replaced, and what was the revenue?")

    assert steps(events) == ["searching", "searching", "answering"]
    pipeline, revenue = named(events, "citation")
    assert pipeline["locator"]["page"] == 3
    assert revenue["locator"]["page"] == 5
    shown = shown_passages(chat_model.prompts[0])
    texts = [passage for _, passage in shown]
    assert len(set(texts)) == len(texts)


async def test_a_question_about_the_documents_text_is_answered_without_a_table_query(
    client: AsyncClient, english_report: str, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.script = [PIPELINE]

    events = await ask(client, "How much pipeline did the authority replace?")

    assert steps(events) == ["searching", "answering"]
    [citation] = named(events, "citation")
    assert citation["document_id"] == english_report


async def test_a_follow_up_is_searched_and_judged_as_the_standalone_question_it_means(
    app: FastAPI,
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    reranker: OrderKeepingReranker,
) -> None:
    """The model is given the rewritten question; refusal layer one judges it, too."""
    chat_model.script = [PIPELINE]
    first = await ask(client, "How much pipeline was replaced?")
    [answered] = named(first, "final")
    app.dependency_overrides[get_reranker] = lambda: reranker
    chat_model.rewrites = [
        ("How much pipeline was replaced?", "What was the authority's revenue for the year?")
    ]
    chat_model.script = [REVENUE]

    events = await ask(client, "And its revenue?", answered["thread_id"])

    assert set(reranker.questions) == {"What was the authority's revenue for the year?"}
    [citation] = named(events, "citation")
    assert citation["locator"]["page"] == 5


# --- narrowing a search ---


@pytest.mark.parametrize(
    ("language", "letters"),
    [pytest.param("ar", "arabic", id="arabic"), pytest.param("en", "other", id="english")],
)
async def test_a_search_narrowed_to_a_language_shows_only_passages_in_it(
    client: AsyncClient,
    english_report: str,
    arabic_report: str,
    chat_model: ScriptedChatModel,
    language: str,
    letters: str,
) -> None:
    chat_model.tool_calls = [[search("revenue الإيرادات", language=language)]]
    chat_model.answerable = False

    await ask(client, "What was the revenue?")

    shown = [passage for _, passage in shown_passages(chat_model.prompts[0])]
    assert shown
    for passage in shown:
        arabic, other = word_scripts(passage)
        assert (arabic if letters == "arabic" else other) > 0
        assert (other if letters == "arabic" else arabic) <= (arabic + other) / 5


async def test_a_search_narrowed_to_dates_no_document_was_published_in_is_refused_unasked(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.tool_calls = [[search("pipeline", published_from="2030-01-01")]]

    events = await ask(client, "How much pipeline was replaced?")

    assert steps(events) == ["searching"]
    [final] = named(events, "final")
    assert final["refusal"] is True
    assert chat_model.prompts == []


# --- refusals, as before the agent ---


class LowScoringReranker:
    """A re-ranker that scores every passage below the threshold."""

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        return [0.0001] * len(texts)


async def test_a_question_whose_searches_find_nothing_close_is_refused_without_the_answer_model(
    app: FastAPI, client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    app.dependency_overrides[get_reranker] = LowScoringReranker
    chat_model.tool_calls = [[search("pipeline")], [search("kilometres")]]

    events = await ask(client, "How much pipeline was replaced?")

    assert steps(events) == ["searching", "searching"]
    [final] = named(events, "final")
    assert final["refusal"] is True
    assert chat_model.prompts == []
    # Nothing that far from the question was shown to the model either.
    assert all(shown_passages(decision) == [] for decision in chat_model.decisions)


class SearchKeyedReranker:
    """A re-ranker that finds passages close only to the search "pipeline"."""

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        return [0.99 if question == "pipeline" else 0.0001] * len(texts)


async def test_a_question_the_model_searches_as_something_close_is_still_refused_at_the_threshold(
    app: FastAPI, client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    """Refusal layer one judges the person's question, not the model's search."""
    app.dependency_overrides[get_reranker] = SearchKeyedReranker
    chat_model.tool_calls = [[search("pipeline")]]

    events = await ask(client, "What was the population of Mars in 1850?")

    # The search was close enough to show the model its passages...
    assert shown_passages(chat_model.decisions[-1]) != []
    # ...but none is close to the question, so the answer model is not asked.
    [final] = named(events, "final")
    assert final["refusal"] is True
    assert chat_model.prompts == []


async def test_a_model_that_searches_nothing_gets_a_refusal_without_the_answer_model(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.tool_calls = [[]]

    events = await ask(client, "How much pipeline was replaced?")

    assert [name for name, _ in events] == ["final"]
    [final] = named(events, "final")
    assert final["refusal"] is True
    assert final["citations"] == []
    assert chat_model.prompts == []


async def test_an_answer_resting_on_an_invented_handle_is_retried_then_refused(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.script = [Say("The authority replaced 42 kilometres.", handles=("P99",))]

    events = await ask(client, "How much pipeline was replaced?")

    assert named(events, "citation") == []
    [final] = named(events, "final")
    assert final["refusal"] is True
    assert len(chat_model.prompts) == 2


# --- the model's queries, untrusted ---


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param(
            "DELETE FROM extracted.example_regional_figures_2023_sheet_1", id="not-a-select"
        ),
        pytest.param(
            "SELECT region FROM example_regional_figures_2023_sheet_1; "
            "DELETE FROM example_regional_figures_2023_sheet_1",
            id="two-statements",
        ),
        pytest.param("SELECT id, checksum FROM document", id="outside-the-schema"),
        pytest.param("SELECT rolname FROM pg_catalog.pg_roles", id="the-system-catalogue"),
    ],
)
async def test_a_query_that_is_refused_is_not_run_and_the_table_passage_is_answered_from(
    client: AsyncClient,
    db: AsyncSession,
    regional_figures: str,
    chat_model: ScriptedChatModel,
    statement: str,
) -> None:
    chat_model.tool_calls = [[search(WEST_QUESTION)], [query(statement)]]
    chat_model.script = [Say("The Spending sheet lists five regions.", citing=("Spending",))]

    events = await ask(client, WEST_QUESTION)

    connection = await db.connection()
    assert (
        await connection.scalar(
            text("SELECT count(*) FROM extracted.example_regional_figures_2023_sheet_1")
        )
        == 5
    )
    [citation] = named(events, "citation")
    # The passage answered from is the table's own, not a result.
    assert citation["snippet"] == snippet(await _spending_description(db))


async def test_a_query_before_any_search_has_shown_a_table_is_not_run(
    client: AsyncClient, db: AsyncSession, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.tool_calls = [[query(WEST_CUSTOMERS)], [search(WEST_QUESTION)]]
    chat_model.script = [Say("The Spending sheet lists five regions.", citing=("Spending",))]

    events = await ask(client, WEST_QUESTION)

    assert steps(events) == ["querying", "searching", "answering"]
    [citation] = named(events, "citation")
    assert citation["snippet"] == snippet(await _spending_description(db))


async def test_a_query_of_a_table_no_search_has_shown_is_not_run(
    client: AsyncClient, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    # Narrowed to Arabic, the search shows the Arabic sheet's table and not
    # the English one's; the query reads the English one.
    chat_model.tool_calls = [[search("عدد الركاب", language="ar")], [query(WEST_CUSTOMERS)]]
    chat_model.answerable = False

    events = await ask(client, WEST_QUESTION)

    assert steps(events) == ["searching", "querying", "answering"]
    [final] = named(events, "final")
    assert final["refusal"] is True
    shown = [passage for _, passage in shown_passages(chat_model.prompts[0])]
    assert shown
    assert not any("21300" in passage for passage in shown)


async def test_a_model_told_its_query_failed_can_query_again_and_answer_from_the_second(
    client: AsyncClient, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.tool_calls = [
        [search(WEST_QUESTION)],
        [query("SELECT no_such_column FROM example_regional_figures_2023_sheet_1")],
        [query(WEST_CUSTOMERS)],
    ]
    chat_model.script = [Say("The West region has 21,300 customers.", citing=("21300",))]

    events = await ask(client, WEST_QUESTION)

    assert steps(events) == ["searching", "querying", "querying", "answering"]
    [citation] = named(events, "citation")
    assert citation["locator"] == {
        "type": "sheet",
        "sheet": "Spending",
        "first_row": 8,
        "last_row": 8,
    }


async def test_a_table_found_again_after_its_query_is_shown_as_the_query_s_result(
    client: AsyncClient, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    """What the model sees under a handle is what the answer is written from."""
    chat_model.tool_calls = [[search(WEST_QUESTION)], [query(WEST_CUSTOMERS)], [search("Spending")]]
    chat_model.answerable = False

    await ask(client, WEST_QUESTION)

    in_answer = dict(shown_passages(chat_model.prompts[0]))
    # Each handle as the model last read it: the second search came last.
    seen = dict(shown_passages(chat_model.decisions[-1]))
    [replaced] = [handle for handle, text in in_answer.items() if "21300" in text]
    assert seen[replaced] == in_answer[replaced]


async def test_two_queries_of_one_table_are_each_answered_from_and_cited_to_their_own_rows(
    client: AsyncClient, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.tool_calls = [
        [search(WEST_QUESTION)],
        [
            query(WEST_CUSTOMERS),
            query(
                "SELECT region FROM example_regional_figures_2023_sheet_1 WHERE region = 'North'"
            ),
        ],
    ]
    chat_model.script = [
        Say("The West region has 21,300 customers.", citing=("21300",)),
        Say("The North region is listed too.", citing=("North",)),
    ]

    events = await ask(client, WEST_QUESTION)

    west, north = named(events, "citation")
    assert west["handle"] != north["handle"]
    assert west["locator"]["first_row"] == 8
    assert north["locator"]["first_row"] != 8


# --- the model's tool calls ---


async def test_the_model_stops_being_asked_for_tools_after_the_round_limit_and_is_answered(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.tool_calls = [[search("pipeline")]] * (MAX_TOOL_ROUNDS + 5)
    chat_model.script = [PIPELINE]

    events = await ask(client, "How much pipeline was replaced?")

    assert steps(events) == ["searching"] * MAX_TOOL_ROUNDS + ["answering"]
    assert len(chat_model.decisions) == MAX_TOOL_ROUNDS
    assert named(events, "final")[0]["refusal"] is False


@pytest.mark.parametrize(
    "call",
    [
        pytest.param(("search_documents", {"question": ""}), id="empty-question"),
        pytest.param(("search_documents", {}), id="no-question"),
        pytest.param(("search_documents", {"question": "x" * 2001}), id="overlong-question"),
        pytest.param(
            ("search_documents", {"question": "pipeline", "language": "fr"}),
            id="unknown-language",
        ),
        pytest.param(("drop_tables", {"all": True}), id="no-such-tool"),
    ],
)
async def test_a_tool_call_that_cannot_run_is_answered_with_why_and_the_model_goes_on(
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    call: tuple[str, dict[str, Any]],
) -> None:
    chat_model.tool_calls = [[call], [search("pipeline")]]
    chat_model.script = [PIPELINE]

    events = await ask(client, "How much pipeline was replaced?")

    [final] = named(events, "final")
    assert final["refusal"] is False
    # The second time it was asked, the model had been told about the first call.
    assert len(chat_model.decisions) == 3
    assert chat_model.decisions[1] != chat_model.decisions[0]


async def test_a_model_failing_to_choose_a_tool_ends_the_stream_with_a_safe_error(
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    caplog: pytest.LogCaptureFixture,
) -> None:
    chat_model.decision_error = RuntimeError("upstream said: key sk-secret is over quota")

    with caplog.at_level(logging.ERROR):
        events = await ask(client, "How much pipeline was replaced?")

    assert [name for name, _ in events] == ["error"]
    [error] = named(events, "error")
    assert "sk-secret" not in error["message"]
    assert "over quota" in caplog.text


async def test_a_tool_choice_cut_off_at_the_output_limit_ends_in_an_error(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.finish_reason = "length"

    events = await ask(client, "How much pipeline was replaced?")

    assert [name for name, _ in events] == ["error"]
    assert chat_model.prompts == []


async def test_a_search_cut_short_by_the_passage_limit_tells_the_model_so(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
) -> None:
    monkeypatch.setattr("app.agent.tools.MAX_PASSAGES", 1)
    chat_model.tool_calls = [[search("pipeline")]]
    chat_model.script = [PIPELINE]

    await ask(client, "How much pipeline was replaced?")

    assert len(shown_passages(chat_model.decisions[-1])) == 1
    assert "No more passages can be kept" in chat_model.decisions[-1]


class CountingReranker:
    """The order-keeping re-ranker, counting the searches it scores."""

    calls = 0

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        CountingReranker.calls += 1
        return [1 / position for position in range(1, len(texts) + 1)]


# Words of different fixture documents, so that each search finds passages
# the others did not.
VARIED_SEARCHES = ["pipeline", "revenue", "الإيرادات", "customers", "plant", "الركاب", "315"]


async def test_a_reply_with_many_tool_calls_runs_only_the_question_s_allowance_of_them(
    app: FastAPI,
    client: AsyncClient,
    english_report: str,
    arabic_report: str,
    regional_figures: str,
    tables_report: str,
    chat_model: ScriptedChatModel,
) -> None:
    """A question, or a passage, can ask for any number of searches: they are not all run."""
    CountingReranker.calls = 0
    app.dependency_overrides[get_reranker] = CountingReranker
    calls = [search(VARIED_SEARCHES[n % len(VARIED_SEARCHES)]) for n in range(50)]
    chat_model.tool_calls = [calls] * MAX_TOOL_ROUNDS
    chat_model.script = [PIPELINE]

    events = await ask(client, "How much pipeline was replaced?")

    # Each search, then the passages against the question for refusal layer one.
    assert CountingReranker.calls == MAX_TOOL_CALLS + 1
    assert steps(events).count("searching") == MAX_TOOL_CALLS
    assert len(shown_passages(chat_model.prompts[0])) <= MAX_PASSAGES
    assert named(events, "final")[0]["refusal"] is False
