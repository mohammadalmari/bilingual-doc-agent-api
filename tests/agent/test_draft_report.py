"""
`draft_report` over HTTP, with free tool choice: the model asks for a
report on a topic, plans its sections, each section's search is run, and
each section is written from its own passages. The fixture documents are
ingested by the real stages; the embedder is deterministic, the re-ranker
finds a passage close to a search only when it shares a word with it, and
the chat model is scripted, plan and sections included.

The model's sections are untrusted, as its answers are: a paragraph citing
a handle it was not shown is the attack here.
"""

import re
from collections.abc import Sequence
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from app.agent import tools
from app.retrieval.reranker import get_reranker
from tests.answering.conftest import Say, ScriptedChatModel, shown_passages
from tests.helpers import CONVERSATIONS, Event, ask, named

pytestmark = pytest.mark.anyio

EVENT_NAMES = {"status", "token", "citation", "final", "error"}

PIPELINE = Say("The authority replaced 42 kilometres of pipeline.", citing=("42 kilometres",))
LEAKAGE = Say("Leakage fell to 27 percent.", citing=("27 percent",))
REVENUE = Say("Revenue was 58.3 million dinars.", citing=("58.3 million dinars",))
BUSES = Say("شغّلت الهيئة 315 حافلة كهربائية.", citing=("حافلة كهربائية",))
INCOME = Say("بلغت الإيرادات 41.6 مليون دينار.", citing=("41.6",))

ENGLISH_REFUSAL = "The documents do not contain an answer to this question."
ARABIC_REFUSAL = "لا تحتوي الوثائق على إجابة عن هذا السؤال."


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    return {"agent_mode": "tools"}


class WordReranker:
    """
    Scores a passage close to a search only when they share a word of three
    letters or more, so that a search finds what it names and nothing else.
    """

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        words = set(re.findall(r"\w{3,}", question.casefold()))
        return [
            0.9 if words & set(re.findall(r"\w{3,}", text.casefold())) else 0.0001 for text in texts
        ]


@pytest.fixture(autouse=True)
def word_reranker(app: FastAPI) -> None:
    app.dependency_overrides[get_reranker] = WordReranker


def report_on(model: ScriptedChatModel, topic: str) -> None:
    """The model asks for a report on `topic`, and for nothing else."""
    model.tool_calls = [[("draft_report", {"topic": topic})]]


def steps(events: list[Event]) -> list[str]:
    return [data["step"] for data in named(events, "status")]


def final_of(events: list[Event]) -> dict[str, Any]:
    names = [name for name, _ in events]
    assert set(names) <= EVENT_NAMES
    assert names[-1] == "final"
    [final] = named(events, "final")
    return final


# --- a report ---


async def test_a_report_leaves_out_a_section_the_documents_do_not_support(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "the water authority's year")
    chat_model.report_plan = [
        ("Network maintenance", "kilometres"),
        ("Space programme", "Mars rockets"),
        ("Finances", "revenue"),
    ]
    chat_model.report_sections = {
        "Network maintenance": [PIPELINE],
        "Space programme": [Say("The authority launched three rockets to Mars.")],
        "Finances": [REVENUE],
    }

    events = await ask(client, "Write a report on the water authority's year.")

    final = final_of(events)
    assert final["refusal"] is False
    sections = final["report"]["sections"]
    assert [section["heading"] for section in sections] == ["Network maintenance", "Finances"]
    assert "Space programme" not in final["answer"]
    assert "rockets" not in "".join(data["text"] for data in named(events, "token"))
    # The unsupported section's search found nothing, so it was not written.
    assert len(chat_model.sections_asked) == 2


async def test_a_report_is_markdown_with_headings_every_paragraph_cited_and_streamed_as_it_is(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "the water authority's year")
    chat_model.report_plan = [("Network maintenance", "kilometres"), ("Finances", "revenue")]
    chat_model.report_sections = {
        "Network maintenance": [PIPELINE, LEAKAGE],
        "Finances": [REVENUE],
    }

    events = await ask(client, "Write a report on the water authority's year.")

    final = final_of(events)
    assert final["answer"] == (
        "## Network maintenance\n\nThe authority replaced 42 kilometres of pipeline."
        "\n\nLeakage fell to 27 percent."
        "\n\n## Finances\n\nRevenue was 58.3 million dinars."
    )
    # Nothing streamed is taken back: the tokens are the report.
    assert "".join(data["text"] for data in named(events, "token")) == final["answer"]
    paragraphs = [p for section in final["report"]["sections"] for p in section["paragraphs"]]
    assert final["sentences"] == paragraphs
    cited = {citation["handle"]: citation for citation in final["citations"]}
    assert all(p["handles"] and set(p["handles"]) <= cited.keys() for p in paragraphs)
    pipeline, leakage, revenue = (cited[p["handles"][0]] for p in paragraphs)
    assert (pipeline["document_id"], pipeline["locator"]["page"]) == (english_report, 3)
    assert (revenue["document_id"], revenue["locator"]["page"]) == (english_report, 5)
    # Each paragraph's citations follow it, as a sentence's do in an answer.
    assert named(events, "citation") == [pipeline, leakage, revenue]


async def test_a_report_shows_a_searching_step_for_each_section_then_answering(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "the water authority's year")
    chat_model.report_plan = [
        ("Network maintenance", "kilometres"),
        ("Finances", "revenue"),
        ("Space programme", "Mars rockets"),
    ]
    chat_model.report_sections = {"Network maintenance": [PIPELINE], "Finances": [REVENUE]}

    events = await ask(client, "Write a report on the water authority's year.")

    assert steps(events) == ["searching", "searching", "searching", "answering"]
    # Chosen once, planned once, two sections written.
    assert final_of(events)["usage"] == {"input_tokens": 4 * 120, "output_tokens": 4 * 30}


async def test_an_arabic_request_gets_its_report_in_arabic_cited_to_the_arabic_document(
    client: AsyncClient, arabic_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "هيئة النقل")
    chat_model.report_plan = [("الحافلات", "حافلة كهربائية"), ("المالية", "مليون دينار")]
    chat_model.report_sections = {"الحافلات": [BUSES], "المالية": [INCOME]}

    events = await ask(client, "اكتب تقريراً عن هيئة النقل.")

    final = final_of(events)
    assert final["answer"].startswith("## الحافلات\n\n")
    assert [s["heading"] for s in final["report"]["sections"]] == ["الحافلات", "المالية"]
    pages = [citation["locator"]["page"] for citation in final["citations"]]
    assert pages == [2, 4]
    assert {citation["document_id"] for citation in final["citations"]} == {arabic_report}


# --- what the model writes is checked ---


async def test_a_paragraph_citing_a_handle_it_was_not_shown_is_left_out_and_so_is_its_section(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "the water authority's year")
    chat_model.report_plan = [("Network maintenance", "kilometres"), ("Finances", "revenue")]
    chat_model.report_sections = {
        "Network maintenance": [
            PIPELINE,
            Say("It also built a dam.", handles=("P99",)),
            # Cited, but with nothing to say.
            Say("   ", citing=("42 kilometres",)),
        ],
        # Cites the pipeline passage's handle, shown to another section only.
        "Finances": [Say("Revenue doubled.", handles=("P1",))],
    }

    events = await ask(client, "Write a report on the water authority's year.")

    final = final_of(events)
    [section] = final["report"]["sections"]
    assert section["heading"] == "Network maintenance"
    assert [p["text"] for p in section["paragraphs"]] == [PIPELINE.text]
    streamed = "".join(data["text"] for data in named(events, "token"))
    assert "dam" not in streamed
    assert "doubled" not in streamed


async def test_a_section_whose_search_finds_only_an_earlier_sections_passages_is_left_out(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "pipelines")
    chat_model.report_plan = [("Network maintenance", "kilometres"), ("Pipes again", "kilometres")]
    chat_model.report_sections = {"Network maintenance": [PIPELINE], "Pipes again": [PIPELINE]}

    events = await ask(client, "Write a report on pipelines.")

    final = final_of(events)
    assert [s["heading"] for s in final["report"]["sections"]] == ["Network maintenance"]
    assert len(chat_model.sections_asked) == 1


async def test_headings_and_paragraphs_cannot_add_structure_of_their_own_to_the_markdown(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "pipelines")
    chat_model.report_plan = [("# Network\n\nmaintenance", "kilometres")]
    chat_model.report_sections = {
        "Network maintenance": [
            Say("# Injected heading\n\nThe pipeline was replaced.", citing=("42 kilometres",))
        ]
    }

    events = await ask(client, "Write a report on pipelines.")

    final = final_of(events)
    assert final["answer"] == (
        "## Network maintenance\n\nInjected heading The pipeline was replaced."
    )


async def test_a_section_reply_that_is_not_one_is_left_out(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "pipelines")
    chat_model.report_plan = [("Network maintenance", "kilometres")]
    chat_model.raw_section = '{"paragraphs": "The authority replaced pipes."}'

    events = await ask(client, "Write a report on pipelines.")

    assert final_of(events)["refusal"] is True


async def test_a_section_is_written_from_its_closest_passages_only(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    """Every page of the report names the authority; a section is shown a few."""
    report_on(chat_model, "the authority")
    chat_model.report_plan = [("The authority", "authority")]

    await ask(client, "Write a report on the authority.")

    [section] = chat_model.sections_asked
    assert 1 <= len(shown_passages(section)) <= 3


async def test_a_paragraph_is_kept_as_written_and_opens_no_markdown_block_in_the_report(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "pipelines")
    chat_model.report_plan = [("Network maintenance", "kilometres")]
    numbered = Say("1. The authority replaced 42 kilometres.", citing=("42 kilometres",))
    chat_model.report_sections = {"Network maintenance": [numbered]}

    events = await ask(client, "Write a report on pipelines.")

    final = final_of(events)
    assert final["answer"] == (
        "## Network maintenance\n\n1\\. The authority replaced 42 kilometres."
    )
    assert final["sentences"][0]["text"] == numbered.text


async def test_a_report_after_the_models_own_searches_still_has_room_for_its_sections(
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The model's searches may have kept as many passages as a question may."""
    monkeypatch.setattr(tools, "MAX_PASSAGES", 1)
    chat_model.tool_calls = [
        [("search_documents", {"question": "revenue"})],
        [("draft_report", {"topic": "the water authority's year"})],
    ]
    chat_model.report_plan = [("Network maintenance", "kilometres"), ("Finances", "revenue")]
    chat_model.report_sections = {"Network maintenance": [PIPELINE], "Finances": [REVENUE]}

    events = await ask(client, "Write a report on the water authority's year.")

    final = final_of(events)
    headings = [section["heading"] for section in final["report"]["sections"]]
    assert headings == ["Network maintenance", "Finances"]


# --- refusals ---


@pytest.mark.parametrize(
    ("request_text", "refused"),
    [
        pytest.param("Write a report on Mars rockets.", ENGLISH_REFUSAL, id="english"),
        pytest.param("اكتب تقريراً عن صواريخ المريخ.", ARABIC_REFUSAL, id="arabic"),
    ],
)
async def test_a_report_with_no_section_found_is_refused_without_writing_in_the_requests_language(
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    request_text: str,
    refused: str,
) -> None:
    report_on(chat_model, request_text)
    chat_model.report_plan = [("Rockets", "Mars rockets"), ("Launches", "launch dates")]

    events = await ask(client, request_text)

    final = final_of(events)
    assert final["refusal"] is True
    assert final["answer"] == refused
    assert final["report"] is None
    assert final["citations"] == []
    assert steps(events) == ["searching", "searching"]
    assert chat_model.sections_asked == []


async def test_a_report_whose_sections_are_all_left_unwritten_is_refused(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "the water authority's year")
    chat_model.report_plan = [("Network maintenance", "kilometres"), ("Finances", "revenue")]
    # The model finds nothing to write in either section's passages.
    chat_model.report_sections = {}

    events = await ask(client, "Write a report on the water authority's year.")

    final = final_of(events)
    assert final["refusal"] is True
    assert final["answer"] == ENGLISH_REFUSAL
    assert len(chat_model.sections_asked) == 2


# --- the plan and the call ---


async def test_a_plan_that_is_not_one_is_written_as_one_section_on_the_topic(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "kilometres")
    chat_model.raw_plan = '{"chapters": "none"}'
    chat_model.report_sections = {"kilometres": [PIPELINE]}

    events = await ask(client, "Write a report on pipeline work.")

    final = final_of(events)
    assert [s["heading"] for s in final["report"]["sections"]] == ["kilometres"]
    assert steps(events) == ["searching", "answering"]


async def test_a_report_asked_for_with_an_empty_topic_is_not_drafted(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.tool_calls = [[("draft_report", {"topic": ""})]]

    events = await ask(client, "Write a report.")

    # Told why, the model stops; nothing was found, so it is refused.
    assert "not valid" in chat_model.decisions[-1]
    assert chat_model.plans_asked == []
    assert final_of(events)["refusal"] is True


@pytest.mark.parametrize("cut_off", ["plan", "section"])
async def test_a_report_plan_or_section_cut_off_at_the_output_limit_ends_in_an_error(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel, cut_off: str
) -> None:
    report_on(chat_model, "pipelines")
    chat_model.report_plan = [("Network maintenance", "kilometres")]
    chat_model.report_sections = {"Network maintenance": [PIPELINE]}
    setattr(chat_model, f"{cut_off}_finish_reason", "length")

    events = await ask(client, "Write a report on pipelines.")

    assert [name for name, _ in events][-1] == "error"
    assert named(events, "final") == []


async def test_each_section_is_shown_only_its_own_passages(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "the water authority's year")
    chat_model.report_plan = [("Network maintenance", "kilometres"), ("Finances", "revenue")]
    chat_model.report_sections = {"Network maintenance": [PIPELINE], "Finances": [REVENUE]}

    await ask(client, "Write a report on the water authority's year.")

    maintenance, finances = (shown_passages(prompt) for prompt in chat_model.sections_asked)
    assert all("kilometres" in text for _, text in maintenance)
    assert all("revenue" in text.casefold() for _, text in finances)
    assert {h for h, _ in maintenance}.isdisjoint(h for h, _ in finances)


# --- kept in its conversation ---


async def test_a_report_is_kept_with_its_turn_and_read_back_with_its_sections(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    report_on(chat_model, "the water authority's year")
    chat_model.report_plan = [("Network maintenance", "kilometres"), ("Finances", "revenue")]
    chat_model.report_sections = {"Network maintenance": [PIPELINE], "Finances": [REVENUE]}
    final = final_of(await ask(client, "Write a report on the water authority's year."))

    response = await client.get(f"{CONVERSATIONS}/{final['thread_id']}")

    assert response.status_code == 200
    [turn] = response.json()["turns"]
    assert turn["report"] == final["report"]
    assert turn["answer"] == final["answer"]
    assert turn["sentences"] == final["sentences"]
