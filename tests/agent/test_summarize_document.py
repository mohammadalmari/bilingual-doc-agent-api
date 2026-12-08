"""
`summarize_document` over HTTP, with free tool choice: the model asks for
a summary of a document it names, the document is found by a search, its
pages are read in runs for notes, and the summary is written from the
notes, every sentence cited to a page. The fixture documents are ingested
by the real stages; the embedder is deterministic, the re-ranker finds a
passage close to a search only when it shares a word with it, and the
chat model is scripted, notes and summary included.

The model's notes and summary are untrusted, as its answers are: a handle
it was not shown is the attack here. The cache is checked from the
outside: whether the model is asked again, and what is in the database.
"""

from collections.abc import Sequence
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from sqlmodel import col, func, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.agent import summary
from app.agent.models import Summary
from app.core.settings import Settings, get_settings
from app.ingestion.chunk import chunk
from app.ingestion.embed import embed
from app.ingestion.extract import extract
from app.retrieval.reranker import get_reranker
from app.tables.extract import extract_spreadsheet
from tests.agent.conftest import WordReranker
from tests.answering.conftest import Say, ScriptedChatModel, shown_passages
from tests.helpers import (
    ENGLISH_REPORT,
    ENGLISH_REPORT_PDF,
    FULL_TEXT,
    REGIONAL_FIGURES,
    SPREADSHEET,
    Event,
    HashingEmbedder,
    ask,
    named,
)

pytestmark = pytest.mark.anyio

EVENT_NAMES = {"status", "token", "citation", "final", "error"}

# Notes on the English report's pages, each citing the passage holding its phrase.
PIPELINE_NOTE = Say("The authority replaced 42 kilometres of pipeline.", citing=("42 kilometres",))
REVENUE_NOTE = Say("Revenue was 58.3 million dinars.", citing=("58.3 million dinars",))
# The summary, citing the notes that hold each phrase.
SUMMARY = [
    Say("The authority renewed 42 kilometres of pipe.", citing=("42 kilometres",)),
    Say("Its revenue reached 58.3 million dinars.", citing=("58.3 million dinars",)),
]
SUMMARISE_ENGLISH = "Summarise the water authority's annual report."

ENGLISH_REFUSAL = "The documents do not contain an answer to this question."


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    return {"agent_mode": "tools"}


@pytest.fixture(autouse=True)
def word_reranker(app: FastAPI) -> None:
    app.dependency_overrides[get_reranker] = WordReranker


def summarise(model: ScriptedChatModel, document: str) -> None:
    """The model asks for a summary of `document`, and for nothing else."""
    model.tool_calls = [[("summarize_document", {"document": document})]]


@pytest.fixture
def english_summary(chat_model: ScriptedChatModel) -> ScriptedChatModel:
    """The model scripted to summarise the English report."""
    summarise(chat_model, "water authority annual report")
    chat_model.summary_notes = [PIPELINE_NOTE, REVENUE_NOTE]
    chat_model.script = SUMMARY
    return chat_model


def final_of(events: list[Event]) -> dict[str, Any]:
    names = [name for name, _ in events]
    assert set(names) <= EVENT_NAMES
    assert names[-1] == "final"
    [final] = named(events, "final")
    return final


def steps(events: list[Event]) -> list[str]:
    return [data["step"] for data in named(events, "status")]


async def summaries(db: AsyncSession) -> int:
    return (await db.exec(select(func.count()).select_from(Summary))).one()


# --- a summary ---


async def test_a_summary_cites_every_sentence_to_the_page_it_rests_on(
    client: AsyncClient, english_report: str, english_summary: ScriptedChatModel
) -> None:
    events = await ask(client, SUMMARISE_ENGLISH)

    final = final_of(events)
    assert final["refusal"] is False
    assert [sentence["text"] for sentence in final["sentences"]] == [s.text for s in SUMMARY]
    cited = {citation["handle"]: citation for citation in final["citations"]}
    places = [
        (cited[handle]["document_id"], cited[handle]["locator"]["page"])
        for sentence in final["sentences"]
        for handle in sentence["handles"]
    ]
    assert places == [(english_report, 3), (english_report, 5)]
    # The citation is of the document's own passage, not of the notes.
    assert "cast iron" in cited[final["sentences"][0]["handles"][0]]["snippet"]


async def test_a_second_request_for_a_summary_is_served_from_the_cache_without_the_model(
    client: AsyncClient, english_report: str, english_summary: ScriptedChatModel
) -> None:
    first = final_of(await ask(client, SUMMARISE_ENGLISH))
    notes_asked, summaries_asked = len(english_summary.notes_asked), len(english_summary.prompts)

    events = await ask(client, SUMMARISE_ENGLISH)

    final = final_of(events)
    assert (len(english_summary.notes_asked), len(english_summary.prompts)) == (
        notes_asked,
        summaries_asked,
    )
    assert final["answer"] == first["answer"]
    assert final["sentences"] == first["sentences"]
    assert final["citations"] == first["citations"]
    # Sent as a summary is: its text in tokens, each sentence's citations.
    assert "".join(data["text"] for data in named(events, "token")) == final["answer"]
    assert named(events, "citation") == final["citations"]


async def test_an_arabic_request_gets_its_own_summary_in_arabic_cited_to_the_arabic_document(
    client: AsyncClient, arabic_report: str, chat_model: ScriptedChatModel, db: AsyncSession
) -> None:
    summarise(chat_model, "هيئة النقل")
    chat_model.summary_notes = [
        Say("شغّلت الهيئة 315 حافلة كهربائية.", citing=("حافلة كهربائية",)),
        Say("بلغت الإيرادات 41.6 مليون دينار.", citing=("41.6",)),
    ]
    chat_model.script = [
        Say("شغّلت الهيئة حافلات كهربائية.", citing=("حافلة كهربائية",)),
        Say("وبلغت إيراداتها 41.6 مليون دينار.", citing=("41.6",)),
    ]
    await ask(client, "Summarise the transport authority report, هيئة النقل.")
    asked = len(chat_model.prompts)

    final = final_of(await ask(client, "لخّص تقرير هيئة النقل."))

    # The English summary in the cache is not served for an Arabic request.
    assert len(chat_model.prompts) == asked + 1
    assert final["answer"] == "شغّلت الهيئة حافلات كهربائية. وبلغت إيراداتها 41.6 مليون دينار."
    assert [citation["locator"]["page"] for citation in final["citations"]] == [2, 4]
    assert {citation["document_id"] for citation in final["citations"]} == {arabic_report}
    assert await summaries(db) == 2


async def test_a_spreadsheet_is_summarised_sheet_by_sheet_and_cited_to_its_sheet(
    client: AsyncClient, regional_figures: str, chat_model: ScriptedChatModel
) -> None:
    summarise(chat_model, "regional spending figures")
    chat_model.summary_notes = [Say("Spending is given by region.", citing=("Spending",))]
    chat_model.script = [Say("It sets out spending by region.", citing=("Spending",))]

    events = await ask(client, "Summarise the regional figures spreadsheet.")

    # Its two sheets with a table are its pages; the third has no text.
    assert {data["total"] for data in named(events, "status") if data["done"] is not None} == {2}
    [citation] = final_of(events)["citations"]
    assert citation["document_id"] == regional_figures
    assert (citation["locator"]["type"], citation["locator"]["sheet"]) == ("sheet", "Spending")


# --- progress ---


async def test_a_long_document_shows_a_summarizing_step_for_each_run_of_pages(
    client: AsyncClient,
    english_report: str,
    english_summary: ScriptedChatModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One page to a run: the report's five pages are five runs.
    monkeypatch.setattr(summary, "RUN_CHARACTERS", 1)

    events = await ask(client, SUMMARISE_ENGLISH)

    assert steps(events) == ["searching", *["summarizing"] * 6, "answering"]
    progress = [(data["done"], data["total"]) for data in named(events, "status")[1:-1]]
    # The last once every page is read, while long notes are condensed.
    assert progress == [(0, 5), (1, 5), (2, 5), (3, 5), (4, 5), (5, 5)]
    assert final_of(events)["refusal"] is False


async def test_notes_too_long_for_one_call_are_condensed_before_the_summary_is_written(
    client: AsyncClient,
    english_report: str,
    english_summary: ScriptedChatModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every page is longer than a run, and so is the pipeline note.
    monkeypatch.setattr(summary, "RUN_CHARACTERS", 120)
    english_summary.summary_notes = [
        Say(
            "Pipeline: 42 kilometres replaced. " + "It was cast iron. " * 6,
            citing=("42 kilometres",),
        ),
        REVENUE_NOTE,
        # Written only over notes: "Pipeline:" is in a note, on no page.
        Say("Condensed: the pipeline work.", citing=("Pipeline:",)),
    ]

    final = final_of(await ask(client, SUMMARISE_ENGLISH))

    # Five runs of pages, then notes over notes.
    assert len(english_summary.notes_asked) > 5
    assert final["refusal"] is False
    [summary_prompt] = english_summary.prompts
    assert "Condensed: the pipeline work." in summary_prompt


async def test_notes_that_never_get_shorter_are_condensed_a_bounded_number_of_times(
    client: AsyncClient,
    english_report: str,
    english_summary: ScriptedChatModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Every run, page or notes, is one passage, and every note is over budget.
    monkeypatch.setattr(summary, "RUN_CHARACTERS", 1)

    final = final_of(await ask(client, SUMMARISE_ENGLISH))

    assert final["refusal"] is False
    # Five pages, then two notes condensed one at a time per round.
    assert len(english_summary.notes_asked) == 5 + 2 * summary.MAX_CONDENSE_ROUNDS


async def test_a_summary_that_cannot_be_kept_is_still_sent(
    client: AsyncClient,
    english_report: str,
    english_summary: ScriptedChatModel,
    monkeypatch: pytest.MonkeyPatch,
    db: AsyncSession,
) -> None:
    async def failing(*_: object) -> None:
        raise ConnectionError("the database went away")

    monkeypatch.setattr(summary, "_keep", failing)

    final = final_of(await ask(client, SUMMARISE_ENGLISH))

    assert final["refusal"] is False
    assert [s["text"] for s in final["sentences"]] == [s.text for s in SUMMARY]
    assert await summaries(db) == 0


# --- refused ---


async def test_a_document_longer_than_a_summary_may_read_is_refused_unread(
    client: AsyncClient,
    english_report: str,
    english_summary: ScriptedChatModel,
    monkeypatch: pytest.MonkeyPatch,
    db: AsyncSession,
) -> None:
    # One page to a run: the report's five pages are more than four runs.
    monkeypatch.setattr(summary, "RUN_CHARACTERS", 1)
    monkeypatch.setattr(summary, "MAX_SUMMARY_RUNS", 4)

    events = await ask(client, SUMMARISE_ENGLISH)

    final = final_of(events)
    assert final["refusal"] is True
    assert "summarizing" not in steps(events)
    assert (english_summary.notes_asked, english_summary.prompts) == ([], [])
    assert await summaries(db) == 0


async def test_a_document_nothing_matches_is_refused_without_reading_or_writing(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel, db: AsyncSession
) -> None:
    summarise(chat_model, "Mars rockets")

    final = final_of(await ask(client, "Summarise the report on Mars rockets."))

    assert final["refusal"] is True
    assert final["answer"] == ENGLISH_REFUSAL
    assert (chat_model.notes_asked, chat_model.prompts) == ([], [])
    assert await summaries(db) == 0


class FaintReranker:
    """
    Scores every passage 0.01: above the question threshold (0.005), as
    "the annual report of the Lunar Mining Corporation" scored against an
    unrelated report, but far under what a document's own name scores.
    """

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        return [0.01] * len(texts)


@pytest.mark.parametrize(
    ("question", "name", "refused"),
    [
        (
            "Summarise the annual report of the Lunar Mining Corporation.",
            "the annual report of the Lunar Mining Corporation",
            ENGLISH_REFUSAL,
        ),
        (
            "لخّص التقرير السنوي لشركة التعدين القمرية.",
            "التقرير السنوي لشركة التعدين القمرية",
            "لا تحتوي الوثائق على إجابة عن هذا السؤال.",
        ),
    ],
)
async def test_a_name_that_matches_no_document_is_refused_though_it_passes_the_question_threshold(
    app: FastAPI,
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    db: AsyncSession,
    question: str,
    name: str,
    refused: str,
) -> None:
    app.dependency_overrides[get_reranker] = FaintReranker
    summarise(chat_model, name)
    chat_model.summary_notes = [PIPELINE_NOTE]
    chat_model.script = [SUMMARY[0]]

    final = final_of(await ask(client, question))

    assert final["refusal"] is True
    assert final["answer"] == refused
    assert (chat_model.notes_asked, chat_model.prompts) == ([], [])
    assert await summaries(db) == 0


async def test_a_summary_citing_only_a_handle_it_was_not_shown_is_retried_then_refused(
    client: AsyncClient, english_report: str, english_summary: ScriptedChatModel, db: AsyncSession
) -> None:
    english_summary.script = [Say("The authority built a dam.", handles=("P99",))]

    final = final_of(await ask(client, SUMMARISE_ENGLISH))

    assert final["refusal"] is True
    assert final["citations"] == []
    # The first reply and its one retry.
    assert len(english_summary.prompts) == 2
    # A refusal is not kept: the next request asks the model again.
    assert await summaries(db) == 0


async def test_a_note_citing_a_handle_not_shown_for_its_run_is_not_given_to_the_summary_under_it(
    client: AsyncClient,
    english_report: str,
    english_summary: ScriptedChatModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # One page to a run: the note on the last page cannot cite the first.
    monkeypatch.setattr(summary, "RUN_CHARACTERS", 1)
    english_summary.summary_notes = [
        PIPELINE_NOTE,
        Say(
            "Revenue was 58.3 million dinars, spent on a secret dam.",
            citing=("58.3 million dinars",),
            # The first page's passage, shown for another run, and one never shown.
            handles=("P1", "P99"),
        ),
    ]

    final = final_of(await ask(client, SUMMARISE_ENGLISH))

    assert final["refusal"] is False
    [summary_prompt] = english_summary.prompts
    holding = [text for _, text in shown_passages(summary_prompt) if "secret dam" in text]
    assert len(holding) == 1


async def test_notes_cut_off_by_the_output_limit_end_in_an_error_and_nothing_is_kept(
    client: AsyncClient, english_report: str, english_summary: ScriptedChatModel, db: AsyncSession
) -> None:
    english_summary.notes_finish_reason = "length"

    events = await ask(client, SUMMARISE_ENGLISH)

    names = [name for name, _ in events]
    assert names[-1] == "error"
    assert "final" not in names
    assert english_summary.prompts == []
    assert await summaries(db) == 0


# --- the cache's key and its clearing ---


async def test_a_summary_cached_for_one_chat_model_is_not_served_for_another(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
    english_report: str,
    english_summary: ScriptedChatModel,
) -> None:
    await ask(client, SUMMARISE_ENGLISH)
    other = settings.model_copy(update={"chat_model": "another-model"})
    app.dependency_overrides[get_settings] = lambda: other

    await ask(client, SUMMARISE_ENGLISH)

    assert len(english_summary.prompts) == 2


async def test_re_ingesting_a_document_clears_its_cached_summaries(
    client: AsyncClient,
    db: AsyncSession,
    embedder: HashingEmbedder,
    english_report: str,
    english_summary: ScriptedChatModel,
) -> None:
    await ask(client, SUMMARISE_ENGLISH)
    assert await summaries(db) == 1

    await extract(db, ENGLISH_REPORT_PDF, ENGLISH_REPORT)
    cleared = await summaries(db)
    await chunk(db, ENGLISH_REPORT.id, configurations=FULL_TEXT)
    await embed(db, embedder, ENGLISH_REPORT.id)
    final = final_of(await ask(client, SUMMARISE_ENGLISH))

    assert cleared == 0
    assert len(english_summary.prompts) == 2
    assert final["refusal"] is False


async def test_re_ingesting_a_spreadsheet_clears_its_cached_summaries(
    db: AsyncSession, regional_figures: str
) -> None:
    db.add(
        Summary(
            document_id=regional_figures,
            chat_model="anthropic:a-model",
            language="en",
            answer="It sets out spending by region.",
            sentences=[],
            citations=[],
            chunk_ids=[],
        )
    )
    await db.commit()

    await extract_spreadsheet(db, SPREADSHEET, REGIONAL_FIGURES)

    assert await summaries(db) == 0


async def test_a_cached_summary_whose_chunks_are_gone_is_not_served(
    client: AsyncClient, db: AsyncSession, english_report: str, english_summary: ScriptedChatModel
) -> None:
    await ask(client, SUMMARISE_ENGLISH)
    # As a re-ingestion that left the cache in place would: new chunk ids.
    cached = (await db.exec(select(Summary))).one()
    cached.chunk_ids = [chunk_id + 10_000 for chunk_id in cached.chunk_ids]
    await db.commit()

    final = final_of(await ask(client, SUMMARISE_ENGLISH))

    assert len(english_summary.prompts) == 2
    assert final["refusal"] is False
    rows = await db.exec(select(Summary).where(col(Summary.document_id) == english_report))
    assert len(rows.all()) == 1
