"""
Follow-up questions, over HTTP: a question kept as a turn of its
conversation, a follow-up sent with the conversation's thread id rewritten
into a standalone question before retrieval, and answered in its own
language. The fixture PDFs are ingested by the real stages; the embedder is
deterministic and the chat model scripted, its rewrite included. The fixed
router is the agent's mode here; free tool choice has its own test in
tests/agent.
"""

from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from app.retrieval.reranker import get_reranker
from tests.answering.conftest import Say, ScriptedChatModel
from tests.conversations.conftest import MakeConversation, PastQuestion
from tests.helpers import CONVERSATIONS, QUESTIONS, OrderKeepingReranker, ask, named

pytestmark = pytest.mark.anyio

ENGLISH_REFUSAL = "The documents do not contain an answer to this question."
ARABIC_REFUSAL = "لا تحتوي الوثائق على إجابة عن هذا السؤال."

PIPELINE_QUESTION = "How much pipeline was replaced?"
PIPELINE = Say("The authority replaced 42 kilometres of pipeline.", citing=("42 kilometres",))
COST = Say("The pipeline programme cost 7.4 million dinars.", citing=("7.4 million dinars",))
# What the follow-up means, given the question before it.
COST_QUESTION = "How much did the pipeline replacement programme cost?"

ARABIC_REVENUE_QUESTION = "كم بلغت إيرادات الهيئة؟"
ARABIC_REVENUE = Say("بلغت إيرادات الهيئة 41.6 مليون دينار.", citing=("41.6",))

UNKNOWN_THREAD = "00000000-0000-4000-8000-000000000000"


def thread_of(events: list[tuple[str, dict[str, Any]]]) -> str:
    [final] = named(events, "final")
    thread_id = final["thread_id"]
    assert isinstance(thread_id, str)
    return thread_id


async def turns_of(client: AsyncClient, thread_id: str) -> list[dict[str, Any]]:
    response = await client.get(f"{CONVERSATIONS}/{thread_id}")
    assert response.status_code == 200, response.text
    turns = response.json()["turns"]
    assert isinstance(turns, list)
    return turns


def listen_to_reranker(app: FastAPI, reranker: OrderKeepingReranker) -> None:
    """Every request re-ranks with this one, which records each question it is given."""
    app.dependency_overrides[get_reranker] = lambda: reranker


# --- a new conversation ---


async def test_a_question_without_a_thread_id_starts_a_conversation_that_keeps_its_answer(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.script = [PIPELINE]

    events = await ask(client, PIPELINE_QUESTION)

    [final] = named(events, "final")
    [turn] = await turns_of(client, thread_of(events))
    assert turn["position"] == 1
    assert turn["question"] == PIPELINE_QUESTION
    assert turn["answer"] == final["answer"] == PIPELINE.text
    assert turn["refusal"] is False
    assert turn["sentences"] == final["sentences"]
    assert turn["citations"] == final["citations"]
    assert turn["citations"][0]["locator"] == {"type": "page", "page": 3, "page_label": "1"}
    # A first question has nothing to be rewritten against.
    assert chat_model.rewrites_asked == []


# --- a follow-up ---


async def test_a_follow_up_that_only_makes_sense_with_the_previous_turn_is_answered_from_it(
    app: FastAPI,
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    reranker: OrderKeepingReranker,
) -> None:
    """
    "And what did it cost?" names nothing to search for. Read against the
    question before it, it is the pipeline programme's cost, which is on
    another page than the first answer.
    """
    listen_to_reranker(app, reranker)
    chat_model.script = [PIPELINE]
    thread_id = thread_of(await ask(client, PIPELINE_QUESTION))
    chat_model.script = [COST]
    chat_model.rewrites = [(PIPELINE_QUESTION, COST_QUESTION)]

    events = await ask(client, "And what did it cost?", thread_id)

    # Retrieval was asked the standalone question, not the follow-up.
    assert reranker.questions == [PIPELINE_QUESTION, COST_QUESTION]
    [final] = named(events, "final")
    assert final["refusal"] is False
    assert final["thread_id"] == thread_id
    [citation] = final["citations"]
    assert citation["locator"] == {"type": "page", "page": 5, "page_label": "3"}
    first, second = await turns_of(client, thread_id)
    assert (first["position"], first["question"]) == (1, PIPELINE_QUESTION)
    # Kept as the person wrote it.
    assert (second["position"], second["question"]) == (2, "And what did it cost?")
    assert second["citations"] == final["citations"]


@pytest.mark.parametrize(
    ("first_question", "first_answer", "follow_up", "standalone", "refusal"),
    [
        # An English follow-up in an Arabic conversation, which the rewrite
        # carries into Arabic: the answer is still English.
        (
            ARABIC_REVENUE_QUESTION,
            ARABIC_REVENUE,
            "And in 2022?",
            "كم بلغت إيرادات الهيئة في عام 2022؟",
            ENGLISH_REFUSAL,
        ),
        # And the other way round.
        (
            PIPELINE_QUESTION,
            PIPELINE,
            "وماذا عن عام 2024؟",
            "How much pipeline was replaced in 2024?",
            ARABIC_REFUSAL,
        ),
    ],
)
async def test_a_follow_up_is_answered_in_the_language_it_was_written_in(
    client: AsyncClient,
    english_report: str,
    arabic_report: str,
    chat_model: ScriptedChatModel,
    first_question: str,
    first_answer: Say,
    follow_up: str,
    standalone: str,
    refusal: str,
) -> None:
    chat_model.script = [first_answer]
    thread_id = thread_of(await ask(client, first_question))
    chat_model.rewrites = [(first_question, standalone)]
    chat_model.answerable = False

    events = await ask(client, follow_up, thread_id)

    [final] = named(events, "final")
    assert final["refusal"] is True
    assert final["answer"] == refusal
    # The answer model was told so too, not only the refusal's wording.
    told = "English" if refusal == ENGLISH_REFUSAL else "Arabic"
    assert chat_model.prompts[-1].endswith(f"Answer in {told}.")
    _, kept = await turns_of(client, thread_id)
    assert kept["refusal"] is True
    assert kept["answer"] == refusal
    assert kept["citations"] == []


async def test_a_follow_up_is_read_against_only_the_latest_turns(
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    make_conversation: MakeConversation,
) -> None:
    """A long conversation does not grow every follow-up's prompt without end."""
    thread_id = await make_conversation(
        [PastQuestion(f"Question number {number}?") for number in range(1, 8)]
    )
    chat_model.script = [PIPELINE]

    await ask(client, "And the pipeline?", thread_id)

    [shown] = chat_model.rewrites_asked
    assert [number for number in range(1, 8) if f"Question number {number}?" in shown] == [
        3,
        4,
        5,
        6,
        7,
    ]
    assert len(await turns_of(client, thread_id)) == 8


async def test_a_rewrite_that_is_not_a_question_leaves_the_follow_up_as_asked(
    app: FastAPI,
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    reranker: OrderKeepingReranker,
    make_conversation: MakeConversation,
) -> None:
    thread_id = await make_conversation([PastQuestion(PIPELINE_QUESTION)])
    listen_to_reranker(app, reranker)
    chat_model.raw_rewrite = '{"question": ""}'
    chat_model.script = [PIPELINE]

    events = await ask(client, "And the pipeline in 2023?", thread_id)

    assert reranker.questions == ["And the pipeline in 2023?"]
    [final] = named(events, "final")
    assert final["refusal"] is False


# --- what is refused, and what is not kept ---


async def test_a_question_sent_with_an_unknown_thread_id_is_not_found_and_not_answered(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    response = await client.post(
        QUESTIONS, json={"question": "And in 2022?", "thread_id": UNKNOWN_THREAD}
    )

    assert response.status_code == 404
    assert chat_model.prompts == chat_model.rewrites_asked == []
    assert (await client.get(CONVERSATIONS)).json() == []


async def test_a_thread_id_that_is_not_one_is_rejected(
    client: AsyncClient, chat_model: ScriptedChatModel
) -> None:
    response = await client.post(
        QUESTIONS, json={"question": "And in 2022?", "thread_id": "../conversations"}
    )

    assert response.status_code == 422
    assert {tuple(error["loc"]) for error in response.json()["detail"]} == {("body", "thread_id")}


async def test_a_question_that_ends_in_an_error_is_not_kept(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.script = [PIPELINE]
    thread_id = thread_of(await ask(client, PIPELINE_QUESTION))
    chat_model.error = RuntimeError("the model is down")

    follow_up = await ask(client, "And in 2022?", thread_id)
    new = await ask(client, "How much revenue was there?")

    for events in (follow_up, new):
        assert [event for event, _ in events][-1] == "error"
        assert named(events, "final") == []
    [conversation] = (await client.get(CONVERSATIONS)).json()
    assert conversation["thread_id"] == thread_id
    assert conversation["turns"] == 1


async def test_an_answer_that_cannot_be_kept_ends_the_stream_in_an_error(
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The `final` carries the thread id, so it is not sent for a turn not kept."""

    async def fail(*args: object, **kwargs: object) -> str:
        raise ConnectionError("the database went away")

    monkeypatch.setattr("app.answering.router.record_turn", fail)
    chat_model.script = [PIPELINE]

    events = await ask(client, PIPELINE_QUESTION)

    assert named(events, "final") == []
    [error] = named(events, "error")
    assert [event for event, _ in events][-1] == "error"
    assert "database" not in error["message"]
