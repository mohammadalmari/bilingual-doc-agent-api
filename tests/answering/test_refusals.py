"""
Refusals from the question endpoint, over HTTP: the three ways a question
the documents do not answer ends in a `final` refusal. The English fixture
PDF is ingested by the real stages; the re-ranker and the chat model are
stand-ins whose scores and replies the tests fix.
"""

from collections.abc import Sequence
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from app.core.settings import Settings
from app.retrieval.reranker import get_reranker
from tests.answering.conftest import Say, ScriptedChatModel
from tests.helpers import Event, ask, named

pytestmark = pytest.mark.anyio

ENGLISH_REFUSAL = "The documents do not contain an answer to this question."
ARABIC_REFUSAL = "لا تحتوي الوثائق على إجابة عن هذا السؤال."

PIPELINE = Say("The authority replaced 42 kilometres of pipeline.", citing=("42 kilometres",))
UNCITED = Say("The authority also built a dam.")


class FixedScoreReranker:
    """A re-ranker that gives every passage the same score, best first."""

    def __init__(self, best: float) -> None:
        self.best = best

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        # The first is the best; the others a little below it.
        return [self.best - position * 1e-6 for position in range(len(texts))]


def use_reranker(app: FastAPI, best: float) -> None:
    app.dependency_overrides[get_reranker] = lambda: FixedScoreReranker(best)


def the_refusal(events: list[Event]) -> dict[str, Any]:
    """The stream's one `final`, checked to be a refusal as the contract shapes one."""
    assert events[-1][0] == "final"
    assert named(events, "error") == []
    [final] = named(events, "final")
    assert final["refusal"] is True
    assert final["sentences"] == []
    assert final["citations"] == []
    return final


# --- refusal layer one: no passage reaches the re-ranker threshold ---


@pytest.mark.parametrize(
    ("question", "refusal"),
    [
        ("What is the capital of France?", ENGLISH_REFUSAL),
        ("ما هي عاصمة فرنسا؟", ARABIC_REFUSAL),
    ],
)
async def test_a_question_with_no_passage_above_the_threshold_is_refused_without_the_model(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
    english_report: str,
    chat_model: ScriptedChatModel,
    question: str,
    refusal: str,
) -> None:
    use_reranker(app, settings.reranker_threshold - 1e-4)
    chat_model.script = [PIPELINE]

    events = await ask(client, question)

    final = the_refusal(events)
    assert final["answer"] == refusal
    assert final["usage"] is None
    assert chat_model.prompts == []
    assert [data["step"] for data in named(events, "status")] == ["searching"]
    assert named(events, "token") == []


async def test_a_question_whose_best_passage_scores_exactly_the_threshold_is_answered(
    app: FastAPI,
    client: AsyncClient,
    settings: Settings,
    english_report: str,
    chat_model: ScriptedChatModel,
) -> None:
    use_reranker(app, settings.reranker_threshold)
    chat_model.script = [PIPELINE]

    events = await ask(client, "How much pipeline was replaced?")

    [final] = named(events, "final")
    assert final["refusal"] is False
    assert final["answer"] == PIPELINE.text


# --- refusal layer two: the model says the passages do not answer ---


async def test_a_reply_that_the_passages_do_not_answer_is_a_refusal_and_streams_no_text(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    """
    Asked in Arabic. The model flags the question unanswerable and writes a
    sentence anyway: the flag wins, and the sentence is neither streamed nor
    cited.
    """
    chat_model.answerable = False
    chat_model.script = [PIPELINE]

    events = await ask(client, "كم كيلومتراً من الأنابيب استبدلت الهيئة في عام ٢٠١٩؟")

    final = the_refusal(events)
    assert final["answer"] == ARABIC_REFUSAL
    assert final["usage"] == {"input_tokens": 120, "output_tokens": 30}
    assert len(chat_model.prompts) == 1
    assert named(events, "token") == []
    assert named(events, "citation") == []


# --- a sentence without a citation: one retry, then a refusal ---


@pytest.mark.parametrize(
    "script",
    [
        [PIPELINE, UNCITED],  # one sentence of two cites nothing
        [Say("The authority built a dam.", handles=("P99", "page 3"))],  # only invented handles
        [],  # answerable, and not one sentence
    ],
)
async def test_an_answer_still_uncited_after_one_retry_is_a_refusal_that_replaces_the_text(
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    script: list[Say],
) -> None:
    chat_model.script = script

    events = await ask(client, "How much pipeline was replaced, and was a dam built?")

    final = the_refusal(events)
    assert final["answer"] == ENGLISH_REFUSAL
    # Asked twice, never a third time, and what both calls counted.
    assert len(chat_model.prompts) == 2
    assert final["usage"] == {"input_tokens": 240, "output_tokens": 60}
    # The first reply was streamed before it could be checked; the refusal
    # is what replaces it.
    streamed = "".join(token["text"] for token in named(events, "token"))
    assert streamed == " ".join(say.text for say in script)


async def test_a_retry_in_which_the_model_says_the_passages_do_not_answer_is_a_refusal(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.script = [UNCITED]
    # A cited sentence, so that only the flag makes this a refusal.
    chat_model.retry_script = [PIPELINE]
    chat_model.retry_answerable = False

    events = await ask(client, "Did the authority build a dam?")

    final = the_refusal(events)
    assert final["answer"] == ENGLISH_REFUSAL
    assert len(chat_model.prompts) == 2
