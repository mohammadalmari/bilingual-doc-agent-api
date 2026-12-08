"""
Fixtures for the eval harness tests: a chat model scripted per question, a
judge that says what the test scripted, and the command run as a person runs
it, on files the test writes.
"""

import json
from collections.abc import Awaitable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, override

import pytest
from asyncer import asyncify
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from app.core.settings import Settings
from app.evals.__main__ import main
from app.evals.report import RunReport
from app.retrieval.reranker import Reranker
from tests.answering.conftest import Say, ScriptedChatModel
from tests.helpers import (
    ARABIC_REPORT,
    ENGLISH_REPORT,
    REGIONAL_FIGURES,
    HashingEmbedder,
    OrderKeepingReranker,
)
from tests.ingestion.sources import DOCUMENT, write_manifest

# What the test price table charges the default chat model, per million
# tokens. The scripted model counts 120 input and 30 output tokens a call.
INPUT_PRICE = 1000.0
OUTPUT_PRICE = 2000.0
COST_OF_ONE_CALL = (120 * INPUT_PRICE + 30 * OUTPUT_PRICE) / 1_000_000

# Sentences the scripted model writes from the fixture reports, with the
# phrase each rests on. The pipeline figure is on physical page 3 of the
# English report and the revenue on page 5; the Arabic report's revenue on
# its page 4.
PIPELINE = Say("The authority replaced 42 kilometres of pipeline.", citing=("42 kilometres",))
REVENUE = Say("Revenue was 58.3 million dinars.", citing=("58.3 million dinars",))
ARABIC_REVENUE = Say("بلغت إيرادات الهيئة 41.6 مليون دينار.", citing=("41.6",))

PIPELINE_QUESTION = "How much pipeline did the authority replace in 2023?"
ARABIC_REVENUE_QUESTION = "كم بلغت إيرادات الهيئة في عام ٢٠٢١؟"
REFUSAL_QUESTION = "How many dams did the authority build in 1999?"


def item(
    id_: str,
    question: str,
    sources: Sequence[Sequence[tuple[str, int]]] = (),
    *,
    language: str = "en",
    type_: str = "fact",
    expected_answer: str = "As scripted.",
    previous: str | None = None,
) -> str:
    """
    One `[[item]]` of a dataset file. A source is a list of (document, page).
    With `previous`, a follow-up to that question.
    """
    places = ", ".join(
        "[" + ", ".join(f'{{ document = "{d}", page = {p} }}' for d, p in source) + "]"
        for source in sources
    )
    return (
        "[[item]]\n"
        f"id = {json.dumps(id_)}\n"
        f"question = {json.dumps(question, ensure_ascii=False)}\n"
        f"expected_answer = {json.dumps(expected_answer, ensure_ascii=False)}\n"
        f"expected_sources = [{places}]\n"
        f'language = "{language}"\n'
        f'type = "{type_}"\n'
        + ("" if previous is None else f"previous = {json.dumps(previous, ensure_ascii=False)}\n")
    )


PIPELINE_ITEM = item("pipeline", PIPELINE_QUESTION, [[(ENGLISH_REPORT.id, 3)]], type_="number")
ARABIC_ITEM = item(
    "arabic-revenue", ARABIC_REVENUE_QUESTION, [[(ARABIC_REPORT.id, 4)]], language="ar"
)
REFUSAL_ITEM = item("dams", REFUSAL_QUESTION, type_="refusal")


class ByQuestionChatModel(ScriptedChatModel):
    """
    The scripted chat model, with a script per question: a run asks one
    model every item's question. A question scripted None is one the model
    says the passages do not answer.
    """

    replies: dict[str, list[Say] | None] = Field(default_factory=dict)

    @override
    def _reply(self, prompt: str) -> str:
        question = next((q for q in self.replies if q in prompt), None)
        assert question is not None, "The scripted model was asked a question it has no reply for"
        script = self.replies[question]
        self.script = script or []
        self.answerable = script is not None
        return super()._reply(prompt)


class ScriptedJudgeModel(BaseChatModel):
    """
    Stands in for the judge model. Gives the scripted correctness verdict,
    and finds a passage supports its sentence unless the passage has one of
    the `unsupported` phrases in it.
    """

    correctness: str = "correct"
    unsupported: tuple[str, ...] = ()
    # What it was asked, one entry per call.
    prompts: list[str] = Field(default_factory=list)
    # Raised in place of judging: every judgement, or only `failing` ones.
    error: Exception | None = None
    failing: Literal["correctness", "support"] | None = None

    @property
    @override
    def _llm_type(self) -> str:
        return "scripted-judge"

    @override
    def with_structured_output(
        self, schema: dict[str, Any] | type, *, include_raw: bool = False, **kwargs: Any
    ) -> Runnable[LanguageModelInput, dict[str, Any] | BaseModel]:
        return self | JsonOutputParser()

    @override
    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        prompt = "\n".join(str(message.content) for message in messages)
        self.prompts.append(prompt)
        kind = "support" if "<passage>" in prompt else "correctness"
        if self.error is not None and self.failing in (None, kind):
            raise self.error
        if kind == "support":
            verdict = (
                "not_supported"
                if any(phrase in prompt for phrase in self.unsupported)
                else "supported"
            )
        else:
            verdict = self.correctness
        reply = json.dumps({"reason": "As scripted.", "verdict": verdict})
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

    def asked(self, kind: str) -> int:
        """How many times it was asked for a `correctness` or a `support` judgement."""
        marker = "<passage>" if kind == "support" else "<expected_answer>"
        return sum(marker in prompt for prompt in self.prompts)


class LowReranker:
    """A re-ranker that finds nothing relevant: every text scores 0."""

    async def score(self, question: str, texts: Sequence[str]) -> list[float]:
        return [0.0] * len(texts)


@dataclass
class Outcome:
    """What a run left: its file, read back, and what it printed."""

    report: RunReport | None
    stdout: str
    stderr: str
    status: int


class Evaluate(Protocol):
    def __call__(
        self,
        items: Sequence[str],
        *,
        replies: Mapping[str, list[Say] | None] | None = None,
        arguments: Sequence[str] = (),
        chat_model: BaseChatModel | None = None,
        judge_model: ScriptedJudgeModel | None = None,
        reranker: Reranker | None = None,
    ) -> Awaitable[Outcome]: ...


@pytest.fixture
def judge() -> ScriptedJudgeModel:
    return ScriptedJudgeModel()


@pytest.fixture
def evaluate(
    settings: Settings,
    tmp_path: Path,
    judge: ScriptedJudgeModel,
    capsys: pytest.CaptureFixture[str],
) -> Evaluate:
    """
    Runs `python -m app.evals run` on a dataset of the given items, with a
    manifest listing the fixture documents, a price table and a judgement
    cache of the test's own. The cache is kept between runs of one test.
    """
    manifest = write_manifest(
        tmp_path,
        [
            {**DOCUMENT, "id": ENGLISH_REPORT.id},
            {**DOCUMENT, "id": ARABIC_REPORT.id},
            {**DOCUMENT, "id": REGIONAL_FIGURES.id, "kind": "spreadsheet"},
        ],
    )
    prices = tmp_path / "prices.toml"
    prices.write_text(
        "".join(
            f'[models."{name}"]\ninput = {INPUT_PRICE}\noutput = {OUTPUT_PRICE}\n'
            for name in (settings.chat_model, "scripted-model")
        ),
        encoding="utf-8",
    )
    runs = 0

    async def run(
        items: Sequence[str],
        *,
        replies: Mapping[str, list[Say] | None] | None = None,
        arguments: Sequence[str] = (),
        chat_model: BaseChatModel | None = None,
        judge_model: ScriptedJudgeModel | None = None,
        reranker: Reranker | None = None,
    ) -> Outcome:
        nonlocal runs
        runs += 1
        dataset = tmp_path / "dataset.toml"
        dataset.write_text("\n".join(items), encoding="utf-8")
        output = tmp_path / f"run-{runs}.json"
        command = [
            "run",
            *("--dataset", str(dataset)),
            *("--manifest", str(manifest)),
            *("--prices", str(prices)),
            *("--judgements", str(tmp_path / "judgements.json")),
            *("--output", str(output)),
            *arguments,
        ]
        model = chat_model or ByQuestionChatModel(replies=dict(replies or {}))
        status = 0
        try:
            # The command starts its own event loop, as it does from a shell.
            await asyncify(main)(
                command,
                settings=settings,
                # The stand-in, made for the embedding model the settings
                # and the arguments name, as the command makes the real one.
                embedder=HashingEmbedder,
                reranker=reranker or OrderKeepingReranker(),
                chat_model=model,
                judge_model=judge_model or judge,
            )
        except SystemExit as exit_:
            status = exit_.code if isinstance(exit_.code, int) else 1
        captured = capsys.readouterr()
        report = (
            RunReport.model_validate_json(output.read_text(encoding="utf-8"))
            if output.exists()
            else None
        )
        return Outcome(report, captured.out, captured.err, status)

    return run
