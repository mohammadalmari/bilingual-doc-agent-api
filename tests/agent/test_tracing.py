"""
Tracing on, over HTTP: each question is one trace, holding its retrieval,
re-ranking, model calls and tool steps, with each model call's tokens and
cost.

The traces go to an in-memory exporter in place of Langfuse: what is
asserted on is what would be sent. The graph's own steps are Langfuse's
callback's to name, so only the steps this app marks are named here.
"""

import json
import uuid
from collections.abc import Generator, Iterator
from contextlib import contextmanager
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import SecretStr

from app.core.langfuse import LangfuseTracer
from app.core.settings import Settings
from app.core.tracing import get_tracer
from tests.answering.conftest import Say, ScriptedChatModel
from tests.helpers import ask, named

pytestmark = pytest.mark.anyio

PIPELINE = Say("The authority replaced 42 kilometres of pipeline.", citing=("42 kilometres",))
PIPELINE_AR = Say("استبدلت الهيئة 42 كيلومترًا من الأنابيب.", citing=("42 kilometres",))

TYPE = "langfuse.observation.type"
USAGE = "langfuse.observation.usage_details"
COST = "langfuse.observation.cost_details"
INPUT = "langfuse.observation.input"

# claude-opus-5-5 in evals/prices.toml, in US dollars per token.
OPUS_INPUT = 4.00 / 1_000_000
OPUS_OUTPUT = 20.00 / 1_000_000


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    return {"agent_mode": "tools"}


Traced = tuple[LangfuseTracer, InMemorySpanExporter]


@contextmanager
def _traced(app: FastAPI, settings: Settings, chat_model: str) -> Generator[Traced]:
    """The app's questions traced to an exporter here, `chat_model` priced."""
    exporter = InMemorySpanExporter()
    traced = settings.model_copy(
        update={
            "tracing": True,
            # One client per key in the process: a key of its own, so that
            # this tracer's exporter is the one used.
            "langfuse_public_key": f"pk-lf-test-{uuid.uuid4()}",
            "langfuse_secret_key": SecretStr("sk-lf-test"),
            # Nothing listens there; nothing is sent there either.
            "langfuse_base_url": "http://127.0.0.1:9",
            "chat_model": chat_model,
        }
    )
    tracer = LangfuseTracer(traced, span_exporter=exporter)
    app.dependency_overrides[get_tracer] = lambda: tracer
    try:
        yield tracer, exporter
    finally:
        tracer.shutdown()


@pytest.fixture
def hosted(app: FastAPI, settings: Settings) -> Iterator[Traced]:
    """Questions traced, with the hosted model's price."""
    with _traced(app, settings, "claude-opus-5-5") as traced:
        yield traced


@pytest.fixture
def local(app: FastAPI, settings: Settings) -> Iterator[Traced]:
    """Questions traced, with a local model's price: none."""
    with _traced(app, settings, "gemma4:e4b") as traced:
        yield traced


def sent(traced: Traced) -> list[ReadableSpan]:
    tracer, exporter = traced
    tracer.flush()
    return list(exporter.get_finished_spans())


def by_trace(spans: list[ReadableSpan]) -> dict[int, list[ReadableSpan]]:
    traces: dict[int, list[ReadableSpan]] = {}
    for span in spans:
        assert span.context is not None
        traces.setdefault(span.context.trace_id, []).append(span)
    return traces


def of_type(spans: list[ReadableSpan], kind: str) -> list[ReadableSpan]:
    return [span for span in spans if (span.attributes or {}).get(TYPE) == kind]


def details(span: ReadableSpan, key: str) -> dict[str, Any]:
    value = (span.attributes or {})[key]
    assert isinstance(value, str)
    return json.loads(value)


def root(spans: list[ReadableSpan]) -> ReadableSpan:
    [question] = [span for span in spans if span.parent is None]
    return question


@pytest.mark.parametrize(
    ("question", "said"),
    [
        pytest.param("How much pipeline was replaced?", PIPELINE, id="english"),
        pytest.param("كم كيلومترًا من الأنابيب استبدلت الهيئة؟", PIPELINE_AR, id="arabic"),
    ],
)
async def test_a_question_is_one_trace_of_its_retrieval_re_ranking_model_calls_and_tool_steps(
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    hosted: Traced,
    question: str,
    said: Say,
) -> None:
    chat_model.tool_calls = [[("search_documents", {"question": "pipeline replaced"})]]
    chat_model.script = [said]

    events = await ask(client, question)

    [final] = named(events, "final")
    assert final["refusal"] is False
    [trace] = by_trace(sent(hosted)).values()
    question_span = root(trace)
    assert question_span.name == "question"
    assert details(question_span, INPUT) == {"question": question}
    names = {span.name for span in trace}
    assert {"search_documents", "retrieval", "re-ranking"} <= names
    [tool] = of_type(trace, "tool")
    assert tool.name == "search_documents"
    assert [span.name for span in of_type(trace, "retriever")] == ["retrieval"]
    # Asked twice which tool to call (the second: none), and once to answer.
    assert len(of_type(trace, "generation")) == 3


async def test_two_questions_are_two_traces(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel, hosted: Traced
) -> None:
    chat_model.script = [PIPELINE]

    await ask(client, "How much pipeline was replaced?")
    await ask(client, "How much pipeline was replaced?")

    traces = by_trace(sent(hosted))
    assert len(traces) == 2
    for trace in traces.values():
        assert root(trace).name == "question"


async def test_each_model_call_has_its_tokens_and_its_cost_from_the_price_table(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel, hosted: Traced
) -> None:
    chat_model.script = [PIPELINE]

    events = await ask(client, "How much pipeline was replaced?")

    [final] = named(events, "final")
    generations = of_type(sent(hosted), "generation")
    assert generations
    for generation in generations:
        assert details(generation, USAGE)["input"] == 120
        assert details(generation, USAGE)["output"] == 30
        cost = details(generation, COST)
        assert cost["input"] == pytest.approx(120 * OPUS_INPUT)
        assert cost["output"] == pytest.approx(30 * OPUS_OUTPUT)
        assert cost["total"] == pytest.approx(120 * OPUS_INPUT + 30 * OPUS_OUTPUT)
    # The trace's tokens are the ones the answer reports.
    assert sum(details(g, USAGE)["input"] for g in generations) == final["usage"]["input_tokens"]
    assert sum(details(g, USAGE)["output"] for g in generations) == final["usage"]["output_tokens"]


async def test_a_local_models_calls_cost_zero_with_their_tokens_and_latency(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel, local: Traced
) -> None:
    chat_model.script = [PIPELINE]

    await ask(client, "How much pipeline was replaced?")

    spans = sent(local)
    generations = of_type(spans, "generation")
    assert generations
    for generation in generations:
        assert details(generation, COST) == {"input": 0.0, "output": 0.0, "total": 0.0}
        assert details(generation, USAGE)["input"] == 120
        assert generation.start_time is not None and generation.end_time is not None
        assert generation.end_time > generation.start_time
    question_span = root(spans)
    assert question_span.start_time is not None and question_span.end_time is not None
    assert question_span.end_time > question_span.start_time


async def test_a_follow_ups_rewrite_is_in_the_same_trace_as_its_answer(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel, hosted: Traced
) -> None:
    chat_model.script = [PIPELINE]
    first = await ask(client, "How much pipeline was replaced?")
    [final] = named(first, "final")
    sent(hosted)
    hosted[1].clear()
    chat_model.rewrites = [("pipeline", "How much pipeline was replaced in 2023?")]

    await ask(client, "And in 2023?", thread_id=final["thread_id"])

    [trace] = by_trace(sent(hosted)).values()
    # The rewrite, the choice of tool, the choice of none, the answer.
    assert len(of_type(trace, "generation")) == 4
    assert len(chat_model.rewrites_asked) == 1


async def test_a_question_that_fails_is_traced_as_failed(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel, hosted: Traced
) -> None:
    chat_model.error = RuntimeError("the provider is down")
    chat_model.script = [PIPELINE]

    events = await ask(client, "How much pipeline was replaced?")

    assert named(events, "error")
    question_span = root(sent(hosted))
    assert (question_span.attributes or {}).get("langfuse.observation.level") == "ERROR"


async def test_an_answer_that_cannot_be_kept_is_traced_as_failed(
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    hosted: Traced,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail(*args: object, **kwargs: object) -> str:
        raise ConnectionError("the database went away")

    monkeypatch.setattr("app.answering.router.record_turn", fail)
    chat_model.script = [PIPELINE]

    events = await ask(client, "How much pipeline was replaced?")

    assert named(events, "error")
    question_span = root(sent(hosted))
    assert (question_span.attributes or {}).get("langfuse.observation.level") == "ERROR"
