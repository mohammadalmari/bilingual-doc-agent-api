"""
The local chat model: the app's own Ollama client, as `build_chat_model`
makes it, talking to a stand-in Ollama server over HTTP. The stand-in reads
the request as Ollama would and replies in Ollama's streamed format, so what
is tested is everything on this side of the wire: what is asked for, and how
the reply is turned into the stream contract.

A real model on a real Ollama is not run here; the README says which tag was
checked by hand.
"""

import json
from collections.abc import Callable
from typing import Any

import httpx
import ollama
import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from langchain_ollama import ChatOllama

from app.answering.chat_model import LOCAL_CONTEXT_TOKENS, build_chat_model, get_chat_model
from app.answering.prompt import ANSWER_SCHEMA
from app.core.settings import Settings
from tests.answering.conftest import shown_passages
from tests.helpers import ask, named

pytestmark = pytest.mark.anyio

OLLAMA = "http://ollama.test:11434"
TAG = "local-test:4b"

type Reply = Callable[[list[tuple[str, str]]], dict[str, Any]]


class FakeOllama:
    """Answers `/api/chat` the way Ollama does: JSON lines, a piece at a time."""

    def __init__(self, reply: Reply, done_reason: str = "stop") -> None:
        self.reply = reply
        self.done_reason = done_reason
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        self.requests.append(body)
        prompt = "\n".join(message["content"] for message in body["messages"])
        text = json.dumps(self.reply(shown_passages(prompt)), ensure_ascii=False)
        lines = [
            {"model": body["model"], "message": {"role": "assistant", "content": text[i : i + 9]}}
            for i in range(0, len(text), 9)
        ]
        lines.append(
            {
                "model": body["model"],
                "message": {"role": "assistant", "content": ""},
                "done": True,
                "done_reason": self.done_reason,
                "prompt_eval_count": 900,
                "eval_count": 60,
            }
        )
        content = "".join(json.dumps(line) + "\n" for line in lines)
        return httpx.Response(
            200, content=content, headers={"content-type": "application/x-ndjson"}
        )


def citing(phrase: str, text: str) -> Reply:
    """A reply of one sentence, citing the passage shown that has `phrase`."""

    def reply(shown: list[tuple[str, str]]) -> dict[str, Any]:
        handle = next(handle for handle, passage in shown if phrase in passage)
        return {"answerable": True, "sentences": [{"text": text, "handles": [handle]}]}

    return reply


@pytest.fixture
def local_settings(settings: Settings) -> Settings:
    """What the operator changes to go local: the provider and the model."""
    return settings.model_copy(
        update={"chat_model_provider": "ollama", "chat_model": TAG, "ollama_base_url": OLLAMA}
    )


def use_local_model(app: FastAPI, settings: Settings, server: FakeOllama) -> ChatOllama:
    """The app's own Ollama client, its requests sent to `server`."""
    model = build_chat_model(settings)
    assert isinstance(model, ChatOllama)
    # The client's transport is the one thing replaced: the wire, not the model.
    model._async_client = ollama.AsyncClient(host=OLLAMA, transport=httpx.MockTransport(server))
    app.dependency_overrides[get_chat_model] = lambda: model
    return model


def test_the_local_model_is_the_ollama_one_the_settings_name(local_settings: Settings) -> None:
    model = build_chat_model(local_settings)

    assert isinstance(model, ChatOllama)
    assert model.model == TAG
    assert model.base_url == OLLAMA


async def test_a_question_to_the_local_model_is_answered_with_citations(
    app: FastAPI, client: AsyncClient, english_report: str, local_settings: Settings
) -> None:
    server = FakeOllama(
        citing("42 kilometres", "The authority replaced 42 kilometres of pipeline.")
    )
    use_local_model(app, local_settings, server)

    events = await ask(client, "How much pipeline was replaced?")

    (citation,) = named(events, "citation")
    assert citation["document_id"] == english_report
    assert citation["locator"] == {"type": "page", "page": 3, "page_label": "1"}
    (final,) = named(events, "final")
    assert final["refusal"] is False
    assert final["answer"] == "The authority replaced 42 kilometres of pipeline."
    assert final["usage"] == {"input_tokens": 900, "output_tokens": 60}


async def test_the_local_model_is_asked_for_the_same_structured_answer_as_the_hosted_one(
    app: FastAPI, client: AsyncClient, english_report: str, local_settings: Settings
) -> None:
    server = FakeOllama(citing("42 kilometres", "Pipeline was replaced."))
    use_local_model(app, local_settings, server)

    await ask(client, "How much pipeline was replaced?")

    (request,) = server.requests
    assert request["model"] == TAG
    # Ollama constrains the reply to this schema: sentences with handles.
    assert request["format"] == ANSWER_SCHEMA
    assert request["think"] is False
    # A smaller window would silently cut the start of the prompt.
    assert request["options"]["num_ctx"] == LOCAL_CONTEXT_TOKENS


async def test_an_arabic_question_to_the_local_model_is_answered_in_arabic(
    app: FastAPI, client: AsyncClient, arabic_report: str, local_settings: Settings
) -> None:
    sentence = "بلغت إيرادات الهيئة 41.6 مليون دينار."
    server = FakeOllama(citing("41.6", sentence))
    use_local_model(app, local_settings, server)

    events = await ask(client, "كم بلغت إيرادات الهيئة في عام ٢٠٢١؟")

    (final,) = named(events, "final")
    assert final["refusal"] is False
    assert final["answer"] == sentence
    assert final["citations"][0]["document_id"] == arabic_report


async def test_a_local_reply_cut_off_at_its_limit_is_an_error_not_an_answer(
    app: FastAPI, client: AsyncClient, english_report: str, local_settings: Settings
) -> None:
    """Ollama says so in its own field, `done_reason`, not the normalized one."""
    server = FakeOllama(citing("42 kilometres", "Pipeline was replaced."), done_reason="length")
    use_local_model(app, local_settings, server)

    events = await ask(client, "How much pipeline was replaced?")

    assert named(events, "final") == []
    assert events[-1][0] == "error"


async def test_the_local_model_saying_the_passages_do_not_answer_is_a_refusal(
    app: FastAPI, client: AsyncClient, english_report: str, local_settings: Settings
) -> None:
    server = FakeOllama(lambda _shown: {"answerable": False, "sentences": []})
    use_local_model(app, local_settings, server)

    events = await ask(client, "How much pipeline was replaced?")

    (final,) = named(events, "final")
    assert final["refusal"] is True
    assert named(events, "citation") == []
