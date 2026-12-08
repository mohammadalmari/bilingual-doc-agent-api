"""
Which models the app is wired to: the ones its settings name. Over HTTP for
the embedding model and the re-ranker, with an app of its own whose settings
name models that exist nowhere; by looking at the client for the chat model,
which is built but never called (calling it would be a request to the
provider).
"""

import socket
from pathlib import Path
from typing import Any, NoReturn

import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI
from httpx import AsyncClient
from huggingface_hub import constants as hf_constants
from huggingface_hub.utils import _detect_agent as hf_detect_agent
from langchain_anthropic import ChatAnthropic
from starlette.requests import Request

from app.answering.chat_model import get_chat_model
from app.core.settings import Settings
from app.ingestion.embedder import get_embedder
from app.main import create_app
from app.retrieval.reranker import get_reranker
from tests.answering.conftest import ScriptedChatModel
from tests.helpers import ask

pytestmark = pytest.mark.anyio

# Not on Hugging Face and not on disk. The tests must not load a real model,
# and one a developer has downloaded would be loaded.
EMBEDDING_MODEL = "test/not-a-real-model"
RERANKER_MODEL = "test/not-a-real-reranker"
CHAT_MODEL = "claude-not-the-default"


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    return {
        "embedding_model": EMBEDDING_MODEL,
        "reranker_model": RERANKER_MODEL,
        "reranker_thresholds": {RERANKER_MODEL: 0.5},
        "document_name_thresholds": {RERANKER_MODEL: 0.5},
        "chat_model": CHAT_MODEL,
    }


@pytest.fixture
def no_network(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[object]:
    """
    Refuses every connection made through Python's sockets, and gives the
    addresses that were tried. A patch, to see an attempt to go out and to
    stop it going anywhere. The database driver does not connect this way.

    huggingface_hub fetches a list from the Hub to build its requests'
    headers, then keeps it for the process and on disk for a day. Both are
    emptied here, or an earlier test or a recent run on this machine would
    hide a call that builds them.
    """
    monkeypatch.setattr(
        hf_constants, "AGENT_HARNESSES_PATH", str(tmp_path / "agent-harnesses.json")
    )
    monkeypatch.setattr(hf_detect_agent, "_registry", None)
    attempts: list[object] = []

    def refuse(_socket: socket.socket, address: object) -> NoReturn:
        attempts.append(address)
        raise OSError("The tests have no network")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    return attempts


async def test_a_question_does_not_download_an_embedding_model_that_is_not_on_disk(
    app: FastAPI,
    client: AsyncClient,
    chat_model: ScriptedChatModel,
    caplog: pytest.LogCaptureFixture,
    no_network: list[object],
) -> None:
    """Fetching gigabytes inside a request, from the network, is never right."""
    # Take the stand-in away: this test is about the app's own embedder.
    del app.dependency_overrides[get_embedder]

    events = await ask(client, "How much pipeline was replaced?")

    assert no_network == []
    assert [name for name, _ in events] == ["status", "error"]
    assert EMBEDDING_MODEL not in str(events)
    assert EMBEDDING_MODEL in caplog.text
    assert chat_model.prompts == []


async def test_a_question_does_not_download_a_re_ranker_that_is_not_on_disk(
    app: FastAPI,
    client: AsyncClient,
    english_report: str,
    chat_model: ScriptedChatModel,
    caplog: pytest.LogCaptureFixture,
    no_network: list[object],
) -> None:
    # Take the stand-in away: this test is about the app's own re-ranker.
    # The report is ingested so that there is something to re-rank.
    del app.dependency_overrides[get_reranker]

    events = await ask(client, "How much pipeline was replaced?")

    assert no_network == []
    assert [name for name, _ in events] == ["status", "error"]
    assert RERANKER_MODEL not in str(events)
    assert RERANKER_MODEL in caplog.text
    assert chat_model.prompts == []


async def test_a_debug_app_starts_with_no_key_for_the_chat_model_and_says_so(
    settings: Settings, _test_database: None, capsys: pytest.CaptureFixture[str]
) -> None:
    """So that everything but answering can be worked on without one."""
    keyless = settings.model_copy(update={"anthropic_api_key": None})
    app = create_app(keyless)

    async with LifespanManager(app):
        model = app.state.chat_model

    assert isinstance(model, ChatAnthropic)
    # Read from the console, where a developer would see it: building an app
    # sets logging up again, which takes pytest's own log capture off.
    # Without the warning, the first sign is a question failing with what
    # reads as a connection error.
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().out


async def test_an_app_with_a_key_does_not_warn_about_one(
    settings: Settings, _test_database: None, capsys: pytest.CaptureFixture[str]
) -> None:
    app = create_app(settings)

    async with LifespanManager(app):
        pass

    assert "ANTHROPIC_API_KEY" not in capsys.readouterr().out


async def test_the_chat_model_is_the_hosted_one_the_settings_name(app: FastAPI) -> None:
    del app.dependency_overrides[get_chat_model]

    model = get_chat_model(Request({"type": "http", "app": app}))

    assert isinstance(model, ChatAnthropic)
    assert model.model == CHAT_MODEL
