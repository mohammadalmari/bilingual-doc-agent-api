"""
Tracing on, with Langfuse not running: the app starts, and questions are
answered as they would be without tracing. Only the traces are lost.
"""

from typing import Any

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from app.core.langfuse import LangfuseTracer
from tests.answering.conftest import Say, ScriptedChatModel
from tests.helpers import ask, named

pytestmark = pytest.mark.anyio


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    return {
        "tracing": True,
        "LANGFUSE_PUBLIC_KEY": "pk-lf-nowhere",
        "LANGFUSE_SECRET_KEY": "sk-lf-nowhere",
        # Nothing listens on the discard port.
        "LANGFUSE_BASE_URL": "http://127.0.0.1:9",
    }


async def test_with_langfuse_down_the_app_starts_and_answers(
    app: FastAPI, client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.script = [
        Say("The authority replaced 42 kilometres of pipeline.", citing=("42 kilometres",))
    ]

    events = await ask(client, "How much pipeline was replaced?")

    assert isinstance(app.state.tracer, LangfuseTracer)
    [final] = named(events, "final")
    assert final["refusal"] is False
