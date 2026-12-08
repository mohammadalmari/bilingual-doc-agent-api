"""Fixtures for the agent tests: the scripted chat model the answering tests use."""

import pytest
from fastapi import FastAPI

from app.answering.chat_model import get_chat_model
from tests.answering.conftest import ScriptedChatModel


@pytest.fixture
def chat_model(app: FastAPI) -> ScriptedChatModel:
    """The chat model the app under test will use. Script its tool calls and answer."""
    model = ScriptedChatModel()
    app.dependency_overrides[get_chat_model] = lambda: model
    return model
