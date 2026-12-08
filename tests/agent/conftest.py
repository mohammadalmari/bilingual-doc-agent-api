"""
Fixtures for the agent tests: the scripted chat model the answering tests
use, and a re-ranker that finds what a search names.
"""

import re
from collections.abc import Sequence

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
