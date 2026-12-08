"""
Fixtures for the conversation tests: the scripted chat model the answering
tests use, and conversations put straight into the database.
"""

import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol

import pytest
from fastapi import FastAPI
from sqlmodel.ext.asyncio.session import AsyncSession

from app.answering.chat_model import get_chat_model
from app.conversations.models import Conversation, Turn
from tests.answering.conftest import ScriptedChatModel

# A citation as the stream contract shapes one, for turns made as rows.
CITATION: dict[str, Any] = {
    "handle": "P1",
    "document_id": "example-water-report-2023",
    "document_title": {"en": "Example Water Authority Annual Report 2023", "ar": None},
    "locator": {"type": "page", "page": 3, "page_label": "1"},
    "snippet": "The authority replaced 42 kilometres of pipeline in 2023.",
}


@dataclass(frozen=True)
class PastQuestion:
    """A turn to put in: answered and cited, unless it is a refusal."""

    question: str
    answer: str = "The authority replaced 42 kilometres of pipeline."
    refusal: bool = False


@pytest.fixture
def chat_model(app: FastAPI) -> ScriptedChatModel:
    """The chat model the app under test will use. Script its rewrite and answer."""
    model = ScriptedChatModel()
    app.dependency_overrides[get_chat_model] = lambda: model
    return model


class MakeConversation(Protocol):
    async def __call__(
        self, turns: Sequence[PastQuestion], *, updated_at: datetime | None = None
    ) -> str: ...


@pytest.fixture
def make_conversation(db: AsyncSession) -> MakeConversation:
    """
    Puts a conversation in as rows, its turns in order, for a test about
    reading conversations rather than asking. Gives its thread id.
    """

    async def make(turns: Sequence[PastQuestion], *, updated_at: datetime | None = None) -> str:
        moment = updated_at or datetime(2026, 1, 1, tzinfo=UTC)
        conversation = Conversation(id=uuid.uuid4(), created_at=moment, updated_at=moment)
        db.add(conversation)
        await db.flush()
        for position, turn in enumerate(turns, start=1):
            cited = not turn.refusal
            db.add(
                Turn(
                    conversation_id=conversation.id,
                    position=position,
                    question=turn.question,
                    answer=turn.answer,
                    refusal=turn.refusal,
                    sentences=[{"text": turn.answer, "handles": ["P1"]}] if cited else [],
                    citations=[CITATION] if cited else [],
                )
            )
        await db.commit()
        return str(conversation.id)

    return make
