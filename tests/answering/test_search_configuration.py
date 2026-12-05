"""
The question endpoint parses a question under the full-text configurations
the settings name. Over HTTP, with an app of its own whose Arabic
configuration is one Postgres does not have.
"""

from typing import Any

import pytest
from httpx import AsyncClient

from tests.answering.conftest import ScriptedChatModel
from tests.helpers import ask

pytestmark = pytest.mark.anyio


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    return {"full_text_configuration_arabic": "no_such_configuration"}


async def test_a_question_is_parsed_under_the_configuration_the_settings_name(
    client: AsyncClient, english_report: str, chat_model: ScriptedChatModel
) -> None:
    """A name Postgres does not know fails the search: the setting reached it."""
    events = await ask(client, "كم بلغت الإيرادات؟")

    assert [name for name, _ in events] == ["status", "error"]
    assert chat_model.prompts == []
