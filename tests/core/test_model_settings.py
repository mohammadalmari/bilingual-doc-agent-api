"""
Unit tests for the re-ranker threshold settings, a question's and a
summary's document name's: one threshold per re-ranker model, and a process
that has none for its re-ranker does not start. No app, no database.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from app.core.settings import Settings

RERANKER = "test/a-reranker"


def test_the_default_reranker_has_a_threshold() -> None:
    settings = Settings(_env_file=None, debug=True)

    assert settings.reranker_model in settings.reranker_thresholds
    assert settings.reranker_model in settings.document_name_thresholds


def test_the_threshold_used_is_the_one_stored_for_the_reranker_in_use() -> None:
    settings = Settings(
        _env_file=None,
        debug=True,
        reranker_model=RERANKER,
        reranker_thresholds={"test/another-reranker": 0.9, RERANKER: 0.2},
        document_name_thresholds={"test/another-reranker": 0.1, RERANKER: 0.7},
    )

    assert settings.reranker_threshold == 0.2
    assert settings.document_name_threshold == 0.7


def test_the_thresholds_are_read_from_the_environment_as_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FASTAPI_RERANKER_MODEL", RERANKER)
    monkeypatch.setenv("FASTAPI_RERANKER_THRESHOLDS", f'{{"{RERANKER}": 0.3}}')
    monkeypatch.setenv("FASTAPI_DOCUMENT_NAME_THRESHOLDS", f'{{"{RERANKER}": 0.6}}')

    settings = Settings(_env_file=None, debug=True)

    assert settings.reranker_threshold == 0.3
    assert settings.document_name_threshold == 0.6


QUESTION = "FASTAPI_RERANKER_THRESHOLDS"
NAME = "FASTAPI_DOCUMENT_NAME_THRESHOLDS"


@pytest.mark.parametrize(
    ("values", "variable"),
    [
        # A re-ranker named with no threshold for it: debug or not, no
        # question could be told apart from a guess.
        ({"reranker_model": RERANKER}, QUESTION),
        ({"reranker_model": RERANKER, "debug": False}, QUESTION),
        # A question threshold but no document-name one: no summary request
        # could be told from a guess.
        ({"reranker_model": RERANKER, "reranker_thresholds": {RERANKER: 0.2}}, NAME),
        ({"document_name_thresholds": {}}, NAME),
        ({"reranker_thresholds": {}}, QUESTION),
        # Numbers no score can be compared with.
        ({"reranker_model": RERANKER, "reranker_thresholds": {RERANKER: float("nan")}}, QUESTION),
        ({"reranker_model": RERANKER, "reranker_thresholds": {RERANKER: float("inf")}}, QUESTION),
        ({"document_name_thresholds": {"BAAI/bge-reranker-v2-m3": float("nan")}}, NAME),
    ],
)
def test_settings_without_a_usable_threshold_for_the_reranker_are_refused(
    values: dict[str, Any], variable: str
) -> None:
    """The error names the variable to fix."""
    given: dict[str, Any] = {
        "debug": True,
        "allowed_hosts": ["api.example.com"],
        "ANTHROPIC_API_KEY": "not-a-key",
        **values,
    }

    with pytest.raises(
        ValidationError, match=f"{variable} has no threshold|threshold in {variable}"
    ):
        Settings(_env_file=None, **given)


# --- the chat model's provider ---


def test_the_local_model_is_chosen_by_the_provider_and_the_model_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Going local changes two variables; the Ollama address has a default."""
    monkeypatch.setenv("FASTAPI_CHAT_MODEL_PROVIDER", "ollama")
    monkeypatch.setenv("FASTAPI_CHAT_MODEL", "gemma4:e4b")

    settings = Settings(_env_file=None, debug=True)

    assert settings.chat_model_provider == "ollama"
    assert settings.chat_model == "gemma4:e4b"
    assert settings.ollama_base_url == "http://localhost:11434"


def test_production_settings_for_the_local_model_need_no_key_for_the_hosted_one() -> None:
    """A machine with no internet connection has no use for one."""
    settings = Settings(
        _env_file=None,
        debug=False,
        allowed_hosts=["api.example.com"],
        chat_model_provider="ollama",
        chat_model="gemma4:e4b",
        ANTHROPIC_API_KEY=None,
        API_SERVICE_TOKEN="not-a-token",
    )

    assert settings.anthropic_api_key is None


def test_the_ollama_address_is_read_without_a_trailing_slash() -> None:
    settings = Settings(_env_file=None, debug=True, ollama_base_url="http://ollama:11434/")

    assert settings.ollama_base_url == "http://ollama:11434"


@pytest.mark.parametrize("address", ["ollama:11434", "localhost", ""])
def test_an_ollama_address_without_a_scheme_is_refused(address: str) -> None:
    with pytest.raises(ValidationError, match="FASTAPI_OLLAMA_BASE_URL"):
        Settings(_env_file=None, debug=True, ollama_base_url=address)


def test_a_provider_the_app_cannot_build_is_refused() -> None:
    # As the environment would give it: a value the type does not allow.
    given: dict[str, Any] = {"chat_model_provider": "openai"}

    with pytest.raises(ValidationError, match="chat_model_provider"):
        Settings(_env_file=None, debug=True, **given)


@pytest.mark.parametrize(
    ("provider", "set_to", "mode"),
    [
        pytest.param("anthropic", None, "tools", id="hosted-default"),
        pytest.param("ollama", None, "router", id="local-default"),
        pytest.param("anthropic", "router", "router", id="hosted-set"),
        pytest.param("ollama", "tools", "tools", id="local-set"),
    ],
)
def test_the_agent_mode_follows_the_provider_unless_it_is_set(
    monkeypatch: pytest.MonkeyPatch, provider: str, set_to: str | None, mode: str
) -> None:
    # Through the environment, as compose passes it: unset is empty there.
    monkeypatch.setenv("FASTAPI_CHAT_MODEL_PROVIDER", provider)
    monkeypatch.setenv("FASTAPI_AGENT_MODE", set_to or "")

    assert Settings(_env_file=None, debug=True).agent_mode == mode


def test_an_agent_mode_the_app_does_not_have_is_refused() -> None:
    given: dict[str, Any] = {"agent_mode": "planner"}

    with pytest.raises(ValidationError, match="agent_mode"):
        Settings(_env_file=None, debug=True, **given)
