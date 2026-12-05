"""
Unit tests for the re-ranker threshold setting: one threshold per re-ranker
model, and a process that has none for its re-ranker does not start. No app,
no database.
"""

from typing import Any

import pytest
from pydantic import ValidationError

from app.core.settings import Settings

RERANKER = "test/a-reranker"


def test_the_default_reranker_has_a_threshold() -> None:
    settings = Settings(_env_file=None, debug=True)

    assert settings.reranker_model in settings.reranker_thresholds


def test_the_threshold_used_is_the_one_stored_for_the_reranker_in_use() -> None:
    settings = Settings(
        _env_file=None,
        debug=True,
        reranker_model=RERANKER,
        reranker_thresholds={"test/another-reranker": 0.9, RERANKER: 0.2},
    )

    assert settings.reranker_threshold == 0.2


def test_the_thresholds_are_read_from_the_environment_as_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FASTAPI_RERANKER_MODEL", RERANKER)
    monkeypatch.setenv("FASTAPI_RERANKER_THRESHOLDS", f'{{"{RERANKER}": 0.3}}')

    settings = Settings(_env_file=None, debug=True)

    assert settings.reranker_threshold == 0.3


@pytest.mark.parametrize(
    "values",
    [
        # A re-ranker named with no threshold for it: debug or not, no
        # question could be told apart from a guess.
        {"reranker_model": RERANKER},
        {"reranker_model": RERANKER, "debug": False},
        {"reranker_thresholds": {}},
        # Numbers no score can be compared with.
        {"reranker_model": RERANKER, "reranker_thresholds": {RERANKER: float("nan")}},
        {"reranker_model": RERANKER, "reranker_thresholds": {RERANKER: float("inf")}},
    ],
)
def test_settings_without_a_usable_threshold_for_the_reranker_are_refused(
    values: dict[str, Any],
) -> None:
    given: dict[str, Any] = {
        "debug": True,
        "allowed_hosts": ["api.example.com"],
        "ANTHROPIC_API_KEY": "not-a-key",
        **values,
    }

    with pytest.raises(ValidationError, match="threshold"):
        Settings(_env_file=None, **given)
