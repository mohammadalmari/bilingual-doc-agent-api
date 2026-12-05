"""
Unit tests for the full-text configuration settings: one per script, read
from the environment, and a name that cannot be a configuration is refused
at startup. No app, no database.
"""

import pytest
from pydantic import ValidationError

from app.core.settings import Settings


def test_arabic_words_are_searched_under_the_arabic_configuration_by_default() -> None:
    settings = Settings(_env_file=None, debug=True)

    assert settings.full_text_configuration_arabic == "arabic"
    assert settings.full_text_configuration_english == "english"


def test_the_configurations_are_read_from_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FASTAPI_FULL_TEXT_CONFIGURATION_ARABIC", "simple")
    monkeypatch.setenv("FASTAPI_FULL_TEXT_CONFIGURATION_ENGLISH", "simple")

    settings = Settings(_env_file=None, debug=True)

    assert settings.full_text_configuration_arabic == "simple"
    assert settings.full_text_configuration_english == "simple"


@pytest.mark.parametrize(
    "name",
    [
        "",
        "Arabic",  # Postgres's names are lower case
        "arabic; DROP TABLE chunk",
        "pg_catalog.arabic",  # a schema-qualified name: not supported
    ],
)
def test_a_name_that_is_no_configuration_name_stops_the_process(name: str) -> None:
    with pytest.raises(ValidationError, match="full-text configuration"):
        Settings(_env_file=None, debug=True, full_text_configuration_arabic=name)
