"""
How full-text search reads text: the Postgres configuration each language's
words are parsed under.

The chunk stage indexes chunks under these, and retrieval parses a question
under the same ones. A change takes effect for chunks only when the chunk
stage runs again; until then questions are parsed one way and chunks were
indexed another.
"""

import re

from pydantic import field_validator

from .environment import EnvironmentSettings

# A configuration's name as Postgres lists it in pg_ts_config. Anything else
# is a mistake: the name is bound as a value, never written into SQL, so this
# is for the error message, not for safety.
_CONFIGURATION_NAME = re.compile(r"[a-z_][a-z0-9_]*")


class SearchSettings(EnvironmentSettings):
    """The full-text configurations, one per script."""

    # Postgres's built-in Arabic configuration stems and keeps every word:
    # it has no stop-word list. `simple` neither stems nor drops words, and
    # is the one to compare it with.
    full_text_configuration_arabic: str = "arabic"

    # For every word not in Arabic script: English, and Latin names in
    # Arabic text.
    full_text_configuration_english: str = "english"

    @field_validator("full_text_configuration_arabic", "full_text_configuration_english")
    @classmethod
    def _check_name(cls, value: str) -> str:
        if not _CONFIGURATION_NAME.fullmatch(value):
            raise ValueError(
                f"{value!r} is not the name of a Postgres full-text configuration, "
                "such as arabic, english or simple"
            )
        return value
