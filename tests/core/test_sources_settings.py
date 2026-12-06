"""
Unit tests for the sources settings: the mirror the download step may read
from, and what it refuses. No app, no database.
"""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.core.settings import Settings


def test_there_is_no_mirror_unless_one_is_set() -> None:
    assert Settings(_env_file=None, debug=True).sources_mirror is None


@pytest.mark.parametrize(
    "mirror",
    ["https://mirror.example.org/corpus", "/srv/mirror/corpus", "mirror/corpus"],
)
def test_a_mirror_is_read_from_the_environment_as_an_https_address_or_a_folder(
    monkeypatch: pytest.MonkeyPatch, mirror: str
) -> None:
    monkeypatch.setenv("FASTAPI_SOURCES_MIRROR", mirror)
    monkeypatch.setenv("FASTAPI_SOURCES_DIR", "/srv/raw")

    settings = Settings(_env_file=None, debug=True)

    assert settings.sources_mirror == mirror
    assert settings.sources_dir == Path("/srv/raw")


@pytest.mark.parametrize(
    "mirror",
    [
        "http://mirror.example.org/corpus",  # a copy sent unencrypted can be swapped
        "ftp://mirror.example.org/corpus",
        "file:///srv/mirror",  # a folder is written as a path
    ],
)
def test_a_mirror_at_any_other_kind_of_address_stops_the_process(mirror: str) -> None:
    with pytest.raises(ValidationError, match="https:// address or a folder"):
        Settings(_env_file=None, debug=True, sources_mirror=mirror)
