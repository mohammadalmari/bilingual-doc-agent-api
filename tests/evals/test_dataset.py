"""
Unit tests for the eval dataset: the committed file, and the rules every
item is held to. No app, no database.
"""

from collections import Counter
from pathlib import Path

import pytest

from app.evals.dataset import DatasetError, load_dataset
from app.ingestion.manifest import load_manifest
from tests.evals.conftest import item
from tests.ingestion.sources import DOCUMENT, write_manifest

ENGLISH = "How much pipeline did the authority replace?"
ARABIC = "كم بلغت إيرادات الهيئة؟"
SOURCE = [[("water", 3)]]


def _load(tmp_path: Path, *items: str) -> None:
    manifest = load_manifest(write_manifest(tmp_path, [{**DOCUMENT, "id": "water"}]))
    dataset = tmp_path / "dataset.toml"
    dataset.write_text("\n".join(items), encoding="utf-8")
    load_dataset(manifest, dataset)


# --- the committed dataset ---


def test_the_committed_dataset_covers_arabic_english_cross_language_and_refusal() -> None:
    dataset = load_dataset(load_manifest())

    kinds = Counter(
        "refusal" if entry.refusal else "cross-language" if entry.cross_language else entry.language
        for entry in dataset.item
    )
    follow_ups = [entry for entry in dataset.item if entry.follow_up]
    assert 15 <= len(dataset.item) - len(follow_ups) <= 20
    # "Five or so" two-turn items, in both languages.
    assert 4 <= len(follow_ups) <= 8
    assert {entry.language for entry in follow_ups} == {"ar", "en"}
    assert set(kinds) == {"ar", "en", "cross-language", "refusal"}
    for entry in dataset.item:
        if entry.refusal:
            assert entry.expected_sources == []
        else:
            assert entry.expected_sources


def test_an_arabic_and_an_english_item_with_their_sources_are_read(tmp_path: Path) -> None:
    _load(
        tmp_path,
        item("english", ENGLISH, SOURCE),
        # Any of the two places counts for the one source: two editions.
        item("arabic", ARABIC, [[("water", 3), ("water", 4)]], language="ar"),
        item("refusal", ENGLISH + " In 1999?", type_="refusal"),
    )


# --- what is refused ---


@pytest.mark.parametrize(
    ("items", "says"),
    [
        ([item("a", ENGLISH, SOURCE, type_="refusal")], "a refusal item has no expected sources"),
        ([item("a", ENGLISH)], "needs expected sources"),
        # Labelled English, asked in Arabic: the answer would be scored
        # against the wrong language.
        ([item("a", ARABIC, SOURCE)], "reads as 'ar', not 'en'"),
        ([item("a", ENGLISH, SOURCE, language="ar")], "reads as 'en', not 'ar'"),
        ([item("a", ENGLISH, SOURCE), item("a", ENGLISH, SOURCE)], "used twice"),
        ([item("a", ENGLISH, [[("elsewhere", 1)]])], "not in the sources manifest"),
        ([item("a", ENGLISH, [[("water", 0)]])], "greater than or equal to 1"),
        ([item("a", ENGLISH, SOURCE, type_="guess")], "type"),
        # A follow-up to no question.
        ([item("a", ENGLISH, SOURCE, previous="")], "at least 1 character"),
        ([], "item"),
    ],
)
def test_a_dataset_that_does_not_check_out_is_refused(
    tmp_path: Path, items: list[str], says: str
) -> None:
    with pytest.raises(DatasetError, match=says):
        _load(tmp_path, *items)


def test_a_missing_dataset_says_where_it_looked(tmp_path: Path) -> None:
    manifest = load_manifest(write_manifest(tmp_path, [DOCUMENT]))

    with pytest.raises(DatasetError, match="no eval dataset at"):
        load_dataset(manifest, tmp_path / "nowhere.toml")
