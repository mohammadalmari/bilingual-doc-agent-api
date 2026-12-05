"""
Unit tests for the snippet a citation previews its passage with. No app, no
database.
"""

import pytest

from app.answering.service import SNIPPET_CHARACTERS, snippet

ENGLISH = "The authority replaced forty-two kilometres of pipeline during the year. " * 5
ARABIC = "استبدلت الهيئة اثنين وأربعين كيلومتراً من الأنابيب خلال العام. " * 5


@pytest.mark.parametrize("text", ["Leakage fell.", "انخفض التسرب.", "a" * SNIPPET_CHARACTERS])
def test_a_passage_short_enough_is_its_own_snippet(text: str) -> None:
    assert snippet(text) == text


@pytest.mark.parametrize("text", [ENGLISH, ARABIC])
def test_a_long_passage_is_cut_after_a_whole_word_and_marked_as_cut(text: str) -> None:
    cut = snippet(text)

    assert cut.endswith("…")
    assert len(cut) <= SNIPPET_CHARACTERS + 1
    kept = cut.removesuffix("…")
    assert text.startswith(kept)
    # What follows the kept part in the passage is the gap between two words.
    assert text[len(kept)].isspace()
    assert not kept[-1].isspace()


def test_a_long_passage_with_no_spaces_is_cut_by_length() -> None:
    assert snippet("0123456789" * 30) == ("0123456789" * 30)[:SNIPPET_CHARACTERS] + "…"
