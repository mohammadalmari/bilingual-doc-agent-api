"""
The extraction grade: whether the text read from a page is usable Arabic or
English (ADR 8).

Arabic PDFs go wrong in ways that still give text: words in visual order
(reversed), glyphs from fonts with no Unicode mapping (letters of other
scripts, or none), or a scan with no text at all. A wrong page silently
poisons search and citations, so a document with one failing page stays out
of the corpus; nothing here tries to repair it.

The grade is read from the page's own text and how much of it is covered by
images: a pure function, so that it can be run over candidate documents
before they are chosen.
"""

import re
from dataclasses import dataclass
from typing import Literal

from app.ingestion.text import is_arabic_letter, normalise

# `usable` and `empty` pass. An empty page has neither text nor a picture of
# text: a blank page, which a document may have and still be read whole.
type Grade = Literal["usable", "empty", "scanned", "unexpected_script", "reversed"]

# Strings, not grades: a page row holds its grade as text.
FAILING: frozenset[str] = frozenset({"scanned", "unexpected_script", "reversed"})

# Fewer letters than this is too little text to judge its script by, and on
# a page mostly covered by images, a scan (a page number, a stamp).
MIN_LETTERS = 20

# The share of the page's area images must cover for a page with almost no
# text to be taken as scanned rather than blank.
SCANNED_IMAGE_COVERAGE = 0.5

# The share of a page's letters that must be Arabic or ASCII Latin. Text
# from a font with no Unicode mapping comes out as accented Latin
# ("ÇáÚÑÈíÉ" is Arabic read as Latin-1), private-use characters or letters of
# unrelated scripts. A whole page of garbage is easy; the threshold is set by
# the harder case of a page where only one glyph has no mapping. MuPDF's
# own Arabic, set as HTML, comes out with the lam of every "ال" as "Ǆ" or "ǁ":
# 90% of the letters are right, and no word with the article can be found.
# An English page's few names with accents cost it well under 1%.
MIN_EXPECTED_SHARE = 0.97

# Common Arabic words, normalised, whose letters reversed are no common word.
# Reversed, they are the mark of text extracted in visual order. Words that
# read as another word backwards are left out: "ما" (ام), "كل" (لك), "مع"
# (عم), "لا" (ال), and "هذه", which is its own reverse.
COMMON_ARABIC_WORDS = frozenset(
    {"في", "من", "علي", "الي", "التي", "الذي", "عن", "ان", "هذا", "كان", "بين", "بعد"}
)
REVERSED_ARABIC_WORDS = frozenset(word[::-1] for word in COMMON_ARABIC_WORDS)

# How many reversed common words it takes, at least, and they must outnumber
# the same words the right way round. One or two could be a name.
MIN_REVERSED_WORDS = 3

# A run of Arabic letters, from hamza to ya: after normalising, every letter
# a common word is spelt with.
_ARABIC_WORD = re.compile(r"[ء-ي]+")


@dataclass(frozen=True)
class PageGrade:
    grade: Grade
    # Why, in words a maintainer reads in the ingestion report.
    reason: str

    @property
    def failing(self) -> bool:
        return self.grade in FAILING


def _is_expected(character: str) -> bool:
    return ("a" <= character <= "z") or ("A" <= character <= "Z") or is_arabic_letter(character)


def _counts_as_letter(character: str) -> bool:
    # Private-use characters and the replacement character are where a
    # letter should have been.
    return character.isalpha() or character == "�" or 0xE000 <= ord(character) <= 0xF8FF


def grade_page(text: str, image_coverage: float) -> PageGrade:
    """
    The grade of one page, from its text after NFKC and the share of its
    area covered by images (0 to 1).
    """
    letters = [character for character in text if _counts_as_letter(character)]
    if len(letters) < MIN_LETTERS:
        if image_coverage >= SCANNED_IMAGE_COVERAGE:
            return PageGrade(
                "scanned",
                f"images cover {image_coverage:.0%} of the page and it has "
                f"{len(letters)} letters of text",
            )
        if not letters:
            return PageGrade("empty", "no text")
        return PageGrade("usable", f"{len(letters)} letters, too few to judge")

    expected = sum(1 for character in letters if _is_expected(character))
    share = expected / len(letters)
    if share < MIN_EXPECTED_SHARE:
        return PageGrade(
            "unexpected_script",
            f"only {share:.0%} of its letters are Arabic or English",
        )

    words = _ARABIC_WORD.findall(normalise(text))
    forward = sum(1 for word in words if word in COMMON_ARABIC_WORDS)
    reversed_ = sum(1 for word in words if word in REVERSED_ARABIC_WORDS)
    if reversed_ >= MIN_REVERSED_WORDS and reversed_ > forward:
        return PageGrade(
            "reversed",
            f"{reversed_} common Arabic words appear reversed, {forward} the right way round",
        )
    return PageGrade("usable", f"{share:.0%} of its letters are Arabic or English")
