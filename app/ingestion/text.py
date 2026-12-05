"""
Text as search sees it: the normalised copy of Arabic and English text, the
script of each word, and the language of a chunk.

Ingestion and retrieval both use these, and must: a question finds a chunk
only if both were normalised and split the same way.
"""

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal

from app.core.settings.search import SearchSettings

type ChunkLanguage = Literal["ar", "en", "mixed"]

# Vowel marks and Quranic annotation signs. A word means the same with or
# without them, and most text is written without. Written as code points:
# the marks on their own do not print.
_DIACRITICS = re.compile(
    "[\u0610-\u061a\u064b-\u065f\u0670\u06d6-\u06dc\u06df-\u06e8\u06ea-\u06ed]"
)
_TATWEEL = "\u0640"
_ALEF = "\u0627"
_YA = "\u064a"

_UNIFIED = str.maketrans(
    {
        # Alef with madda, with hamza above or below, wasla, and the two
        # with wavy hamza: one alef.
        **dict.fromkeys(["\u0622", "\u0623", "\u0625", "\u0671", "\u0672", "\u0673"], _ALEF),
        # Alef maqsura is written for a final ya often enough to be one.
        "\u0649": _YA,
        # Arabic-Indic and extended Arabic-Indic (Persian) digits, and the
        # Arabic decimal and thousands separators: 58.3 written in Arabic
        # digits is 58.3.
        **{chr(0x0660 + digit): str(digit) for digit in range(10)},
        **{chr(0x06F0 + digit): str(digit) for digit in range(10)},
        "\u066b": ".",
        "\u066c": ",",
    }
)


def normalise(text: str) -> str:
    """
    The copy of a text that search reads: NFKC, then diacritics and tatweel
    removed, alef forms unified, alef maqsura as ya, and Western digits.

    Every change maps one character to at most one, so an Arabic word and
    its normalised form are the same word with fewer marks.
    """
    text = unicodedata.normalize("NFKC", text)
    text = _DIACRITICS.sub("", text).replace(_TATWEEL, "")
    return text.translate(_UNIFIED)


def is_arabic_letter(character: str) -> bool:
    """A letter of the Arabic script, in any of Unicode's Arabic blocks."""
    # Every Arabic letter's name starts so, presentation forms included.
    return character.isalpha() and unicodedata.name(character, "").startswith("ARABIC")


def word_scripts(text: str) -> tuple[int, int]:
    """
    How many words of a text are Arabic, and how many are in another script.

    A word is a run of letters, and its script is its first letter's. Vowel
    marks belong to the word they are on. Digits are no word.
    """
    arabic = other = 0
    in_word = False
    for character in text:
        if unicodedata.category(character).startswith("M"):
            continue
        if not character.isalpha():
            in_word = False
            continue
        if in_word:
            continue
        in_word = True
        if is_arabic_letter(character):
            arabic += 1
        else:
            other += 1
    return arabic, other


# The share of its words the smaller script needs for a chunk to be mixed.
MIXED_SHARE = 0.2


def chunk_language(text: str) -> ChunkLanguage:
    """
    Arabic or English when nearly every word is in that script, mixed when
    each has at least a fifth of them. A chunk with no words at all, a run
    of figures, is English: neither language's search reads digits
    differently.
    """
    arabic, other = word_scripts(text)
    words = arabic + other
    if words == 0:
        return "en"
    if other / words < MIXED_SHARE:
        return "ar"
    if arabic / words < MIXED_SHARE:
        return "en"
    return "mixed"


def split_scripts(text: str) -> tuple[str, str]:
    """
    A text as two texts of the same length: its Arabic letters and the
    marks on them, and everything else. Each has spaces where the other's
    characters were, so no word of one is joined to a word of the other.

    Each is then parsed under its own language's full-text configuration:
    an Arabic stemmer has nothing to say about English words, nor an
    English one about Arabic, and each would keep the other's stop words.
    """
    arabic: list[str] = []
    other: list[str] = []
    previous_arabic = False
    for character in text:
        if unicodedata.category(character).startswith("M"):
            # A mark goes with the letter before it.
            is_arabic = previous_arabic
        else:
            is_arabic = is_arabic_letter(character)
            previous_arabic = is_arabic
        arabic.append(character if is_arabic else " ")
        other.append(" " if is_arabic else character)
    return "".join(arabic), "".join(other)


@dataclass(frozen=True)
class FullTextConfigurations:
    """
    The Postgres full-text configurations the two parts of a text are parsed
    under (see `split_scripts`). The settings choose them; chunks and
    questions must be parsed under the same ones.
    """

    arabic: str
    english: str

    @classmethod
    def from_settings(cls, settings: SearchSettings) -> FullTextConfigurations:
        return cls(
            arabic=settings.full_text_configuration_arabic,
            english=settings.full_text_configuration_english,
        )
