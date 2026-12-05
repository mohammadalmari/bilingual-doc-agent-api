"""
The refusal: what a question gets when the corpus does not contain its
answer, worded in the language the question was asked in.

The language is read from the question's letters, not by a model: the first
refusal layer must not call one.
"""

import unicodedata
from typing import Literal

from app.answering.events import FinalEvent, Usage

type Language = Literal["ar", "en"]

REFUSALS: dict[Language, str] = {
    "ar": "لا تحتوي الوثائق على إجابة عن هذا السؤال.",
    "en": "The documents do not contain an answer to this question.",
}


def question_language(question: str) -> Language:
    """
    Arabic when the question has more Arabic words than words in any other
    script, English otherwise.

    Words, not letters: a question quotes names and titles in the other
    script, and a ministry's Arabic name inside an English question can
    have more letters than the question's own words.
    """
    arabic = other = 0
    in_word = False
    for character in question:
        # A vowel mark belongs to the word it is on; it does not end it.
        if unicodedata.category(character).startswith("M"):
            continue
        if not character.isalpha():
            in_word = False
            continue
        if in_word:
            continue
        in_word = True
        # A word's script is its first letter's. Every Arabic letter's name
        # starts so, in each of Unicode's Arabic blocks, presentation forms
        # included.
        if unicodedata.name(character, "").startswith("ARABIC"):
            arabic += 1
        else:
            other += 1
    return "ar" if arabic > other else "en"


def refusal(question: str, usage: Usage | None = None) -> FinalEvent:
    """The `final` event of a question the documents do not answer."""
    return FinalEvent(
        refusal=True,
        answer=REFUSALS[question_language(question)],
        sentences=[],
        citations=[],
        usage=usage,
    )
