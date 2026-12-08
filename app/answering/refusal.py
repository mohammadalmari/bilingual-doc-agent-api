"""
The refusal: what a question gets when the corpus does not contain its
answer, worded in the language the question was asked in.

The language is read from the question's letters, not by a model: the first
refusal layer must not call one.
"""

from typing import Literal

from app.answering.events import FinalEvent, Usage
from app.ingestion.text import word_scripts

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
    arabic, other = word_scripts(question)
    return "ar" if arabic > other else "en"


def refusal(language: Language, usage: Usage | None = None) -> FinalEvent:
    """
    The `final` event of a question the documents do not answer, in the
    language of the question (`question_language`, or for a follow-up
    `follow_up_language`).
    """
    return FinalEvent(
        refusal=True,
        answer=REFUSALS[language],
        sentences=[],
        citations=[],
        usage=usage,
    )
