"""
Unit tests for the language a follow-up is answered in. No app, no
database, no model.
"""

import pytest

from app.agent.rewrite import PastTurn, follow_up_language

ARABIC = PastTurn(question="كم بلغت إيرادات الهيئة؟", answer="بلغت 41.6 مليون دينار.")
ENGLISH = PastTurn(question="How much was the revenue?", answer="58.3 million dinars.")


@pytest.mark.parametrize(
    ("follow_up", "before", "language"),
    [
        # Its own words decide, whatever the conversation was in.
        ("And in 2022?", ARABIC, "en"),
        ("وفي عام 2022؟", ENGLISH, "ar"),
        ("And in 2022?", ENGLISH, "en"),
        ("وفي عام ٢٠٢٢؟", ARABIC, "ar"),
        # No words to read: the question before it decides.
        ("2022؟", ARABIC, "ar"),
        ("٢٠٢٢?", ENGLISH, "en"),
        ("2022?", ARABIC, "ar"),
    ],
)
def test_a_follow_up_is_answered_in_its_own_language_or_else_that_of_the_question_before(
    follow_up: str, before: PastTurn, language: str
) -> None:
    assert follow_up_language(follow_up, [ENGLISH if before is ARABIC else ARABIC, before]) == (
        language
    )
