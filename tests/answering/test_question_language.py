"""
Unit tests for the language a question is asked in, which the refusal is
worded in. A pure function: no app, no database.
"""

import pytest

from app.answering.refusal import question_language


@pytest.mark.parametrize(
    "question",
    [
        "ما هي عاصمة فرنسا؟",
        "كم كيلومتراً من الأنابيب استبدلت الهيئة في عام ٢٠٢٣؟",  # Arabic-Indic digits
        "كَمْ بَلَغَتِ الإِيرَادَاتُ؟",  # fully vocalised
        "ما هو الـ GDP في تقرير ٢٠٢٣؟",  # an English acronym inside
        "ﻣﺎ ﻫﻲ ﺍﻹﻳﺮﺍﺩﺍﺕ؟",  # presentation forms, as some PDFs extract
        # A long English title inside: more Latin letters, fewer words.
        "كم بلغت إيرادات الهيئة حسب تقرير Infrastructure Development Programme؟",
    ],
)
def test_a_question_mostly_in_arabic_letters_is_arabic(question: str) -> None:
    assert question_language(question) == "ar"


@pytest.mark.parametrize(
    "question",
    [
        "What is the capital of France?",
        "What did the Ministry of Finance (وزارة المالية) report in 2023?",  # an Arabic name inside
        # A long Arabic name inside: more Arabic letters, fewer words.
        "What does the report say about وزارة الموارد البشرية والتنمية الاجتماعية?",
        "2023?",  # no letters at all
        "",
        "Quelle est la capitale de la France ?",  # neither language: English
    ],
)
def test_any_other_question_is_english(question: str) -> None:
    assert question_language(question) == "en"
