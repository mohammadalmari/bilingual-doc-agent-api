"""
Unit tests for text as search sees it: the normalised copy, the language of
a chunk, and a text split by script. No app, no database.
"""

import unicodedata

import pytest

from app.ingestion.text import chunk_language, normalise, split_scripts

# --- normalise ---


@pytest.mark.parametrize(
    ("text", "normalised"),
    [
        # Vowel marks: fatha, damma, kasra, sukun, shadda, tanween.
        ("شَغَّلَتِ الْهَيْئَةُ", "شغلت الهيئة"),
        ("كيلومتراً", "كيلومترا"),
        # The superscript alef, as in the vocalised spelling of هذا.
        ("هٰذا", "هذا"),
        # Tatweel, which only stretches a word on the page.
        ("الهـــيئة", "الهيئة"),
        # Alef with hamza above, below, with madda, and wasla: one alef.
        ("أحمد إدارة آخر ٱلكتاب", "احمد ادارة اخر الكتاب"),
        # Alef maqsura as ya.
        ("على مستوى", "علي مستوي"),
        # Arabic-Indic digits, Persian digits and the Arabic decimal separator.
        ("٢٠٢٣ ۱۴۰۲ ٥٨\u066b٣", "2023 1402 58.3"),
        # Western digits stay as they are.
        ("315 حافلة", "315 حافلة"),
        # English is untouched, case included.
        ("Revenue was 58.3 Million", "Revenue was 58.3 Million"),
    ],
)
def test_the_normalised_copy_drops_marks_and_unifies_letter_and_digit_forms(
    text: str, normalised: str
) -> None:
    assert normalise(text) == normalised


@pytest.mark.parametrize(
    ("text", "normalised"),
    [
        # Arabic as presentation forms, one code point per shape, as PDFs
        # often give it: the letters themselves.
        ("ﺍﻟﻬﻴﺌﺔ", "الهيئة"),
        # The lam-alef ligature, one code point for two letters.
        ("ﻻ", "لا"),
        # Alef and a separate hamza mark compose under NFKC, then unify.
        ("أحمد", "احمد"),
        # A no-break space is a space, and the "fi" ligature two letters.
        ("58.3\u00a0million ﬁgures", "58.3 million figures"),
    ],
)
def test_the_normalised_copy_is_made_from_the_text_after_nfkc(text: str, normalised: str) -> None:
    assert normalise(text) == normalised


@pytest.mark.parametrize("text", ["شَغَّلَتِ ٢٠٢٣", "Revenue 58.3", "ﺍﻟﻬﻴﺌﺔ أحمد"])
def test_normalising_twice_changes_nothing_more(text: str) -> None:
    assert normalise(normalise(text)) == normalise(text)


# --- chunk_language ---


@pytest.mark.parametrize(
    ("text", "language"),
    [
        ("استبدلت الهيئة ٤٢ كيلومتراً من الأنابيب.", "ar"),
        ("The authority replaced 42 kilometres of pipeline.", "en"),
        # One Latin name among many Arabic words is still Arabic.
        ("قدمت شركة Siemens العرض الفائز بعد مراجعة طويلة من اللجنة المختصة.", "ar"),
        # And an Arabic name in English text still English.
        ("The ministry, وزارة, published the circular after a long review by the board.", "en"),
        # A fifth or more of each script: mixed.
        ("بلغت الإيرادات Revenue was 58.3 million dinars في عام 2023.", "mixed"),
        # Vowel marks do not split an Arabic word into several.
        ("شَغَّلَتِ الْهَيْئَةُ الحافلات and buses", "mixed"),
        # Only figures: no words to tell the language by.
        ("2023 ٢٠٢٣ 58.3", "en"),
    ],
)
def test_a_chunk_is_arabic_english_or_mixed_by_the_script_of_its_words(
    text: str, language: str
) -> None:
    assert chunk_language(text) == language


# --- split_scripts ---


def test_a_text_splits_into_its_arabic_words_and_the_rest_without_joining_any() -> None:
    # The number against the last letter of a word, as PyMuPDF can read it.
    text = "شَغَّلَتِ الهيئة" + "315 حافلةً (buses) in 2021."

    arabic, other = split_scripts(text)

    assert len(arabic) == len(other) == len(text)
    assert arabic.split() == ["شَغَّلَتِ", "الهيئة", "حافلةً"]
    assert other.split() == ["315", "(buses)", "in", "2021."]


def test_the_vowel_marks_of_an_arabic_word_stay_with_it() -> None:
    arabic, other = split_scripts("حافلةً")

    assert arabic == "حافلةً"
    assert not any(unicodedata.category(character).startswith("M") for character in other)
