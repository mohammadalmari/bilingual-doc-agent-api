"""
Unit tests for the extraction grade of a page, from its text and how much of
it images cover. No app, no database.

What a page with real PDF damage grades as is tested on the broken fixture
PDF in `test_stages.py`; here each way of failing is tested on its own.
"""

import pytest

from app.ingestion.grade import grade_page

ARABIC = (
    "استبدلت الهيئة اثنين وأربعين كيلومتراً من الأنابيب في عام ٢٠٢٣، وهي التي كانت "
    "على وشك الانهيار بعد سنوات من الإهمال."
)
ENGLISH = "The authority replaced forty-two kilometres of pipeline in 2023, most of it cast iron."


def _reversed_words(text: str) -> str:
    """Every word spelt backwards, as text read in visual order comes out."""
    return " ".join(word[::-1] for word in text.split())


@pytest.mark.parametrize(
    "text",
    [
        ARABIC,
        ENGLISH,
        # Both languages on one page.
        f"{ARABIC}\n\n{ENGLISH}",
        # A few accented names do not make English text garbage.
        f"{ENGLISH} The consultants were from São Paulo and Zürich. {ENGLISH}",
        # Persian letters are Arabic script.
        f"{ARABIC} گزارش",
        # A logo or a photo beside enough text.
        ARABIC * 3,
    ],
)
def test_a_page_of_arabic_or_english_text_is_usable(text: str) -> None:
    assert grade_page(text, image_coverage=0.0).grade == "usable"
    assert not grade_page(text, image_coverage=0.0).failing


def test_a_page_of_text_with_a_picture_on_it_is_usable() -> None:
    assert grade_page(ARABIC, image_coverage=0.6).grade == "usable"


@pytest.mark.parametrize("text", ["", " \n\n ", "٣٤", "12"])
def test_a_page_with_no_letters_and_no_picture_is_empty_and_does_not_fail(text: str) -> None:
    grade = grade_page(text, image_coverage=0.0)

    assert grade.grade == "empty"
    assert not grade.failing


def test_a_page_with_a_few_words_is_too_short_to_judge_and_does_not_fail() -> None:
    grade = grade_page("ملحق ١٢", image_coverage=0.0)

    assert grade.grade == "usable"


@pytest.mark.parametrize(
    "text",
    [
        "",
        "٣٤",  # only the page label is text
        "مختوم",  # a stamp
    ],
)
def test_a_page_covered_by_a_picture_with_almost_no_text_is_scanned(text: str) -> None:
    grade = grade_page(text, image_coverage=0.95)

    assert grade.grade == "scanned"
    assert grade.failing


@pytest.mark.parametrize(
    "text",
    [
        # Arabic from a font with no Unicode mapping, read as Latin-1.
        "ÇáÊÞÑíÑ ÇáÓäæí ááåíÆÉ ÇáÚÇãÉ ááãíÇå æÇáßåÑÈÇÁ ÝÜí ÚÇã",
        # Private-use code points where the letters should be.
        " " * 10,
        # Mostly right, but the lam of every article lost to a glyph with
        # no mapping, as MuPDF's own shaped Arabic reads back.
        "اǄحاويات في اǄميناء ارتفعت إǄى مǁيون حاوية، وهي اǄتي كانت عǁى وشك اǄتوقف "
        "في اǄعام اǄذي سبقه بعد اǄتوسعة.",
    ],
)
def test_a_page_whose_letters_are_mostly_not_arabic_or_english_fails(text: str) -> None:
    grade = grade_page(text, image_coverage=0.0)

    assert grade.grade == "unexpected_script"
    assert grade.failing


def test_a_page_of_arabic_words_spelt_backwards_is_reversed() -> None:
    grade = grade_page(_reversed_words(ARABIC), image_coverage=0.0)

    assert grade.grade == "reversed"
    assert grade.failing


def test_a_reversed_page_is_recognised_whatever_its_vowel_marks_and_letter_forms() -> None:
    """The common words are looked for in the normalised text."""
    text = _reversed_words("وقف عَلَى الباب في الصباح ثم ذهب إلى السوق ومنها إلى البيت بعد الظهر.")

    assert grade_page(text, image_coverage=0.0).grade == "reversed"


def test_two_words_that_read_as_reversed_common_words_do_not_fail_a_page() -> None:
    """ "نم" and "يف" reversed are "من" and "في"; a page may still have one or two."""
    text = f"{ARABIC} نم يف"

    assert grade_page(text, image_coverage=0.0).grade == "usable"


def test_a_failing_grade_says_why_in_numbers() -> None:
    grade = grade_page(_reversed_words(ARABIC), image_coverage=0.0)

    assert "reversed" in grade.reason
    assert any(character.isdigit() for character in grade.reason)
