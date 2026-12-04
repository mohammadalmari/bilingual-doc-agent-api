"""
Unit tests for cutting a page's text into chunks and finding its headings.
No app, no database.

Where exactly a cut falls is not asserted. What is: nothing but whitespace
is lost, no span is over the limit, and a cut is made at the best boundary
the text offers.
"""

import pytest

from app.ingestion.chunk import MAX_CHUNK_CHARACTERS, find_headings, split_page

ENGLISH_SENTENCE = "The authority replaced forty-two kilometres of pipeline during the year."
ARABIC_SENTENCE = "استبدلت الهيئة اثنين وأربعين كيلومتراً من الأنابيب خلال العام."
ARABIC_QUESTION = "كم كيلومتراً من الأنابيب استبدلت الهيئة خلال العام؟"


def _paragraph(sentence: str, characters: int) -> str:
    """The sentence repeated until the paragraph is at least this long."""
    repeats = characters // (len(sentence) + 1) + 1
    return " ".join([sentence] * repeats)


def _texts(text: str) -> list[str]:
    return [text[span.start : span.end] for span in split_page(text)]


# --- split_page ---


@pytest.mark.parametrize("text", ["", " \n\n \t "])
def test_a_page_with_no_text_has_no_chunks(text: str) -> None:
    assert split_page(text) == []


@pytest.mark.parametrize("sentence", [ENGLISH_SENTENCE, ARABIC_SENTENCE])
def test_a_short_page_is_one_chunk_without_the_whitespace_around_it(sentence: str) -> None:
    assert _texts(f"\n\n{sentence}\n") == [sentence]


@pytest.mark.parametrize("sentence", [ENGLISH_SENTENCE, ARABIC_SENTENCE])
def test_paragraphs_are_kept_whole_and_packed_together_while_they_fit(sentence: str) -> None:
    paragraphs = [_paragraph(sentence, 700) for _ in range(5)]

    chunks = _texts("\n\n".join(paragraphs))

    assert 1 < len(chunks) < len(paragraphs)
    assert all(len(chunk) <= MAX_CHUNK_CHARACTERS for chunk in chunks)
    # Each chunk is some whole paragraphs, and together they are all of them.
    assert [part for chunk in chunks for part in chunk.split("\n\n")] == paragraphs


@pytest.mark.parametrize(
    "sentence",
    [
        ENGLISH_SENTENCE,
        ARABIC_SENTENCE,
        ARABIC_QUESTION,  # ends in the Arabic question mark, not a full stop
    ],
)
def test_a_paragraph_longer_than_a_chunk_is_cut_between_sentences(sentence: str) -> None:
    paragraph = _paragraph(sentence, MAX_CHUNK_CHARACTERS * 2)

    chunks = _texts(paragraph)

    assert len(chunks) > 1
    assert all(len(chunk) <= MAX_CHUNK_CHARACTERS for chunk in chunks)
    assert all(chunk.endswith(sentence) and chunk.startswith(sentence) for chunk in chunks)
    assert " ".join(chunks) == paragraph


@pytest.mark.parametrize("word", ["pipeline", "الأنابيب"])
def test_a_sentence_longer_than_a_chunk_is_cut_between_words(word: str) -> None:
    sentence = " ".join([word] * (MAX_CHUNK_CHARACTERS // 4))

    chunks = _texts(sentence)

    assert len(chunks) > 1
    assert all(len(chunk) <= MAX_CHUNK_CHARACTERS for chunk in chunks)
    assert all(set(chunk.split(" ")) == {word} for chunk in chunks)
    assert " ".join(chunks) == sentence


def test_text_with_nowhere_to_cut_is_cut_by_length_and_none_of_it_is_lost() -> None:
    unbroken = "0123456789" * (MAX_CHUNK_CHARACTERS // 4)

    chunks = _texts(unbroken)

    assert len(chunks) > 1
    assert all(len(chunk) <= MAX_CHUNK_CHARACTERS for chunk in chunks)
    assert "".join(chunks) == unbroken


def test_spans_are_in_order_and_skip_only_whitespace_in_text_of_both_languages() -> None:
    text = "\n\n".join(
        [
            "Network maintenance",
            _paragraph(ENGLISH_SENTENCE, 900),
            "صيانة الشبكة",
            _paragraph(ARABIC_SENTENCE, MAX_CHUNK_CHARACTERS + 300),
            # Arabic with its vowel marks and Arabic-Indic digits, beside Latin.
            "بَلَغَتِ الإيراداتُ ٥٨ مليون دينار (58.3 million dinars) في عام ٢٠٢٣.",
        ]
    )

    spans = split_page(text)

    position = 0
    for span in spans:
        assert text[position : span.start].strip() == ""
        assert span.start < span.end
        position = span.end
    assert text[position:].strip() == ""


# --- find_headings ---


def test_short_paragraphs_that_do_not_end_like_sentences_are_headings() -> None:
    text = "\n\n".join(
        [
            "Network maintenance",
            _paragraph(ENGLISH_SENTENCE, 200),
            "صيانة الشبكة",
            _paragraph(ARABIC_SENTENCE, 200),
        ]
    )

    headings = find_headings(text)

    assert [heading for _, heading in headings] == ["Network maintenance", "صيانة الشبكة"]
    assert all(text[offset:].startswith(heading) for offset, heading in headings)


@pytest.mark.parametrize(
    "paragraph",
    [
        "Leakage fell.",  # short, but a sentence
        "هل انخفض التسرب؟",  # a question, with the Arabic question mark
        "The figures are as follows:",  # introduces what comes next
        "أولاً،",  # ends in the Arabic comma
        "A long title " * 10,  # too long to be a heading
    ],
)
def test_a_sentence_or_a_long_paragraph_is_not_a_heading(paragraph: str) -> None:
    assert find_headings(f"{paragraph}\n\n{ENGLISH_SENTENCE}") == []
