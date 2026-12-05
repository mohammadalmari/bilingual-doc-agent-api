"""
Questions about Arabic documents, over HTTP. The Arabic fixture PDFs are
ingested by the real stages, with a deterministic embedder and a scripted
chat model.

Covered here: an Arabic question cites the right page of an Arabic PDF,
Arabic-Indic digits in a question find the Western digits of the text, and
a document with failing pages never reaches the model or a citation.
"""

import pytest
from httpx import AsyncClient

from tests.answering.conftest import Say, ScriptedChatModel, shown_passages
from tests.conftest import MakeDocument
from tests.helpers import ARABIC_REPORT_TITLE, ask, named

pytestmark = pytest.mark.anyio

# Sentences a model could write from the Arabic report, with the phrase each
# rests on. The revenue is on physical page 4, which the document labels 3
# in Arabic-Indic digits; the electric buses on page 2, labelled 1.
REVENUE = Say("بلغت إيرادات الهيئة 41.6 مليون دينار.", citing=("41.6",))
BUSES = Say("شغلت الهيئة 315 حافلة كهربائية.", citing=("حافلة كهربائية",))


async def test_an_arabic_question_about_an_arabic_pdf_cites_the_right_page(
    client: AsyncClient, arabic_report: str, chat_model: ScriptedChatModel
) -> None:
    chat_model.script = [REVENUE]

    events = await ask(client, "كم بلغت إيرادات الهيئة في عام ٢٠٢١؟")

    [citation] = named(events, "citation")
    assert citation["document_id"] == arabic_report
    assert citation["document_title"] == {"en": None, "ar": ARABIC_REPORT_TITLE}
    assert citation["locator"] == {"type": "page", "page": 4, "page_label": "٣"}
    assert "41.6" in citation["snippet"]
    [final] = named(events, "final")
    assert final["refusal"] is False
    assert final["answer"] == REVENUE.text


async def test_arabic_indic_digits_in_a_question_find_the_page_that_writes_them_in_western_digits(
    client: AsyncClient,
    arabic_report: str,
    make_document: MakeDocument,
    chat_model: ScriptedChatModel,
) -> None:
    """
    The report writes 315 on page 2; the question writes it in Arabic-Indic
    digits, and its other words are stop words. Ten pages that the stand-in
    embedding model finds nearer, since they repeat those words, are more
    than a question is shown: only full-text search, matching the number,
    brings page 2 among them.
    """
    await make_document(
        "minutes",
        [f"ماذا عن الاجتماع رقم {n}؟ ماذا عن جدول الأعمال؟" for n in range(1, 11)],
    )
    chat_model.script = [BUSES]

    events = await ask(client, "ماذا عن ٣١٥؟")

    [citation] = named(events, "citation")
    assert citation["document_id"] == arabic_report
    assert citation["locator"]["page"] == 2
    assert "315" in citation["snippet"]


async def test_a_document_with_failing_pages_never_appears_in_what_the_model_is_shown(
    client: AsyncClient,
    arabic_report: str,
    broken_report: str,
    chat_model: ScriptedChatModel,
) -> None:
    """
    The broken report's first page reads well and is the only page of any
    fixture about the port. Its other pages fail, so none of it is searched.
    """
    chat_model.script = [BUSES]

    events = await ask(client, "كم سفينة استقبل الميناء خلال العام؟")

    [prompt] = chat_model.prompts
    shown = [text for _, text in shown_passages(prompt)]
    assert shown != []
    assert not any("الميناء" in text for text in shown)
    assert all(citation["document_id"] == arabic_report for citation in named(events, "citation"))
