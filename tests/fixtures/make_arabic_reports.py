"""
Writes the two Arabic fixture PDFs beside this file.

    uv run python -m tests.fixtures.make_arabic_reports

The PDFs are committed; this is how they were made, and how to change them.
The organisations and every figure in them are invented.

`arabic-report.pdf`, a report that extracts well. What the tests rely on:

- Physical page 1 has no label; pages 2-4 are labelled 1 to 3 in
  Arabic-Indic digits (`LABELS`).
- Each fact is on one page only, so a citation's page can be checked.
- Page 2 writes 315 in Western digits; page 3 writes 127 in Arabic-Indic.
- Some words carry vowel marks, and some are spelt with hamza on the alef.

The text is set unshaped, letter by letter, so that it reads back as it was
written: each letter is drawn in its isolated form (the page looks
unjoined), and PyMuPDF reads the letters back as presentation forms, which
NFKC turns into letters again.

PyMuPDF reads a line with Western digits in it as runs in the wrong order
(the Arabic before the number comes after it), and a number with
punctuation against it comes back reversed. So no number here touches
punctuation, and `write` checks that every phrase the tests use reads back
whole.

`broken-arabic-report.pdf`, a report that does not, as Arabic PDFs often do
not:

- Page 1 reads back well, and is the only page that mentions the port.
- Page 2 is set the way MuPDF sets Arabic from HTML, shaped and joined. Read
  back, the lam of the article has no Unicode mapping: "ال" comes out as a
  Latin letter.
- Page 3 is set left to right in the order the text is written, as if it
  were the order on the page. Read back, every word is reversed.
- Page 4 is a picture of a page with no text: a scan.
"""

import unicodedata
from pathlib import Path

import pymupdf

FOLDER = Path(__file__).parent
ARABIC_REPORT = FOLDER / "arabic-report.pdf"
BROKEN_REPORT = FOLDER / "broken-arabic-report.pdf"

# The labels of physical pages 2 to 4: the Arabic-Indic digits one to three.
LABELS = [chr(0x0661), chr(0x0662), chr(0x0663)]

ARABIC_TITLE = "هيئة النقل المثالية: التقرير السنوي لعام 2021"
BROKEN_TITLE = "ميناء المدينة المثالية: التقرير السنوي لعام 2021"

# One list per page; one string per paragraph. A short paragraph with no
# full stop is a heading.
ARABIC_PAGES: list[list[str]] = [
    [
        ARABIC_TITLE,
        "تقرير خيالي كُتب ليكون ملفاً لاختبارات آلية. لا وجود لهيئة النقل المثالية، "
        "وليس في هذا التقرير رقم حقيقي واحد.",
    ],
    [
        "الحافلات",
        "شغّلت الهيئة 315 حافلة كهربائية على الخطوط الرئيسية في المدينة، ونقلت هذه "
        "الحافلات ثمانية عشر مليون راكب خلال العام.",
        "وأنشأت إدارة الصيانة أربع ورش جديدة في الأحياء الشرقية.",
    ],
    [
        "السلامة",
        "انخفض عدد الحوادث إلى ١٢٧ حادثاً، أي أقل من العام السابق بنحو الخُمس.",
        "وتلقّى جميع السائقين تدريباً على القيادة الآمنة في مركز التدريب الجديد.",
    ],
    [
        "المالية",
        "بلغت إيرادات الهيئة 41.6 مليون دينار في عام 2021 وجاء معظمها من بيع التذاكر.",
        "وبلغت المصروفات التشغيلية 37.2 مليون دينار.",
    ],
]

BROKEN_GOOD_PAGE = [
    "الميناء",
    "استقبل الميناء 2400 سفينة تجارية خلال العام، وهو رقم قياسي في تاريخ الميناء.",
]

# Read back from the Arabic report, each on its own page: (page, phrase).
PHRASES = [
    (2, "315"),
    (2, "حافلة كهربائية"),
    (2, "إدارة الصيانة"),
    (3, "١٢٧"),
    (3, "وتلقّى جميع السائقين"),
    (4, "41.6"),
    (4, "مليون دينار"),
    (4, "2021"),
]

BROKEN_SHAPED_PAGE = (
    "ارتفعت حركة الحاويات في الميناء إلى مليون حاوية، وهي التي كانت على وشك التوقف "
    "في العام الذي سبقه، من دون أن يتأثر العمل بين الأرصفة بعد التوسعة. وقد جاء هذا "
    "في وقت كان فيه الطلب على النقل البحري في ازدياد."
)

BROKEN_REVERSED_PAGE = (
    "وفي هذا العام بلغ عدد العاملين في الميناء ألفي عامل، وكان أكثرهم من الذين "
    "انتقلوا إلى الأرصفة الجديدة بعد افتتاحها، على أن يعود بعضهم إلى المكاتب."
)

# A4 in points, and the box the text is set in.
_PAGE = pymupdf.paper_rect("a4")
_MARGIN = 72
_PARAGRAPH_GAP = 14
_FONT_SIZE = 12


def _arabic_font() -> bytes:
    """
    The Noto Naskh Arabic font MuPDF has built in, as bytes. PyMuPDF has no
    name for it; setting Arabic as HTML makes MuPDF embed it, and it is
    taken from there.
    """
    scratch = pymupdf.open()
    page = scratch.new_page()
    page.insert_htmlbox(page.rect, '<p dir="rtl">عربي</p>')
    scratch = pymupdf.open("pdf", scratch.tobytes())
    for xref, *_ in scratch[0].get_fonts():
        name, _, _, buffer = scratch.extract_font(xref)
        if "Arabic" in name and isinstance(buffer, bytes):
            return buffer
    raise RuntimeError("MuPDF did not embed an Arabic font")


def _write_unshaped(page: pymupdf.Page, paragraphs: list[str], font: pymupdf.Font) -> None:
    top = float(_MARGIN)
    for paragraph in paragraphs:
        box = pymupdf.Rect(_MARGIN, top, _PAGE.width - _MARGIN, _PAGE.height - _MARGIN)
        writer = pymupdf.TextWriter(page.rect)
        # Laid out right to left, so that the letters read back in the
        # order they were written.
        overflow = writer.fill_textbox(
            box, paragraph, font=font, fontsize=_FONT_SIZE, right_to_left=True, align=2
        )
        if overflow:
            raise ValueError(f"A page is too full: {paragraph[:40]!r} does not fit")
        writer.write_text(page)
        top = writer.last_point.y + _FONT_SIZE + _PARAGRAPH_GAP


def write_arabic_report(font: pymupdf.Font) -> None:
    pdf = pymupdf.open()
    for paragraphs in ARABIC_PAGES:
        page = pdf.new_page(width=_PAGE.width, height=_PAGE.height)
        _write_unshaped(page, paragraphs, font)
    pdf.set_page_labels(
        [
            {"startpage": number, "prefix": label, "style": ""}
            for number, label in enumerate(LABELS, start=1)
        ]
    )
    pdf.set_metadata({"title": ARABIC_TITLE, "author": "Test fixture"})
    pdf.save(ARABIC_REPORT, garbage=4, deflate=True)
    pdf.close()

    with pymupdf.open(ARABIC_REPORT) as written:
        for number, phrase in PHRASES:
            text = unicodedata.normalize("NFKC", written[number - 1].get_text())
            if phrase not in text:
                raise ValueError(f"Page {number} does not read back {phrase!r}")


def write_broken_report(font: pymupdf.Font) -> None:
    pdf = pymupdf.open()
    good = pdf.new_page(width=_PAGE.width, height=_PAGE.height)
    _write_unshaped(good, BROKEN_GOOD_PAGE, font)

    shaped = pdf.new_page(width=_PAGE.width, height=_PAGE.height)
    box = pymupdf.Rect(_MARGIN, _MARGIN, _PAGE.width - _MARGIN, _PAGE.height - _MARGIN)
    shaped.insert_htmlbox(
        box, f'<p dir="rtl" style="font-size:{_FONT_SIZE}px">{BROKEN_SHAPED_PAGE}</p>'
    )

    reversed_ = pdf.new_page(width=_PAGE.width, height=_PAGE.height)
    reversed_.insert_font(fontname="naskh", fontbuffer=font.buffer)
    reversed_.insert_textbox(box, BROKEN_REVERSED_PAGE, fontname="naskh", fontsize=_FONT_SIZE)

    scanned = pdf.new_page(width=_PAGE.width, height=_PAGE.height)
    # A grey picture the size of the page, standing in for a scan.
    picture = pymupdf.Pixmap(pymupdf.csGRAY, pymupdf.IRect(0, 0, 210, 297), False)
    picture.clear_with(200)
    scanned.insert_image(scanned.rect, pixmap=picture)

    pdf.set_metadata({"title": BROKEN_TITLE, "author": "Test fixture"})
    pdf.save(BROKEN_REPORT, garbage=4, deflate=True)
    pdf.close()


def write() -> None:
    font = pymupdf.Font(fontbuffer=_arabic_font())
    write_arabic_report(font)
    write_broken_report(font)


if __name__ == "__main__":
    write()
