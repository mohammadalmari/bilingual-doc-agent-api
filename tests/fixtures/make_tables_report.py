"""
Writes the fixture PDF with ruled tables, `tables-report.pdf`, beside this
file.

    uv run python -m tests.fixtures.make_tables_report

The PDF is committed; this is how it was made, and how to change it. The
organisation and every figure in it are invented. What the tests rely on:

- Pages are labelled apart from their physical place: page 1 is "i",
  pages 2-4 are "1" to "3".
- Page 3 holds one ruled table, `PLANTS`, under a header row. Its figures
  appear nowhere else in the document.
- Page 4 holds one ruled Arabic table, `ARABIC_PLANTS`, laid out right to
  left: its first column is the page's rightmost. Its text is set unshaped,
  as the Arabic fixture reports are, so that it reads back letter for
  letter. Its last figure is written in Arabic-Indic digits.
"""

from pathlib import Path

import pymupdf

from tests.fixtures.make_arabic_reports import _arabic_font

PATH = Path(__file__).parent / "tables-report.pdf"

TITLE = "Example Water Authority Treatment Report 2023"

PLANTS_HEADER = ["Plant", "Capacity (m3 per day)", "Output 2023 (m3 per day)"]
PLANTS = [
    ["Northgate", "120,000", "96,500"],
    ["Southmere", "80,000", "71,200"],
    ["Riverside", "45,000", "38,900"],
]

# In reading order, right to left on the page.
ARABIC_PLANTS_HEADER = ["المحطة", "الطاقة اليومية"]
ARABIC_PLANTS = [
    ["الشمالية", "1200"],
    ["الجنوبية", "800"],
    # Arabic-Indic digits: read back as Western ones, and the column stays numeric.
    ["الغربية", "٤٥٠"],
]

_PAGE = pymupdf.paper_rect("a4")
_MARGIN = 72
_ROW_HEIGHT = 28
_FONT_SIZE = 11

TEXT_PAGES: list[list[str]] = [
    [
        TITLE,
        "A fictional report, written as a fixture for automated tests. The Example Water "
        "Authority does not exist, and none of the figures in this document are real.",
    ],
    [
        "Treatment",
        "The authority runs three treatment plants. Each is described by its daily "
        "capacity and by what it put out on an average day of the year.",
    ],
]


def _text(page: pymupdf.Page, paragraphs: list[str]) -> None:
    top = float(_MARGIN)
    for paragraph in paragraphs:
        box = pymupdf.Rect(_MARGIN, top, _PAGE.width - _MARGIN, _PAGE.height - _MARGIN)
        left_over = page.insert_textbox(box, paragraph, fontsize=_FONT_SIZE, fontname="helv")
        top += box.height - left_over + 14


def _ruled(
    page: pymupdf.Page,
    rows: list[list[str]],
    widths: list[float],
    *,
    right_to_left: bool = False,
    font: pymupdf.Font | None = None,
) -> None:
    """A table with a line around every cell, from the top margin down."""
    total = sum(widths)
    for index, row in enumerate(rows):
        top = _MARGIN + 40 + index * _ROW_HEIGHT
        left = _PAGE.width - _MARGIN - total if right_to_left else _MARGIN
        # Cells in reading order: from the right for an Arabic table.
        cells = list(zip(row, widths, strict=True))
        for text, width in reversed(cells) if right_to_left else cells:
            box = pymupdf.Rect(left, top, left + width, top + _ROW_HEIGHT)
            page.draw_rect(box, color=(0, 0, 0), width=0.8)
            inner = pymupdf.Rect(box.x0 + 4, box.y0 + 4, box.x1 - 4, box.y1)
            if font is None:
                if page.insert_textbox(inner, text, fontsize=_FONT_SIZE, fontname="helv") < 0:
                    raise ValueError(f"A cell is too small for {text!r}")
            else:
                writer = pymupdf.TextWriter(page.rect)
                writer.fill_textbox(
                    inner, text, font=font, fontsize=_FONT_SIZE, right_to_left=True, align=2
                )
                writer.write_text(page)
            left += width


def write() -> None:
    pdf = pymupdf.open()
    for paragraphs in TEXT_PAGES:
        _text(pdf.new_page(width=_PAGE.width, height=_PAGE.height), paragraphs)

    english = pdf.new_page(width=_PAGE.width, height=_PAGE.height)
    _text(english, ["Treatment plants"])
    _ruled(english, [PLANTS_HEADER, *PLANTS], [130, 150, 170])

    arabic = pdf.new_page(width=_PAGE.width, height=_PAGE.height)
    font = pymupdf.Font(fontbuffer=_arabic_font())
    _ruled(
        arabic, [ARABIC_PLANTS_HEADER, *ARABIC_PLANTS], [130, 130], right_to_left=True, font=font
    )

    pdf.set_page_labels(
        [
            {"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1},
            {"startpage": 1, "prefix": "", "style": "D", "firstpagenum": 1},
        ]
    )
    pdf.set_metadata({"title": TITLE, "author": "Test fixture"})
    pdf.save(PATH, garbage=4, deflate=True)
    pdf.close()


if __name__ == "__main__":
    write()
