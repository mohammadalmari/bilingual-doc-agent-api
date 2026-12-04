"""
Writes the English fixture PDF, `english-report.pdf`, beside this file.

    uv run python -m tests.fixtures.make_english_report

The PDF is committed; this is how it was made, and how to change it. The
organisation and every figure in it are invented. What the tests rely on:

- Page labels differ from physical pages: pages 1-2 are labelled i-ii, pages
  3-5 are labelled 1-3.
- Each fact is on one page only, so a citation's page can be checked.
- Page 4 holds more text than one chunk does.
"""

from pathlib import Path

import pymupdf

PATH = Path(__file__).parent / "english-report.pdf"

TITLE = "Example Water Authority Annual Report 2023"

# One list per page; one string per paragraph. A short paragraph with no
# full stop is a heading.
PAGES: list[list[str]] = [
    [
        TITLE,
        "A fictional report, written as a fixture for automated tests. The Example Water "
        "Authority does not exist, and none of the figures in this document are real.",
    ],
    [
        "Foreword",
        "This report covers the twelve months to 31 December 2023. It describes the work of "
        "the authority's three departments and sets out the accounts for the year.",
        "The board met eleven times during the year. Its chair, appointed in March, visited "
        "every treatment plant before the summer.",
    ],
    [
        "Network maintenance",
        "The authority replaced 42 kilometres of pipeline in 2023, most of it cast iron laid "
        "before 1970. The work was finished in November, a month ahead of plan.",
        "Leakage fell from 31 percent of treated water to 27 percent. The target for 2024 is "
        "25 percent.",
        "Crews repaired 1,930 bursts, and the median time to restore supply after a burst "
        "was five hours.",
    ],
    [
        "Customers and service",
        "At the end of the year the authority served 218,400 households, 6,100 more than a "
        "year earlier. Almost all of the growth was in the eastern districts, where two new "
        "housing schemes were connected to the network in the spring.",
        "The call centre answered 96 percent of calls within thirty seconds. Calls about "
        "billing made up just over half of the total, and calls about interruptions to "
        "supply about a fifth. The centre moved to a new building in June without closing "
        "for a single day.",
        "Complaints fell for the third year running. The authority received 3,270 written "
        "complaints, against 3,810 the year before. The most common subject was an estimated "
        "bill that turned out to be too high, which is one reason the meter programme "
        "described below was brought forward.",
        "Smart meters were installed in 54,000 homes. A household with a smart meter is "
        "billed for what it used, not for an estimate, and can see its own use day by day. "
        "Households that received a meter in the first half of the year used, on average, "
        "eight percent less water in the second half than they had a year earlier.",
        "The authority opened a service desk in the central market, staffed six days a "
        "week. It handled 21,500 visits in its first nine months. Most visitors came to pay "
        "a bill in cash or to register a change of tenancy, and a third of them were over "
        "sixty years old.",
        "A survey of two thousand customers was carried out in October by an independent "
        "firm. Seventy-eight percent said they were satisfied or very satisfied with the "
        "service, up from seventy-one percent in 2022. Satisfaction was lowest among "
        "customers who had reported a leak in the street and highest among those who had "
        "visited the new service desk.",
        "Water quality was tested at 4,400 points across the network. All but twelve "
        "samples met the national standard, and each of the twelve was traced to a private "
        "storage tank, not to the public supply. Owners were told in writing within two "
        "days and offered a free second test.",
    ],
    [
        "Finances",
        "Revenue for the year was 58.3 million dinars, of which 49.7 million came from "
        "water charges. Operating costs were 44.9 million dinars.",
        "Capital spending was 12.1 million dinars. The largest single item was the pipeline "
        "replacement programme, at 7.4 million dinars.",
    ],
]

# A4 in points, and the box the text is set in.
_PAGE = pymupdf.paper_rect("a4")
_MARGIN = 72
_PARAGRAPH_GAP = 14


def write() -> None:
    pdf = pymupdf.open()
    for paragraphs in PAGES:
        page = pdf.new_page(width=_PAGE.width, height=_PAGE.height)
        top = float(_MARGIN)
        for paragraph in paragraphs:
            box = pymupdf.Rect(_MARGIN, top, _PAGE.width - _MARGIN, _PAGE.height - _MARGIN)
            # What is returned is the height left over in the box.
            left_over = page.insert_textbox(box, paragraph, fontsize=11, fontname="helv")
            if left_over < 0:
                raise ValueError(f"A page is too full: {paragraph[:40]!r} does not fit")
            top += box.height - left_over + _PARAGRAPH_GAP
    pdf.set_page_labels(
        [
            {"startpage": 0, "prefix": "", "style": "r", "firstpagenum": 1},
            {"startpage": 2, "prefix": "", "style": "D", "firstpagenum": 1},
        ]
    )
    pdf.set_metadata({"title": TITLE, "author": "Test fixture"})
    pdf.save(PATH, garbage=4, deflate=True)
    pdf.close()


if __name__ == "__main__":
    write()
