"""
Writes the fixture spreadsheet, `regional-figures.xlsx`, beside this file.

    uv run python -m tests.fixtures.make_spreadsheet

The workbook is committed; this is how it was made, and how to change it.
The organisation and every figure in it are invented. What the tests rely on:

- "Spending", in English: a title in one cell on row 1, then the header on
  row 3 and five regions on rows 4 to 9, with row 7 left empty. Spending is
  in numbers (12.5 + 9.75 + 7.25 + 15.5 + 4 = 49), customers in numbers or
  in text that reads as one ("18,400"), and the report date in dates. The
  West region, on row 8, has 21,300 customers.
- "المدن", in Arabic: Arabic headers, and passenger counts written in
  Arabic-Indic digits as text. Zarqa (الزرقاء), on row 3, had 3,400
  passengers.
- "Notes": one line of text, so no table.
"""

from datetime import date
from pathlib import Path

from openpyxl import Workbook

PATH = Path(__file__).parent / "regional-figures.xlsx"

TITLE = "Example Water Authority: regional figures 2023"

SPENDING: list[list[object]] = [
    [TITLE],
    [],
    ["Region", "Spending (million dinars)", "Customers", "Report date"],
    ["North", 12.5, "18,400", date(2024, 1, 15)],
    ["South", 9.75, 12100, date(2024, 1, 15)],
    ["East", 7.25, 9800, date(2024, 1, 16)],
    [],
    ["West", 15.5, 21300, date(2024, 1, 16)],
    ["Coast", 4, 5200, date(2024, 1, 17)],
]

CITIES: list[list[object]] = [
    ["المدينة", "عدد الركاب", "السنة"],
    ["عمّان", "١٢٠٠٠", 2021],
    ["الزرقاء", "٣٤٠٠", 2021],
    ["إربد", "٢٨٠٠", 2021],
]

NOTES: list[list[object]] = [["The figures in this workbook are invented."]]


def write() -> None:
    workbook = Workbook()
    sheets = [("Spending", SPENDING), ("المدن", CITIES), ("Notes", NOTES)]
    for position, (name, rows) in enumerate(sheets):
        sheet = workbook.active if position == 0 else workbook.create_sheet()
        if sheet is None:  # pragma: no cover - a new workbook has one sheet
            raise RuntimeError("The workbook has no sheet")
        sheet.title = name
        for row in rows:
            sheet.append(row)
    workbook.properties.title = TITLE
    workbook.properties.creator = "Test fixture"
    workbook.save(PATH)


if __name__ == "__main__":
    write()
