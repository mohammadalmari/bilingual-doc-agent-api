"""
The review of PDF tables: a page a person reads to check, by hand, that
tables in the corpus's PDFs are extracted right, before answers rely on
them.

Each table in the sample is shown twice, side by side: a picture of it cut
from its page, and what extraction would store, its headers, column names
and types and every row. A table whose cells are mostly Arabic says so, and
says how its columns are ordered, since an Arabic table is read from the
right and extraction stores columns as they stand on the page, from the
left.

The sample is the first `per_document` tables of each PDF the manifest
lists, in the manifest's order, at most `limit` in all. Nothing is stored.
"""

import base64
import html
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from app.ingestion.manifest import ManifestDocument
from app.ingestion.models import PDF
from app.ingestion.text import chunk_language
from app.tables.pdf import FoundTable, find_tables

# How sharp the pictures are, and the margin kept around a table, in points.
_PICTURE_DPI = 130
_MARGIN = 6


@dataclass(frozen=True)
class ReviewedTable:
    document_id: str
    found: FoundTable
    # The page's printed label, for display.
    label: str | None
    # "ar", "en" or "mixed", by the script of the cells' words.
    language: str
    # PNG of the table as it is on the page.
    picture: bytes


def sample_tables(
    documents: Sequence[ManifestDocument], paths: dict[str, Path], *, per_document: int, limit: int
) -> list[ReviewedTable]:
    """The sample, read from each PDF in `paths`. Blocking: reads and renders pages."""
    sample: list[ReviewedTable] = []
    for document in documents:
        if document.kind != PDF:
            continue
        taken = 0
        with pymupdf.open(paths[document.id], filetype="pdf") as pdf:
            for number, page in enumerate(pdf, start=1):
                for found in find_tables(page, number):
                    if taken == per_document or len(sample) == limit:
                        break
                    text = " ".join(cell for row in found.cells for cell in row if cell)
                    x0, y0, x1, y1 = found.box
                    clip = pymupdf.Rect(x0 - _MARGIN, y0 - _MARGIN, x1 + _MARGIN, y1 + _MARGIN)
                    picture = page.get_pixmap(clip=clip & page.rect, dpi=_PICTURE_DPI)
                    sample.append(
                        ReviewedTable(
                            document_id=document.id,
                            found=found,
                            label=page.get_label() or None,
                            language=chunk_language(text),
                            picture=picture.tobytes("png"),
                        )
                    )
                    taken += 1
                if taken == per_document or len(sample) == limit:
                    break
        if len(sample) == limit:
            break
    return sample


# --- the page ----------------------------------------------------------------

_STYLE = """
:root { color-scheme: light dark; --line: #8884; --muted: #888; --flag: #b45309; }
body { font: 15px/1.45 system-ui, sans-serif; margin: 0 auto; padding: 16px; max-width: 1500px; }
h1 { font-size: 1.4rem; } h2 { font-size: 1.1rem; margin: 0 0 4px; }
section { border-top: 2px solid var(--line); padding: 16px 0 24px; }
.pair { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 16px;
        align-items: start; }
@media (max-width: 900px) { .pair { grid-template-columns: minmax(0, 1fr); } }
img { max-width: 100%; border: 1px solid var(--line); background: #fff; }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; font-size: 13px; }
th, td { border: 1px solid var(--line); padding: 3px 6px; vertical-align: top; }
th small, .muted { color: var(--muted); font-weight: normal; }
.merged { color: var(--muted); font-style: italic; }
.flag { color: var(--flag); }
ol.check li { margin-bottom: 4px; }
"""


def _cell(value: object) -> str:
    if value is None:
        return '<td class="merged">-</td>'
    # Each cell sets its own direction, so a number beside Arabic stays put.
    return f'<td dir="auto">{html.escape(str(value))}</td>'


def _stored(found: FoundTable) -> str:
    table = found.table
    if table is None:
        return f'<p class="flag">Not stored: {html.escape(found.reason or "no table")}.</p>'
    head = "".join(
        f'<th dir="auto">{html.escape(column.header) or "<i>no header</i>"}<br>'
        f"<small>{column.name} · {column.type}</small></th>"
        for column in table.columns
    )
    body = "".join(
        f'<tr><td class="muted">{number}</td>{"".join(_cell(value) for value in values)}</tr>'
        for number, values in table.rows
    )
    return (
        '<div class="scroll"><table dir="ltr">'
        f"<thead><tr><th><small>source_row</small></th>{head}</tr></thead>"
        f"<tbody>{body}</tbody></table></div>"
    )


def _found_cells(found: FoundTable) -> str:
    merged = sum(cell is None for row in found.cells for cell in row)
    rows = "".join(
        f'<tr><td class="muted">{number}</td>{"".join(_cell(cell) for cell in row)}</tr>'
        for number, row in enumerate(found.cells, start=1)
    )
    return (
        f"<details><summary>Cells as the finder found them ({len(found.cells)} rows, "
        f"{len(found.cells[0]) if found.cells else 0} columns, {merged} merged cells "
        f'shown as "-")</summary><div class="scroll"><table dir="ltr"><tbody>{rows}'
        "</tbody></table></div></details>"
    )


def _column_order(reviewed: ReviewedTable) -> str:
    if reviewed.language == "en" or reviewed.found.table is None:
        return ""
    columns = reviewed.found.table.columns
    order = ", ".join(
        f"{position}. {html.escape(column.header) or column.name}"
        for position, column in enumerate(columns, start=1)
    )
    return (
        '<p class="flag"><b>Arabic table: check the column order.</b> Stored left to right as '
        f"on the page: {order}. The page is read from the right, so the column read first is "
        "stored last. Check that each header is above its own values, and that this order "
        "matches the picture from its left edge.</p>"
    )


def _section(index: int, reviewed: ReviewedTable) -> str:
    found = reviewed.found
    label = f" (printed {html.escape(reviewed.label)})" if reviewed.label else ""
    picture = base64.b64encode(reviewed.picture).decode("ascii")
    language = {"ar": "Arabic", "en": "English", "mixed": "Arabic and English"}[reviewed.language]
    return (
        f'<section id="t{index}"><h2>{index}. {html.escape(reviewed.document_id)}, '
        f"page {found.page}{label}, table {found.position} of the page</h2>"
        f'<p class="muted">{language}. Stored as '
        + (
            f"{len(found.table.columns)} columns and {len(found.table.rows)} rows."
            if found.table is not None
            else "nothing."
        )
        + f"</p>{_column_order(reviewed)}"
        f'<div class="pair"><div><img alt="Table {index} on its page" '
        f'src="data:image/png;base64,{picture}"></div>'
        f"<div>{_stored(found)}{_found_cells(found)}</div></div></section>"
    )


def render_review(sample: Sequence[ReviewedTable]) -> str:
    """The review page for a sample, as one HTML document with its pictures inside."""
    arabic = sum(reviewed.language != "en" for reviewed in sample)
    contents = "".join(
        f'<li><a href="#t{index}">{html.escape(reviewed.document_id)}, page '
        f"{reviewed.found.page}</a></li>"
        for index, reviewed in enumerate(sample, start=1)
    )
    sections = "".join(_section(index, reviewed) for index, reviewed in enumerate(sample, 1))
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>PDF table review</title><style>{_STYLE}</style></head><body>"
        f"<h1>PDF table review</h1><p>{len(sample)} tables from the corpus, {arabic} of them "
        "Arabic, as PyMuPDF's table finder finds them. Left: the table on its page. Right: "
        "what extraction would store.</p>"
        '<p>For each table, check:</p><ol class="check">'
        "<li>It is a table: the finder did not take a list or a layout for one.</li>"
        "<li>Every column of the picture is a column of its own, and no two are joined.</li>"
        "<li>Each number is in the row and under the header it is in the picture.</li>"
        "<li>Arabic text reads as it does on the page, not letter by letter reversed. Lam-alef "
        'printed reversed ("خالل" for "خلال") is a known, accepted defect (ADR 8).</li>'
        "<li>Arabic tables: the column order, as each one says.</li></ol>"
        f"<ol>{contents}</ol>{sections}</body></html>"
    )
