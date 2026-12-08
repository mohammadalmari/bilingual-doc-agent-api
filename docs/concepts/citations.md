# Citations

## What is this?

Every sentence of an answer carries citations: links to the document and
the place in it that the sentence rests on. The place is a locator, which
for a PDF is one page and for a spreadsheet a range of rows of one sheet.
The chat model never writes a document's name or a
page. It names passage handles, and the server turns each handle it
actually showed into a citation.

## Why handles, and why two page numbers?

A model asked for "the document and page" will sometimes write a page that
looks right and is wrong, and nothing in its output tells the two apart.
A handle is checkable: either the server showed a passage under `P3` for
this question or it did not. One it did not show is stripped (ADR 2).

A page has two numbers because documents number their own pages. The
third sheet of a report with a cover and a foreword may be printed as
"1". A viewer has to open the physical page, 3; a person reading the
citation expects the printed one. The locator carries both, and only the
physical number identifies the page (ADR 1).

## Where the code is

| What | Where |
| ---- | ----- |
| The physical page and its label, read from the PDF | `app/ingestion/extract.py` |
| A chunk tied to exactly one page | `app/ingestion/chunk.py`, the `chunk` table |
| A passage with its document and page | `app/retrieval/service.py` |
| Handles made for one question | `make_handles` in `app/answering/service.py` |
| What the model is shown and must return | `app/answering/prompt.py` |
| A handle checked and turned into a citation | `_finish` and `_citation` in `app/answering/service.py` |
| The citation's shape | `app/answering/events.py` |
| Opening a citation: the document's pages and labels, and its file | `app/documents/`, `GET /documents/{id}` and `GET /documents/{id}/file` |
| A sheet's table, its source rows, and a query's result as a passage | `app/tables/`, `_query_passage` in `app/answering/service.py` |
| Opening a sheet citation: its rows | `GET /documents/{id}/sheets/{sheet}/rows` |

## How it works

### At ingestion

`extract` stores each physical page with its number, from 1, and the label
the PDF defines for it, if any. `chunk` cuts each page on its own, so a
chunk has one page.

A spreadsheet's sheet becomes a table whose rows keep the sheet row they
came from, `source_row`. A table is one chunk on its sheet, covering all
its rows ([tables](../features/tables.md)). A table found on a PDF page
is one chunk on that page, and is cited to the page like any of its text.

### For a question

Retrieval returns passages, each with its chunk's text, the document's id
and titles, and the page's number and label, or the sheet and its rows.
The [agent](../features/agent.md) labels them `P1`, `P2`, … in the order
its searches found them, the same chunk keeping its handle. When it
queries a table it found, the result of the query the model wrote first
replaces the table's passage, under the same handle; the rows the result
came from become the passage's rows (a PDF table's passage keeps its
page). Answering shows the model only `<passage handle="P1">` and the
text.

The model returns sentences, each with a list of handles. For each
sentence the server keeps the handles that are keys of this question's
passages, once each, and builds a citation from the passage: handle,
document id, document title in both languages, locator, and a snippet of
the passage's start.

### What the reader gets

```json
{
  "handle": "P1",
  "document_id": "example-water-report-2023",
  "document_title": {"en": "Example Water Authority Annual Report 2023", "ar": null},
  "locator": {"type": "page", "page": 3, "page_label": "1"},
  "snippet": "Network maintenance\n\nThe authority replaced 42 kilometres of pipeline in 2023…"
}
```

## What a first-time reader should know

- **A handle means something for one question only.** `P1` is the best
  passage of that question, by the re-ranker's score. Nothing stores it.
- **`page_label` is for showing, never for looking up.** It can be null,
  repeat within a document, or be a roman numeral.
- **A sentence with no surviving handle is not in the final answer**, even
  though its text was streamed. See
  [answering](../features/answering.md#the-stream-contract).
- **A locator has a `type`: `page` or `sheet`.** Read the type before
  the fields. A sheet locator names the sheet and its first and last row,
  as the sheet numbers them:
  `{"type": "sheet", "sheet": "Spending", "first_row": 8, "last_row": 8}`.
  A figure computed from a table (a total, an average) cites every row of
  it. `GET /documents/{id}/sheets/{sheet}/rows` gives the rows.
- **A citation says where the passage is, not that the sentence is
  true.** The model can cite a real passage for a claim the passage does
  not make. Checking that is the eval harness's job, not this code's.
