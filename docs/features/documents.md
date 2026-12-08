# Documents

`app/documents/`: handing back a document of the corpus, so that a citation
can be opened at its page.

## What it owns

- `GET /documents/{id}`: a document's titles in both languages, its kind,
  and for a PDF each physical page with its page label.
- `GET /documents/{id}/file`: the document's original file, with byte
  ranges.
- `GET /documents/{id}/sheets/{sheet}/rows`: the rows of a sheet's table in
  a range of sheet rows, the ones a sheet locator names, with the
  columns' headers. Reading them is [tables](tables.md)' `sheet_rows`.
- No tables. It reads the `document` and `page` rows
  [ingestion](ingestion.md) writes, and the files `download` left in the
  sources folder (`FASTAPI_SOURCES_DIR`, `data/raw/` by default).

The citation panel of the web app (ticket 28) builds on both: the details
to show the page label beside the physical page, the file for pdf.js.

## The modules

| Module | Holds |
| ------ | ----- |
| `service.py` | Finding a corpus document by its manifest id, its pages, and the path of its file |
| `router.py` | The three routes |

## The rows of a sheet

`first_row` and `last_row` are sheet rows, as in a locator, both required,
from 1, with `first_row` no greater than `last_row` (422 otherwise). The
sheet is named as the workbook names it, URL-encoded: `المدن` is
`%D8%A7%D9%84%D9%85%D8%AF%D9%86`. The answer holds the document id, the
sheet, the range asked for, the columns (`name`, `header`, `type`), each
row as its `source_row` and its `values` in the columns' order, and
`truncated`. Numbers come as JSON numbers, dates as ISO text. A row the
sheet left empty is not there, so `source_row` can skip. A sheet with no
table is a 404, like one that does not exist.

## Rules that are easy to break

- **The id picks a database row; it never names a file by itself.** The
  file is the row's id plus the extension `download` gives its kind, in the
  sources folder. The id must also match the manifest's id rule before any
  lookup, so a row that ingestion did not write (`../outside`) is refused
  too.
- **The resolved file must sit directly in the resolved sources folder.**
  A link inside the folder that points elsewhere is not followed. The
  folder itself may be a link.
- **A document with a failing page is not found**, although its rows exist:
  it is not in the corpus (ADR 8), and nothing can cite it.
- **The file route closes its database session before the file is sent.**
  FastAPI closes a `yield` dependency after the response, and a file takes
  as long as the client takes to read it. With the usual session, each
  download kept a pool connection idle in a transaction to the end, and a
  viewer asking for many ranges could empty the pool for `/questions`.
  `LookupSessionDep` is scoped to the function; a test checks that no
  connection is held while the body is sent.

## Key decisions

- **Ids are looked up in the database, not in the manifest.** The page
  count and labels exist only there, and a document that is listed but
  not ingested has nothing a citation could point at.
- **Every refusal is the same 404**: unknown id, malformed id, failing
  pages, file not downloaded. The corpus is public, so there is nothing to
  hide by telling them apart, but one answer keeps the route simple; the
  missing file is logged as a warning, since it is the server's fault.
- **Ranges come from Starlette's `FileResponse`**: single and multiple
  ranges, 206, and 416 for a range past the end.
- **The file is sent `inline`**, so a browser shows it rather than saving
  it.

## Known costs and limits

- **The login is the web app's.** Like every route but `/health`, these
  answer only a request with the service credential, which the web app
  sends once its demo login has passed. The API does not know who is
  signed in, only that the request came through the web app.
- **The file's checksum is not checked when it is served.** Ingestion
  checked it; hashing a large PDF on every range request would cost more
  than the rest of the request. A file replaced after ingestion is served
  as it is, and its pages may not be the ones the citations name.
- **A spreadsheet has no pages**: `page_count` is 0. Its sheets are read
  through the rows route, one range at a time.
- **The rows route gives at most 500 rows**, from the start of the range;
  `truncated` says there were more. A range outside the table is a 200
  with no rows, not a 404, since the sheet is there.
- **In compose, the sources folder is mounted read-only** from
  `FASTAPI_SOURCES_DIR`, or `./data/raw`. Without it, every file is a 404.

## Tests

`tests/documents/test_sheet_rows.py`, over HTTP with the fixture
spreadsheet: a range with an empty sheet row in it, an Arabic sheet, a
sheet, table or document that is not there (404), ranges
that are not ranges (422), and a range outside the table.

`tests/documents/test_documents.py`, over HTTP with the fixture PDFs
ingested for real and copied into a sources folder of the test's own: the
whole file, a byte range, a spreadsheet, the details in English and Arabic
(Arabic-Indic labels), an unknown id, a document with failing pages, one
not downloaded. Attacks: encoded `../` in the URL, a link in the sources
folder to a file outside it, and a planted row whose id is a path (below
HTTP, since no URL can carry a slash into the id). The held connection is
checked by calling the app as a server would, since httpx returns the
response only when the app is done.
