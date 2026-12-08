# Tables

`app/tables/`: a spreadsheet's sheets and the tables in a PDF's pages read
into real Postgres tables, the table catalogue that describes them, and
`query_table`, which runs a query the chat model wrote against one of them
(ADR 3).

## What it owns

- The `extracted` schema and every table in it: one per sheet that has a
  table and one per table PyMuPDF's table finder finds on a PDF page, with
  typed columns and a `source_row` column holding the row each row came
  from.
- The table catalogue, `extracted_table`, and the `sheet` table. Their
  models are in `app/ingestion/models.py`, beside the other corpus
  tables, and only ingestion writes them.
- `query_table` and the check a statement must pass before it runs.
- The rows behind a sheet locator, which
  `GET /documents/{id}/sheets/{sheet}/rows` serves (see
  [documents](documents.md)).
- The role `table_reader`, which every model-written query runs as.
- The review of PDF tables, `python -m app.ingestion review-tables`: a page
  to check by hand that corpus tables are extracted right.

## The modules

| Module | Holds |
| ------ | ----- |
| `schema.py` | The names shared by the rest: the schema, the role, `source_row`, the column types |
| `extract.py` | Reading a workbook into tables (`read_workbook`), naming tables and columns, the description, and storing it all (`extract_spreadsheet`) |
| `query.py` | `check_query`, a pure function, and `query_table`, which checks and runs a statement; the catalogue lookups |
| `pdf.py` | `find_tables`: the tables the finder finds on a page, each cell read as page text, and `store_page_tables`, which stores them located at their page |
| `rows.py` | `sheet_rows`: the rows of a sheet's table in a range of sheet rows; `table_rows`, the same for any extracted table |
| `review.py` | The review of PDF tables: a sample of the corpus's tables (`sample_tables`) and the page that shows each beside its extraction (`render_review`) |

## From a sheet to a table

`ingest` hands each spreadsheet of the manifest to `extract_spreadsheet`,
then to `chunk` and `embed` like a PDF.

1. **The table of a sheet.** Its header is the first row with two or more
   filled cells; its rows are every row below with a filled cell. Empty
   rows are skipped, so `source_row` can have gaps. A sheet with no such
   row, more than 100,000 rows or more than 200 columns has no table: it
   is stored as a `sheet` row, and `ingest` says why. Rows are read as
   written, not padded to the size the sheet declares, and a row is
   refused as soon as it is too wide: a few bytes of XML can declare
   16,384 columns.
2. **Names.** The table is `<document id>_sheet_<position>`, with `-` as
   `_`. Each column gets a lowercase ASCII name from its header, so the
   model never has to quote one: an Arabic header becomes `column_<n>`, a
   year `c_2017`, an SQL keyword `select_col`; repeats get `_2`. The
   header itself is kept in the catalogue.
3. **Types.** A column is `numeric` when every value reads as a number
   (Arabic-Indic digits and thousands separators included, `"18,400"` as
   text too), `date` or `timestamp` when every value is one (an ISO date
   written as text counts, in either digits), and `text`
   otherwise.
4. **The catalogue row** holds the document, the sheet, the columns with
   their headers and types, the first and last sheet row, and a
   description: the sheet's name, its rows, its headers and its text
   values, cut to the chunk size. The description is the table's one
   chunk, so search finds a table by its headers and labels.

Extracting a spreadsheet again drops its tables and builds them anew, so a
sheet gone from the workbook takes its table with it.

## From a PDF page to a table

`extract` (in `app/ingestion/`) runs PyMuPDF's table finder,
`page.find_tables()`, on every page of a PDF, and `store_page_tables`
stores what it finds once the pages are stored.

1. **The cells.** The finder gives each table's cells as boxes on the page.
   Each cell's text is read with `page.get_text(clip=cell)`, the way the
   page's text is, NFKC included, its lines joined by spaces. The finder's
   own `Table.extract()` is not used: it orders a cell's characters left
   to right, so Arabic comes out reversed, letter by letter
   (`test_the_finder_s_own_text_would_reverse_the_arabic_cells` notices if
   PyMuPDF changes that). A box the finder merged with its neighbour is an
   empty cell.
2. **The table region** is a sheet's rule (`table_region`): the header is
   the first row with two or more filled cells, and the rows are those
   under it with a filled cell. `source_row` is a row's place in the table
   as the finder found it, from 1. A table with no header row or nothing
   under it is not stored.
3. **Names, types and the description** are a sheet table's. The table is
   `<document id>_page_<page>_table_<place on the page>`. The description
   starts `Table on page 12, rows 2 to 24 (23 rows).`
4. **The catalogue row** points at the page (`page_id`) and the table's
   place among the page's tables (`page_position`), not at a sheet. Its
   locator is the page: a question answered from it cites the physical
   page, with the page's label, like any passage of that page.
5. **The chunk** is the description, on the page (`page_id` and
   `table_id` set), with no heading.

Columns are stored in the finder's order, left to right as they stand on
the page, for an Arabic table too: its first column read is its last
column stored. Each header stays above its own values, and a query names
columns, not positions, so the order only shows in the description.

Extracting a PDF again drops its tables and builds them anew, as for a
spreadsheet. A document with a failing page keeps its tables, but has no
chunks, so they are not found (ADR 8).

## The review of PDF tables

PDF tables were relied on only after a person checked a sample of real
corpus tables by hand. `python -m app.ingestion review-tables` writes the
page for that check to `data/review/pdf-tables.html` (git-ignored: it holds
pictures of the corpus's pages). It needs the documents downloaded, and
stores nothing.

The sample is the first two tables of each PDF in the manifest, in the
manifest's order, at most 15 (`--per-document`, `--limit`). Each is shown
as a picture cut from its page beside what extraction stores: headers,
column names and types, and every row, with the finder's raw cells folded
away under it. A table whose words are mostly Arabic says how its columns
are ordered, for that to be checked.

**The check, 2026-12-07.** 15 tables from the nine corpus PDFs (eight
Arabic, one Arabic and English, six English; the climate-risks PDF has
none), by physical page:

| Document | Pages |
| -------- | ----- |
| `wb-wdr-2026-overview-ar` | 26 (Arabic and English), 39 |
| `wb-wdr-2026-overview-en` | 31, 45 |
| `wb-wbl-2026-executive-summary-ar` | 7, 20 |
| `wb-wbl-2026-executive-summary-en` | 32, 33 |
| `wb-food-security-jobs-overview-2026-ar` | 7, 8 |
| `wb-food-security-jobs-overview-2026-en` | 7, 8 |
| `wb-wdr-2023-overview-ar` | 7, 31 |
| `wb-wdr-2023-overview-en` | 36 |

Every Arabic table had its columns stored left to right as on the page,
each header above its own values; none had a cell's letters reversed. The
maintainer's verdict: "Sample passes". What the sample showed,
kept as known limits below: tables of contents found as tables, number
columns with no rules between them read as one column, graphic marks read
as empty cells, layout boxes of policy text read as tables, Arabic columns
stored left to right, and the lam-alef pair reversed (ADR 8).

## Answering from a table

The [agent](agent.md) queries a table it found: with free tool choice the
model calls the `query_table` tool with a `SELECT` of a table a search
showed it; with the fixed router, the highest-ranked table is queried when
the model says the question is one for a table (see
[answering](answering.md#the-table-path)). Either way the model is shown
the table's columns and first five rows, `query_table` runs its `SELECT`,
and the first result of a table replaces the table's passage under the same
handle.

A result is **traced** when its rows are rows of the table: `source_row`
is added to the query, and a sheet citation's locator names those rows. A
PDF table's citation is its page, whichever rows the result has: a page
locator has no rows. A
**computed** result rests on the whole table: one from an aggregate,
`DISTINCT`, `GROUP BY`, a join of the table to itself, a window (a rank) or
any subquery ("above the average"), since a reader could not check it from
the rows returned alone. Its locator spans every row.

## Rules that are easy to break

- **The model's statement is untrusted.** Four guards, each enough on its
  own for what it covers:
  1. *The check.* It is parsed with sqlglot as PostgreSQL, and must be one
     `SELECT` over exactly one extracted table, one the model was shown
     (`only`), so the citation's sheet is always the sheet the figures
     came from. Every node of the
     tree must be on an allow-list of node types and functions; casts to
     `reg*` types are refused; `INTO`, locks, `WITH`, set operations and
     other schemas are refused. Table names are rewritten to
     `extracted.<name>`.
  2. *The role.* It runs under `SET LOCAL ROLE table_reader`, which can
     read the extracted tables and nothing else.
  3. *The transaction.* It is `READ ONLY`, with a statement timeout of
     5 s, and rolled back after, whatever happened.
  4. *The row limit.* It is wrapped as
     `SELECT * FROM (...) AS result LIMIT 101`; 100 rows come back, and
     the result says when there were more.
- **The statement reaches the driver with no parameters at all.** It is
  run with `exec_driver_sql`, since SQLAlchemy would read a `:name` in it
  as a bind parameter, and with `no_parameters`, since SQLAlchemy otherwise
  hands psycopg an empty parameter list and psycopg then reads every `%`
  as a placeholder: `LIKE '%China%'` and `customers % 10` would fail. Don't
  pass parameters to that call, and don't escape `%` by hand.
- **A refused or failed query is not an error.** The answer goes on from
  the passages as they were, and the reason goes to the log; with free
  tool choice the model is also told why, and may query again.
- **`source_row` belongs to the table.** No header gets it as a name, and a
  query that names a column `_source_row` is refused, since that alias is
  the one the traced rows are read from.
- **Every table gets its grant when it is made.** `table_reader` has
  `USAGE` on the schema from the migration and `SELECT` on each table from
  `store_table`, which both a sheet's and a page's table go through. A
  table made another way cannot be queried.
- **A PDF table is on a page or a sheet, never both.** A check constraint
  on `extracted_table` holds it, and another on `chunk` lets a page's
  chunk have a table while a sheet's chunk must.

## Key decisions

- **Real tables, not JSON** (ADR 3): the model writes plain SQL, and
  Postgres types, sorts and sums.
- **A query reads one table.** A join across sheets would need a locator
  for each, and a citation has one.
- **Whether to query is the agent's decision**, not a rule of retrieval's
  order: with free tool choice the model calls `query_table`, with the
  fixed router it says whether the question is one for a table. Each query
  is a `querying` step in the stream.
- **The role exists outside the migration's control.** Roles belong to the
  cluster, so the migration creates `table_reader` only if it is missing
  and never drops it. The user that runs the API must be able to `SET
  ROLE` to it: compose's init script grants that to `app`.
- **One PDF table extractor, PyMuPDF's finder, with its cells read as
  page text.** The spec adds a second extractor only if the hand check
  fails, and it passed. Reading cells with the finder's `extract` would
  have reversed every Arabic cell; reading them as page text keeps them
  the same as the page's own text, lam-alef defect included.
- **A PDF table's locator is its page, not its rows.** A page locator is
  what the viewer opens, and rows numbered by the finder mean nothing to a
  reader looking at the page. No third locator shape was added (ADR 1).
- **An Arabic table's columns keep their place on the page.** Reordering
  them by the script of their headers would guess at tables of mixed
  script; a query names columns, so their order changes no answer.

## Known costs and limits

PDF tables, as the review showed them on the corpus:

- **Columns with no rule between them are read as one.** In the
  Women, Business and the Law 2026 annex tables, the corpus's only tables
  of figures, the three index scores of a row land in one cell
  ("97.93 87.75 86.32") under the first header, and the other two columns
  are empty. The column is text, not numbers, so a query cannot sum it;
  the model reads the scores from the text, in the order the page prints
  them.
- **One cell that is not a plain number makes its column text.** A dash
  for nil, `(1,234)` for a negative or `12.5%` in a column of figures
  leaves the whole column as text, which a query cannot sum. A
  spreadsheet's cells are typed; a PDF's are all text.
- **Not every table found is a table.** Tables of contents and lists of
  figures are found as tables of a title and a page number, and boxes of
  policy text as tables of paragraphs. Each becomes an extracted table and
  a chunk.
- **Graphic marks are not text.** A table whose cells are ticks or dots
  drawn on the page (the WDR 2026 table of AI companies) keeps its labels
  and loses every mark: its value cells are empty.
- **An Arabic table's columns are stored left to right**, so its first
  column read is stored last, and in a cell that wraps over lines the
  words can come out of order, as the PDF lays them out.
- **A table's figures are found twice**: in its own chunk and in the text
  chunks of its page, which hold the same cells as text. When the page's
  text ranks first, the question is answered from that text, cited to the
  same page, without a query.
- **Only ruled tables, or ones the finder can see.** A table drawn
  without lines, or as a picture, is not found, and its figures stay in
  the page's text.

- **A query reads one table only**, so a question that needs two sheets is
  answered from the first one's passage.
- **Arabic text is compared as stored.** Search folds diacritics and
  hamza forms; SQL does not. A question spelling `اربد` finds the table,
  but a `WHERE` on `إربد` in a row the model was not shown matches
  nothing, and the answer is a refusal.
- **A table citation's snippet starts in English** ("Rows of the table on
  sheet …", "Computed by a query from the table on page …"),
  whatever the question's language: it is the start of the result passage
  the model read.
- **A filled cell past column 200 leaves the sheet without a table**,
  even a stray note beside a narrow table: the width is checked as each
  row is read, so that a padded sheet cannot fill memory.
- **The model sees five rows.** A value that is spelled differently in
  rows it did not see (a region as `W.` instead of `West`) may be missed
  by a `WHERE`.
- **Merged cells, formulas' text and several tables in one sheet are not
  read as such**: a formula's last computed value is read, and a sheet is
  one table under its first header row.
- **An existing compose database has no `table_reader`.** The init script
  runs only on an empty volume; see the README's "Running with compose".

## Tests

- `tests/tables/test_extract.py`: the fixture spreadsheet's tables, their
  types, source rows, the Arabic sheet, the catalogue, a sheet with no
  table, extracting again, a sheet removed, a file that is not a
  workbook, the one chunk per table that search finds; reading and naming
  as unit tests, the column and row limits included.
- `tests/tables/test_query.py`: the check, against statements written as an
  attacker would write them, then a query run for real: source rows, a
  computed result, the row limit, the timeout, a refused statement not
  run, and the role denying what the check would have stopped.
- `tests/answering/test_table_questions.py`: questions over HTTP in English
  and Arabic, a citation's rows, an aggregate, refused queries and a
  failing one.
- `tests/documents/test_sheet_rows.py`: the rows route.
- `tests/tables/test_pdf_tables.py`: the fixture PDF's two ruled tables,
  English and Arabic, located at their pages, their types, the Arabic
  read letter for letter, one chunk each that search finds at its page,
  extracting again, a spreadsheet re-extracted as a PDF, a PDF with no
  table, and a found table with no table region.
- `tests/answering/test_pdf_table_questions.py`: a number question over
  HTTP, answered from the PDF table and cited to its page.
- `tests/tables/test_review.py`: the review command and its page.

The fixture spreadsheet is `tests/fixtures/regional-figures.xlsx`, made by
`tests/fixtures/make_spreadsheet.py`; the fixture PDF with ruled tables is
`tests/fixtures/tables-report.pdf`, made by
`tests/fixtures/make_tables_report.py`.
