# Tables

`app/tables/`: a spreadsheet's sheets read into real Postgres tables, the
table catalogue that describes them, and `query_table`, which runs a query
the chat model wrote against one of them (ADR 3).

## What it owns

- The `extracted` schema and every table in it: one per sheet that has a
  table, with typed columns and a `source_row` column holding the sheet
  row each row came from.
- The table catalogue, `extracted_table`, and the `sheet` table. Their
  models are in `app/ingestion/models.py`, beside the other corpus
  tables, and only ingestion writes them.
- `query_table` and the check a statement must pass before it runs.
- The rows behind a sheet locator, which
  `GET /documents/{id}/sheets/{sheet}/rows` serves (see
  [documents](documents.md)).
- The role `table_reader`, which every model-written query runs as.

## The modules

| Module | Holds |
| ------ | ----- |
| `schema.py` | The names shared by the rest: the schema, the role, `source_row`, the column types |
| `extract.py` | Reading a workbook into tables (`read_workbook`), naming tables and columns, the description, and storing it all (`extract_spreadsheet`) |
| `query.py` | `check_query`, a pure function, and `query_table`, which checks and runs a statement; the catalogue lookups |
| `rows.py` | `sheet_rows`: the rows of a sheet's table in a range of sheet rows |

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

## Answering from a table

When the best passage after re-ranking is a table's chunk, answering takes
the table path (see [answering](answering.md#the-table-path)): the model
is shown the table's columns and first five rows and writes one `SELECT`;
`query_table` runs it; the result replaces the table's passage under the
same handle.

A result is **traced** when its rows are rows of the table: `source_row`
is added to the query, and the citation's locator names those rows. A
**computed** result rests on the whole table: one from an aggregate,
`DISTINCT`, `GROUP BY`, a join of the table to itself, a window (a rank) or
any subquery ("above the average"), since a reader could not check it from
the rows returned alone. Its locator spans every row.

## Rules that are easy to break

- **The model's statement is untrusted.** Four guards, each enough on its
  own for what it covers:
  1. *The check.* It is parsed with sqlglot as PostgreSQL, and must be one
     `SELECT` over exactly one extracted table: on the table path, the
     one the model was shown, so the citation's sheet is always the
     sheet the figures came from. Every node of the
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
- **A refused or failed query is not an error.** The answer goes on from
  the passages as they were, and the reason goes to the log.
- **`source_row` belongs to the table.** No header gets it as a name, and a
  query that names a column `_source_row` is refused, since that alias is
  the one the traced rows are read from.
- **Every table gets its grant when it is made.** `table_reader` has
  `USAGE` on the schema from the migration and `SELECT` on each table from
  `extract_spreadsheet`. A table made another way cannot be queried.

## Key decisions

- **Real tables, not JSON** (ADR 3): the model writes plain SQL, and
  Postgres types, sorts and sums.
- **A query reads one table.** A join across sheets would need a locator
  for each, and a citation has one.
- **The table path is fixed, not a tool the model chooses.** Whether to
  query is decided by retrieval: the best passage is a table, or it is
  not. The model is asked twice, once for the query and once for the
  answer, so the stream adds a `querying` step.
- **The role exists outside the migration's control.** Roles belong to the
  cluster, so the migration creates `table_reader` only if it is missing
  and never drops it. The user that runs the API must be able to `SET
  ROLE` to it: compose's init script grants that to `app`.

## Known costs and limits

- **A query reads one table only**, so a question that needs two sheets is
  answered from the first one's passage.
- **Arabic text is compared as stored.** Search folds diacritics and
  hamza forms; SQL does not. A question spelling `اربد` finds the table,
  but a `WHERE` on `إربد` in a row the model was not shown matches
  nothing, and the answer is a refusal.
- **A sheet citation's snippet starts in English** ("Rows of sheet …"),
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

The fixture spreadsheet is `tests/fixtures/regional-figures.xlsx`, made by
`tests/fixtures/make_spreadsheet.py`.
