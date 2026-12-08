# Ingestion

`app/ingestion/`: the sources manifest and the documents it lists,
downloaded and checked, graded, and read into documents, pages, chunks and
embeddings in three stages that each run on their own, keeping documents
whose text extracts badly out of the corpus (ADR 8).

## What it owns

- The sources manifest, `sources/manifest.toml`, and the sources list
  generated from it, `sources/SOURCES.md`.
- The downloaded documents, in `data/raw/` (`FASTAPI_SOURCES_DIR`), which
  version control ignores.
- The tables `document`, `page`, `sheet`, `extracted_table`, `chunk` and
  `embedding`. Only ingestion writes them. A spreadsheet's sheets, their
  extracted tables and the catalogue are [tables](tables.md)' to read and
  explain; their models are here with the rest.
- The ingestion command, `python -m app.ingestion`. It has no routes:
  documents are ingested by a person at a shell, not over HTTP.
- The embedder, the one object that runs the embedding model.
  [Retrieval](retrieval.md) embeds the question with the same one, and
  reads the tables.

## The modules

| Module | Holds |
| ------ | ----- |
| `models.py` | The corpus tables |
| `manifest.py` | The sources manifest: reading and checking it, and the sources list made from it |
| `download.py` | The download step: each document from the mirror or its origin, kept only if its checksum is the manifest's |
| `corpus.py` | The manifest's documents graded (the grader report) and ingested: a PDF through the three stages, a spreadsheet through `extract_spreadsheet` (in `app/tables/`), then `chunk` and `embed` |
| `extract.py` | Stage one: a PDF into a document row and a row per page, each page graded |
| `grade.py` | The extraction grade of a page: `grade_page`, a pure function |
| `text.py` | Text as search sees it: `normalise`, `split_scripts`, `chunk_language`, `FullTextConfigurations`. Retrieval uses the same ones |
| `chunk.py` | Stage two: each page's text into chunks, and each extracted table into one chunk, each tagged with its language and indexed for full-text search; `reindex`, the same chunks indexed again |
| `embed.py` | Stage three: an embedding for each chunk that has none under the model in use |
| `embedder.py` | The `Embedder` interface, the sentence-transformers one, `EmbedderDep`; each model's query and passage prefixes, `with_prefix` |
| `__main__.py` | The command: one sub-command per stage |

There is no `router.py` or `service.py`: the stages are the service, and
the command is their only caller.

## The sources manifest

Every document the corpus may hold is listed in `sources/manifest.toml`,
one `[[document]]` table each:

```toml
[[document]]
id = "wb-jordan-economic-monitor-2024"   # stable for good: citations and eval items use it
kind = "pdf"                             # or "spreadsheet"
title_en = "..."
title_ar = "..."
publisher = "World Bank"
publication_date = 2024-06-01            # Gregorian, a TOML date
origin_url = "https://..."
sha256 = "..."                           # of the file, lower-case hex
licence = "CC BY 3.0 IGO"
licence_url = "https://..."
```

Every field is required, and the manifest is refused whole, before
anything is fetched or stored, if one is missing or cannot be right: an id
that is not lower-case words and digits joined by hyphens, an address that
is not `https://`, a checksum that is not 64 hex digits, a date before 1900
(a Hijri date written as Gregorian), a misspelt field, an id listed twice.

The sources list, `sources/SOURCES.md`, is made from the manifest by
`python -m app.ingestion sources` and is never edited by hand.
`sources --check` says whether it is current, and a test fails when it is
not.

Adding a document: list it with its checksum (`shasum -a 256 file`), run
`download`, then `grade`. If it passes, `ingest --document ID` and
`sources`. If it fails, take it out of the manifest: the corpus is chosen
from documents that pass (ADR 8).

## The command

The documents of the manifest, in the order they are worked on:

```bash
uv run python -m app.ingestion download   # fetch each, check its checksum
uv run python -m app.ingestion grade      # the grader report; stores nothing
uv run python -m app.ingestion ingest     # extract, chunk and embed each
uv run python -m app.ingestion sources    # write sources/SOURCES.md
```

`download`, `grade` and `ingest` take `--document ID` to work on one.

- `download` fetches each document from the mirror
  (`FASTAPI_SOURCES_MIRROR`, an `https://` address or a folder, laid out
  as `<id>.pdf` and `<id>.xlsx`) when one is set and has it, and otherwise
  from its origin. A file already in the folder with the right checksum is
  not fetched again. A file whose checksum is not the manifest's is not
  kept, and the command ends with status 1 and `CHECKSUM MISMATCH` on
  standard error, after trying the other documents. So does a document no
  source has.
- `grade` prints a line per document, `pass (24 pages)` or `FAIL (24
  pages): page 1 is scanned: ...` with every failing page and why, then
  how many pass. A PDF that cannot be opened fails as `not a readable
  PDF`. It reads the files only: nothing is stored.
- `ingest` puts each PDF through `extract`, `chunk` and `embed` with the
  details the manifest gives (a PDF's line says how many tables it has,
  when it has any), and each spreadsheet through
  `extract_spreadsheet`, `chunk` and `embed`; a spreadsheet's line says how
  many sheets and tables it has, and why a sheet has none. It checks
  every file's checksum first and stores nothing if one is missing or
  changed. Its last line says how many embeddings it made and on which
  device (`812 embeddings, on mps:0`).

`grade` and `ingest` refuse a file that is missing or changed since it was
downloaded, and say to run `download`.

One stage at a time, for any PDF:

```bash
uv run python -m app.ingestion extract report.pdf --id report-2023 --title-en "Annual Report 2023"
uv run python -m app.ingestion chunk
uv run python -m app.ingestion embed
```

`extract` also takes `--title-ar`, `--publisher`, `--publication-date`
(`YYYY-MM-DD`) and `--origin-url`, and needs a title in at least one
language. `chunk` and `embed` take `--document ID` to work on one document
instead of all. Each prints what it did (`report-2023: 48 pages`,
`131 chunks`, `131 embeddings`). A document with failing pages is reported
by both `extract` and `chunk`, with each failing page and why:

```text
port-2021: 4 pages, excluded from the corpus: page 2 is unexpected script: only 90% of its letters are Arabic or English; page 3 is reversed: 8 common Arabic words appear reversed, 0 the right way round; page 4 is scanned: images cover 100% of the page and it has 0 letters of text
```

```text
10 chunks
port-2021: excluded from the corpus (page 2 unexpected script, page 3 reversed, page 4 scanned)
```

`chunk` indexes under the full-text configurations the settings name
(`FASTAPI_FULL_TEXT_CONFIGURATION_ARABIC`, `arabic` by default, and
`FASTAPI_FULL_TEXT_CONFIGURATION_ENGLISH`, `english`). After changing
either, run `index`: until then questions are parsed one way and chunks
were indexed another. `index` parses the stored chunks again under the
configured configurations and changes nothing else, so their ids and
embeddings stay; it takes `--document ID` too and says how many chunks it
indexed and under what (`902 chunks indexed under simple (Arabic) and
english (other words)`). Running `chunk` instead would also work, at the
cost of every embedding. **`index` changes what the app searches**: after
indexing under other configurations for a comparison, run it again under
the configured ones, or the app parses questions one way and finds chunks
indexed another, with no error to say so.

What running a stage again does (`ingest` runs all three for its
documents, so the same holds for it):

| Stage | Reads | Running it again |
| ----- | ----- | ---------------- |
| `extract` | The PDF | Keeps the document's id, replaces its pages. The chunks and embeddings of the old pages go with them, and so do the document's cached summaries ([agent](agent.md#the-summary-cache)) |
| `chunk` | The stored pages | Replaces the chunks. Their embeddings go with them. The PDF is not read |
| `index` | The stored chunks | Replaces each chunk's full-text search vector. Chunks and embeddings are not touched |
| `embed` | The stored chunks | Embeds only chunks with no embedding under the configured model. Pages and chunks are not touched |

So a changed chunk size costs `chunk` and `embed`, a second embedding
model costs `embed` alone, and other full-text configurations `index`
alone:

```bash
FASTAPI_EMBEDDING_MODEL=intfloat/multilingual-e5-large uv run python -m app.ingestion embed
FASTAPI_FULL_TEXT_CONFIGURATION_ARABIC=simple uv run python -m app.ingestion index
```

## The tables

Created by the [migrations](../concepts/database.md#migrations), which
change together with `models.py`.

`document`

| Field | Notes |
| ----- | ----- |
| `id` | The id the sources manifest gives the document. Text, not a number: it must survive re-ingestion, because citations and eval items point at it |
| `title_en`, `title_ar` | At least one is set (a check constraint) |
| `kind` | `pdf` or `spreadsheet` |
| `publisher`, `publication_date`, `origin_url` | Optional. The date is Gregorian |
| `checksum` | SHA-256 of the file the pages were read from |

`page`

| Field | Notes |
| ----- | ----- |
| `document_id` | Deleting a document deletes its pages |
| `number` | The physical page, from 1. Unique per document |
| `label` | The page label, `iv`, `12` or `٣`, after NFKC. Null when the PDF defines none |
| `text` | Paragraphs separated by a blank line, after Unicode NFKC. Shown to people and to the chat model |
| `normalised_text` | The same text as search reads it: see [normalisation](#normalisation) |
| `extraction_grade` | `usable`, `empty`, `scanned`, `unexpected_script` or `reversed` (a check constraint); see [the grade](#the-extraction-grade) |

`chunk`

| Field | Notes |
| ----- | ----- |
| `page_id`, `sheet_id` | Exactly one of the two (ADR 1, a check constraint). Deleting a page or a sheet deletes its chunks |
| `table_id` | The extracted table the chunk describes: always set for a sheet's chunk, and for a page's chunk only when it is a PDF table's |
| `start_offset`, `end_offset` | Character offsets: `text` is `page.text[start_offset:end_offset]`. For a table's chunk, the whole description |
| `text` | |
| `heading` | The nearest heading at or before the chunk, possibly from an earlier page |
| `language` | `ar`, `en` or `mixed` (a check constraint), by the script of its words: mixed when each script has at least a fifth of them. A chunk with no words, only figures, is `en` |
| `search_vector` | The normalised text as full-text search sees it: its Arabic words under the Arabic configuration, the rest under the English one. Written by the chunk stage, in SQL |

`sheet`

| Field | Notes |
| ----- | ----- |
| `document_id` | Deleting a document deletes its sheets |
| `name` | The sheet's name in the workbook. Unique per document |
| `position` | From 1, in the workbook's order. Unique per document |

`extracted_table`, the table catalogue

| Field | Notes |
| ----- | ----- |
| `document_id`, `sheet_id` | One table per sheet at most. Deleting the sheet deletes the row; the table in `extracted` is dropped by extraction |
| `page_id`, `page_position` | Or the PDF page the table is on, and its place among that page's tables, from 1. Exactly one of `sheet_id` and `page_id` is set (a check constraint). Deleting the page deletes the row |
| `name` | The table's name in the `extracted` schema |
| `columns` | JSON: each column's name, the header it came from, and its type |
| `first_row`, `last_row`, `row_count` | The rows the table's rows came from, as the sheet numbers them or, for a PDF table, as the table finder does, and how many |
| `description` | What search and the model read of the table; its chunk's text |

See [tables](tables.md) for how they are made.

`embedding`

| Field | Notes |
| ----- | ----- |
| `chunk_id`, `model` | Together the primary key (ADR 4). Deleting a chunk deletes its embeddings |
| `vector` | 1024 dimensions, unit length |

Indexes:

- `page (document_id, number)`, unique: one row per physical page, and
  the lookup of a document's pages in order.
- `chunk (page_id)` and `chunk (sheet_id)`: the chunks of a page or a
  sheet, for replacing them and for the cascade.
- `sheet (document_id, name)` and `sheet (document_id, position)`, unique;
  `extracted_table (sheet_id)`, `extracted_table (page_id, page_position)`
  and `extracted_table (name)`, unique.
- `chunk (search_vector)` with GIN: the full-text search of
  [retrieval](retrieval.md).
- `embedding (vector)` with HNSW and cosine distance, one **for the rows
  where `model = 'BAAI/bge-m3'`** and one **for those where `model =
  'intfloat/multilingual-e5-large'`**: the nearest-neighbour search of
  retrieval. One index per model, because vectors of two models must not
  be neighbours in one graph (ADR 4), and both models have one so that
  neither is searched exactly while the other is searched approximately.
  On the first ten documents (902 chunks) Postgres scans for both anyway.

A spreadsheet's `document` row has kind `spreadsheet` and no pages: its
text is in its sheets' tables.

## Normalisation

Every page's text is put through Unicode NFKC when it is read, so the text
that is stored, shown and cited is NFKC. Arabic often comes out of a PDF as
presentation forms, one code point for each shape a letter takes, and NFKC
turns each back into its letter; it also makes a no-break space a space and
splits ligatures.

The normalised copy (`normalise` in `text.py`) is what search reads. On top
of NFKC it:

- removes the vowel marks and Quranic annotation signs, and tatweel;
- makes every alef form (with hamza above or below, with madda, wasla) a
  plain alef;
- makes alef maqsura a ya;
- turns Arabic-Indic and Persian digits into Western ones, and the Arabic
  decimal and thousands separators into `.` and `,`.

Each change maps one character to at most one. The page stores the copy
(`normalised_text`); a chunk's search vector is made from the normalised
text of the chunk, and retrieval normalises the question the same way.

## The extraction grade

`grade_page` judges one page from its text and the share of its area that
images cover. Checked in this order:

| Grade | When | Passes |
| ----- | ---- | ------ |
| `scanned` | Fewer than 20 letters, and images cover at least half the page | No |
| `empty` | No letters, and no picture covering the page: a blank page | Yes |
| `usable` | Fewer than 20 letters: too little to judge | Yes |
| `unexpected_script` | Less than 97% of the letters are Arabic or ASCII Latin. Accented Latin (Arabic read as Latin-1), private-use characters and other scripts count against it | No |
| `reversed` | At least three of twelve common Arabic words (`في`, `من`, `التي`, ...) appear spelt backwards, and more often than the right way round | No |
| `usable` | Otherwise | Yes |

A document with one failing page is kept out of the corpus whole: its
pages are stored with their grades, so what failed can be looked up, but
`chunk` makes no chunks of it, and so nothing can find it.

## Rules that are easy to break

- **A document's id is the manifest's id, and ingesting it again keeps
  it.** `extract` and `extract_spreadsheet` update the row in place and
  replace its pages or sheets, so citations and eval items still point at it; other documents
  are not read or written.
- **The publication date comes from the manifest**, never from the
  document. It is what retrieval's date range filters on.
- **Only a verified file is read.** `grade` and `ingest` hash the file
  against the manifest before reading it; `download` writes to a
  `.part` file beside the final name and renames it into place only once
  its checksum is right, so the folder never holds an unverified file.
- **The sources list is generated.** Edit the manifest and run `sources`.
- **Every request `download` sends, redirects included, is checked before
  it goes**: `https` only, and never to `localhost` or an address that is
  not public (`_check_hop`). Origins redirect, so redirects are followed,
  at most five; a publisher's server must not be able to send this
  machine to its own network or the cloud metadata service. The checksum
  would stop a swapped file, not the request.
- **A download has 15 minutes in all**, besides 60 seconds for each
  connect and read: a server that sends a byte a minute never trips the
  second.

- **A chunk never leaves its page.** `split_page` is given one page's text
  and nothing else, so it cannot. A chunk across two pages would have no
  single page to cite (ADR 1).
- **A chunk's offsets index the stored page text**, the NFKC text, not
  the normalised copy. `chunk.text` must equal
  `page.text[start_offset:end_offset]`. Normalising can drop characters,
  so offsets into the copy would be different numbers. Anything that
  rewrites `page.text` has to re-run `chunk`.
- **A document is kept out of the corpus by having no chunks.** `chunk`
  checks every page's grade before it makes any; `extract` deletes the old
  pages, and with them their chunks, before storing new ones. Retrieval
  reads only chunks, so nothing else has to know about grades. A chunk
  put in any other way would bypass this.
- **Chunks and questions are normalised and split by the same functions**,
  `normalise` and `split_scripts` in `text.py`. A change to either means
  running `chunk` again.
- **A model trained with prefixes is given them, by kind.**
  multilingual-e5 expects `query: ` before a question and `passage: `
  before a chunk, and retrieves worse without them; BGE-M3 takes none.
  `Embedder.embed` takes `kind` (`query` or `passage`), the embed stage
  passes `passage` and retrieval `query`, and `PREFIXES` in `embedder.py`
  holds each model's, by its exact name. A model not there gets none: the
  other sizes of e5 are not 1024-dimensional, and its `-instruct` variant
  prefixes a question with an instruction instead. A prefix changes every
  vector, so a change to one means deleting that model's embeddings and
  running `embed` again.
- **The app never downloads the embedding model, and loads it by folder,
  not by name.** The app builds its embedder with `download=False`; only
  the command may fetch weights. A first question would otherwise start a
  download of 2.3 GB inside a request. Without the weights a question
  ends in an `error` event, and the log names the model and the command
  that fetches it.
  The first version passed the model's name with `local_files_only=True`.
  That is not enough: for weights stored as a `.bin`, transformers starts
  a thread that asks the Hub for a converted copy whatever that flag
  says, and a question made five requests to huggingface.co. Given the
  snapshot's folder instead, it only reads files.
  The folder is found with `try_to_load_from_cache`, which reads the
  cache and nothing else. `hf_hub_download` with `local_files_only=True`,
  used before it, still builds a request's headers, and huggingface_hub
  (2.6) fetches a list from the Hub to build them, unless it fetched one
  in the last day. A question then went to huggingface.co on a machine
  without that recent copy, such as CI.
- **The command sets `DISABLE_SAFETENSORS_CONVERSION`.** The same thread,
  in the command, downloaded a second copy of BGE-M3 (`model.safetensors`,
  2.2 GB, from a conversion pull request) that nothing here loads.
- **The embedder blocks.** `embed` computes for as long as the model
  takes. Async code calls it through `asyncify`, never directly.
- **A stage commits its own work.** The stages are called with a session
  and commit: per document for `extract` and `chunk`, per batch of 32 for
  `embed`, so that an interrupted `embed` keeps what it finished.
- **Change `models.py` and the migrations together**, indexes included.
  `tests/core/test_migrations.py` fails when they differ.
- **A chunk's search vector is made in SQL, from values bound by the chunk
  stage** (`search_vector` in `chunk.py`): `to_tsvector` of the Arabic
  part under the Arabic configuration, joined with `to_tsvector` of the
  rest under the English one. The configurations are bound as values and
  cast to `regconfig`, never written into the statement. They must be the
  ones retrieval parses a question under: both read the settings.

## Key decisions

- **The manifest is TOML.** It is written by hand, holds Arabic titles
  and has dates: TOML has a date type and comments, and Python reads it
  without a dependency. JSON has neither comments nor dates; YAML needs a
  library and reads `2024-03-01` and `no` in ways that surprise.
- **The mirror is tried before the origin, and a mismatch is not retried
  elsewhere.** The mirror exists for when an origin stops working, and is
  ours, so it is read first. A file that does not match means something
  changed that a person must look at; quietly taking the other source's
  copy would hide it.
- **A failing document is still ingested, and stays out of the corpus by
  having no chunks**, as `extract` has always done: its pages can be
  looked up. `grade` is how to find out before ingesting.
- **The licence is in the manifest and the sources list, not the
  database.** Nothing that answers needs it.

- **Documents that extract badly are excluded, not repaired.** ADR 8.
- **Arabic words are indexed under the Arabic configuration and every
  other word under the English one, whatever the chunk's language.** The
  chunk's text is split by script (`split_scripts`) and each part parsed
  under its own configuration. The alternative, the whole chunk under one
  configuration chosen by its language tag, stems English names in an
  Arabic chunk with the Arabic stemmer and keeps "the" as a term; a mixed
  chunk would need both, and its English words would then count twice.
  The language tag is stored for a language filter later, not used by
  search.
- **The full-text configurations are settings, so the chunk stage writes
  the search vector.** Until this ticket Postgres computed it as a
  generated column, which cannot read a setting. `simple` can now be
  compared with `arabic` by setting it and running `chunk` again.
- **The grade reads the text, not the fonts.** A missing Unicode mapping
  or text in visual order shows in what comes out, whatever the cause.
  The thresholds (20 letters, 97%, three reversed words) are not tuned.
  Of the World Bank Arabic PDFs tried for the first corpus, the grader
  failed 12 (unexpected script, reversed pages, a scanned page) and
  passed 9; see "Known costs and limits" for what it passes that is
  still wrong.
- **A chunk's size is estimated in tokens from its characters, by
  script.** Counting tokens needs the embedding model's tokenizer, and
  chunks are shared by every model. Measured with BGE-M3's tokenizer
  (multilingual-e5 has the same vocabulary): an Arabic letter is 0.31
  tokens, a vowel mark 1.52, an English letter 0.25, anything else under
  0.2. The estimate uses 1/3, 1.6, 1/4 and 1/5, rounded up, and a chunk is
  at most 400 of them. The old rule, four characters a token, let 1600
  characters of vocalised Arabic (1295 tokens) through as 400.
- **Chunks never span pages, and a page is identified by its physical
  number.** ADR 1.
- **Embeddings are keyed by chunk and model, in one 1024-dimension
  column.** ADR 4.
- **Three stages with the tables between them, not one pipeline.** The
  alternative, one function from PDF to embeddings, redoes extraction to
  try a chunk size and re-chunks to try a model.
- **Re-extraction replaces pages; it does not diff them.** The checksum is
  stored but not used to skip work yet. Comparing page by page would keep
  chunks whose page did not change, at the price of chunks that may no
  longer match their page.
- **A page's text is its text blocks joined by blank lines.** PyMuPDF
  reports a block for what the page sets apart with vertical space, which
  is what a paragraph looks like. Line breaks inside a block are layout
  and become spaces. The alternative, the page's raw text, keeps the
  layout's line breaks and loses the paragraphs.
- **Cuts are made at the best boundary that fits**: between paragraphs;
  inside a paragraph too long on its own, after a sentence (`.`, `!`,
  `?`, `؟`, `…`); then between words; then by length.
- **Headings are found by shape**: a paragraph of at most 80 characters
  that does not end like a sentence. All that is stored of a page is its
  text, so font size is not available. A wrong guess is cheap: the
  heading only prefixes what the embedding model is given.
- **The embedding model is given the document's titles and the heading
  before the chunk's text.** A chunk on its own often does not say which
  report or section it is from. The stored `text` is the chunk alone.
- **The file is opened as a PDF, whatever its name.** PyMuPDF also opens
  text files, images and e-books; without `filetype="pdf"` a text file
  became a one-page "PDF" document.

## Known costs and limits

- **The grade passes Arabic whose lam-alef comes out reversed.** In every
  Arabic PDF of the first corpus the ligature lam-alef is read as alef
  then lam: "خلال" as "خالل", "إصلاح" as "إصالح". In the WDR 2026
  overview "خالل" appears 48 times and "خلال" once; in the Women,
  Business and the Law summary, 14 times and never. PyMuPDF's own
  `get_text` gives the same with or without ligatures preserved, so it is
  the PDFs' font mapping. Full-text search misses those words; the
  embedding model and the chat model read through it, and the five
  Arabic documents answered their test questions with the right page.
  Failing such documents would leave no Arabic World Bank PDF in the
  corpus; repairing the text is what ADR 8 rules out. Left for a
  decision.
- **Running headers can pass reversed.** The WDR 2024 Arabic overview
  has its header reversed on 13 pages; the body reads well, so the
  reversed-word count stays under it. It was left out of the corpus for
  that reason, by eye, not by the grader.

- **A document taken out of the manifest is not taken out of the
  database.** `ingest` only adds and replaces. Delete its row by hand
  (its pages, chunks and embeddings go with it).
- **The mirror is read without credentials.** A private mirror is a
  folder on this machine (a mounted share, a synced bucket) or an address
  that needs none.
- **Some publishers' servers refuse or slow scripted downloads.** The
  mirror is the way round that.
- **A host name is not resolved before it is fetched**, so a public name
  that resolves to a private address is not caught; only addresses
  written as such are, in any form the resolver reads (`127.1`,
  `2130706433`, `0x7f000001`). The origins are the manifest's, which a person
  wrote.
- **A file served differently on every request cannot be listed.** The
  Qatar open-data portal builds its spreadsheet exports on request, and
  two downloads gave two checksums; the World Bank's static file was
  taken instead.

- **Chunk size is an estimate.** On the samples it was fitted to it
  overcounts: plain Arabic by about 11%, vocalised Arabic by about 6%,
  English by about 4%. Text unlike them (tables of figures, other
  scripts) is not measured.
- **Postgres's Arabic stemmer is uneven.** "السائقين" and "سائق" are one
  term, and so are "الحافلات" and "حافلة"; "حافلات" without the article is
  another. "وزارة" loses its first letter as if it were the conjunction.
  Whether `simple` does better on the corpus is for the eval harness.
- **PyMuPDF reads Western digits inside an Arabic line in the wrong
  place.** A line comes back as runs, and the run before a number is put
  after it; a number with punctuation against it can come back reversed
  ("2021،" read as "1202"). The words themselves are right, so search
  finds them, but the stored text of such a line reads out of order, and
  the grade does not see it. Every Arabic PDF of the first corpus has
  such lines: "32% من الشركات" comes out with the figure at the end of
  the clause.
- **A page that is only a picture fails as scanned**, a full-page chart
  or photograph too, and takes its document out of the corpus.
- **The migration that added the grade graded stored pages from their
  text alone**, with no PDF at hand: a scanned page stored before it is
  `empty`. Re-extract a document to grade it fully.
- **Only the BGE-M3 and multilingual-e5-large embeddings have an
  index.** A search under any other model reads every embedding of that
  model. A third model needs its own partial index, in a migration.
- **A PDF with no text layer grades as scanned** when its pages are
  pictures; one with pages that have neither text nor pictures is empty,
  passes, and has no chunks.
- **An encrypted PDF fails** with PyMuPDF's error, and nothing is stored.
- **`download` refuses a file over 200 MB; nothing else limits a PDF's
  size or page count.** `extract` reads the file whole into memory and
  writes its pages in one transaction. The files are ones the manifest
  pins by checksum, which a person chose.
- **Images in a PDF are not read.** A table PyMuPDF's table finder finds
  is read twice: as an extracted table (see [tables](tables.md#from-a-pdf-page-to-a-table))
  and, like the rest of the page, as text blocks in the page's text.
- **The first `embed` downloads the model's weights** (about 2.3 GB for
  BGE-M3) into the Hugging Face cache. An interrupted download starts
  again from nothing.

## Tests

`tests/ingestion/`, with the fixture PDFs in `tests/fixtures/`: the
English report (`make_english_report.py`), and an Arabic report that
extracts well and a broken Arabic report, one page of it good, the others
unmapped glyphs, reversed text and a scan (`make_arabic_reports.py`).
Each script wrote its files and says what is on which page.

- `test_stages.py` calls the three stages as the command does, against
  the real database: what each stores (a chunk's search vector
  included), what running each again changes and does not, working on
  one of two documents, a file that is not a PDF, an embedding model of
  the wrong size. For Arabic: text stored after NFKC, raw text beside its
  normalised copy, the grades and report of the broken document, no
  chunks for it, language tags, and Arabic stemming in the search vector.
- `test_grade.py` and `test_text.py`, unit tests of the grade (each way
  to pass and to fail) and of normalisation, language tags and the split
  by script.
- `test_split.py`, unit tests of the cutting and the headings, in Arabic
  and English. They assert what holds wherever a cut falls (nothing but
  whitespace is lost, no chunk is over the limit, a cut is at the best
  boundary on offer), never the offsets themselves.
- `test_command.py` runs `main()` with the arguments a person would type,
  the report of an excluded document included, and checks that `chunk`
  uses the configurations the settings name, and that `index` parses the
  chunks again under others, one document or all, keeping the chunks and
  their embeddings.
- `test_embedder.py`, unit tests of the prefixes: e5's for a question and
  a chunk, in Arabic and English, none for BGE-M3 or a model not in the
  table, and the sentence-transformers embedder giving the model the
  prefixed texts. `test_stages.py` checks the embed stage embeds chunks as
  passages, and `tests/retrieval/` that a question is embedded as a query.
- `test_manifest.py`, unit tests of the manifest (each field it must have,
  each value it refuses) and the sources list, and a check that the
  committed `SOURCES.md` is the one the committed manifest generates.
- `test_sources.py` runs `download`, `grade`, `ingest` and `sources` from
  a manifest of the fixture PDFs, with the internet replaced by an
  `httpx.MockTransport` that serves them: a checksum mismatch, a mirror
  folder and a mirror address, the grader report, re-ingesting one
  document beside another, the date filter, a spreadsheet ingested into
  its tables, chunks and embeddings.

The embedding model is replaced by a deterministic one
(`HashingEmbedder` in `tests/helpers.py`), which records the kind of
each call. No test loads the real model.
