# Ingestion

`app/ingestion/`: reading a PDF into documents, pages, chunks and
embeddings, in three stages that each run on their own, and keeping
documents whose text extracts badly out of the corpus (ADR 8).

## What it owns

- The tables `document`, `page`, `chunk` and `embedding`. Only ingestion
  writes them.
- The ingestion command, `python -m app.ingestion`. It has no routes:
  documents are ingested by a person at a shell, not over HTTP.
- The embedder, the one object that runs the embedding model.
  [Retrieval](retrieval.md) embeds the question with the same one, and
  reads the tables.

## The modules

| Module | Holds |
| ------ | ----- |
| `models.py` | The four tables |
| `extract.py` | Stage one: a PDF into a document row and a row per page, each page graded |
| `grade.py` | The extraction grade of a page: `grade_page`, a pure function |
| `text.py` | Text as search sees it: `normalise`, `split_scripts`, `chunk_language`, `FullTextConfigurations`. Retrieval uses the same ones |
| `chunk.py` | Stage two: each page's text into chunks, each tagged with its language and indexed for full-text search |
| `embed.py` | Stage three: an embedding for each chunk that has none under the model in use |
| `embedder.py` | The `Embedder` interface, the sentence-transformers one, `EmbedderDep` |
| `__main__.py` | The command: one sub-command per stage |

There is no `router.py` or `service.py`: the stages are the service, and
the command is their only caller.

## The command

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
either, run `chunk` and `embed` again: until then questions are parsed one
way and chunks were indexed another.

What running a stage again does:

| Stage | Reads | Running it again |
| ----- | ----- | ---------------- |
| `extract` | The PDF | Keeps the document's id, replaces its pages. The chunks and embeddings of the old pages go with them |
| `chunk` | The stored pages | Replaces the chunks. Their embeddings go with them. The PDF is not read |
| `embed` | The stored chunks | Embeds only chunks with no embedding under the configured model. Pages and chunks are not touched |

So a changed chunk size costs `chunk` and `embed`, and a second embedding
model costs `embed` alone.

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
| `page_id` | Exactly one page (ADR 1). Deleting a page deletes its chunks |
| `start_offset`, `end_offset` | Character offsets: `text` is `page.text[start_offset:end_offset]` |
| `text` | |
| `heading` | The nearest heading at or before the chunk, possibly from an earlier page |
| `language` | `ar`, `en` or `mixed` (a check constraint), by the script of its words: mixed when each script has at least a fifth of them. A chunk with no words, only figures, is `en` |
| `search_vector` | The normalised text as full-text search sees it: its Arabic words under the Arabic configuration, the rest under the English one. Written by the chunk stage, in SQL |

`embedding`

| Field | Notes |
| ----- | ----- |
| `chunk_id`, `model` | Together the primary key (ADR 4). Deleting a chunk deletes its embeddings |
| `vector` | 1024 dimensions, unit length |

Indexes:

- `page (document_id, number)`, unique: one row per physical page, and
  the lookup of a document's pages in order.
- `chunk (page_id)`: the chunks of a page, for replacing them and for the
  cascade.
- `chunk (search_vector)` with GIN: the full-text search of
  [retrieval](retrieval.md).
- `embedding (vector)` with HNSW and cosine distance, **only for rows
  where `model = 'BAAI/bge-m3'`**: the nearest-neighbour search of
  retrieval. One index per model, because vectors of two models must not
  be neighbours in one graph (ADR 4).

Sheets, which the spec's data model has, are not here yet: they are left
to the ticket that first uses them.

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
  The thresholds (20 letters, 97%, three reversed words) are not tuned on
  the corpus yet; ticket 07 runs the grader over candidate documents.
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
  the grade does not see it. Found while making the fixture; not yet
  measured on real government PDFs (ticket 07).
- **A page that is only a picture fails as scanned**, a full-page chart
  or photograph too, and takes its document out of the corpus.
- **The migration that added the grade graded stored pages from their
  text alone**, with no PDF at hand: a scanned page stored before it is
  `empty`. Re-extract a document to grade it fully.
- **Only the BGE-M3 embeddings have an index.** A search under any other
  model reads every embedding of that model. A second model needs its own
  partial index, in a migration.
- **A PDF with no text layer grades as scanned** when its pages are
  pictures; one with pages that have neither text nor pictures is empty,
  passes, and has no chunks.
- **An encrypted PDF fails** with PyMuPDF's error, and nothing is stored.
- **No limit on a PDF's size or page count.** The file is read whole into
  memory and its pages are written in one transaction. The file is one a
  person chose; a limit belongs with the step that downloads files from
  their origin.
- **Tables and images in a PDF are not read as such.** A table's cells
  come out as whatever text blocks PyMuPDF finds.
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
  uses the configurations the settings name.

The embedding model is replaced by a deterministic one
(`HashingEmbedder` in `tests/helpers.py`). No test loads the real model.
