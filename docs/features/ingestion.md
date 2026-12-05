# Ingestion

`app/ingestion/`: reading a PDF into documents, pages, chunks and
embeddings, in three stages that each run on their own.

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
| `extract.py` | Stage one: a PDF into a document row and a row per page |
| `chunk.py` | Stage two: each page's text into chunks |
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
`131 chunks`, `131 embeddings`).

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
| `label` | The page label, `iv` or `12`. Null when the PDF defines none |
| `text` | Paragraphs separated by a blank line |

`chunk`

| Field | Notes |
| ----- | ----- |
| `page_id` | Exactly one page (ADR 1). Deleting a page deletes its chunks |
| `start_offset`, `end_offset` | Character offsets: `text` is `page.text[start_offset:end_offset]` |
| `text` | |
| `heading` | The nearest heading at or before the chunk, possibly from an earlier page |
| `search_vector` | The text as full-text search sees it: `to_tsvector('english', text)`. Postgres computes and stores it; nothing writes it |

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

Columns the spec's data model has that are not here yet, each left to the
ticket that first uses it: the normalised text and the extraction grade of
a page, the language of a chunk, and sheets.

## Rules that are easy to break

- **A chunk never leaves its page.** `split_page` is given one page's text
  and nothing else, so it cannot. A chunk across two pages would have no
  single page to cite (ADR 1).
- **A chunk's offsets index the stored page text.** `chunk.text` must
  equal `page.text[start_offset:end_offset]`. Anything that rewrites
  `page.text` (normalisation, say) has to re-run `chunk`.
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
- **A chunk's search vector is never set from Python.** It is a generated
  column: Postgres makes it from `text` on every insert and update. The
  configuration it is made under, `SEARCH_CONFIGURATION`, is also the one
  retrieval parses a question under; changing it is a migration that
  rebuilds the column.

## Key decisions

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

- **Chunk size is an estimate that holds for English only.** A chunk is
  at most 1600 characters, taken as 400 tokens at 4 characters each.
  Counted with BGE-M3's tokenizer: the English fixture has 4.31
  characters per token (its largest chunk, 1363 characters, is 313
  tokens); 1600 characters of unvocalised Arabic sentences are 513
  tokens (3.12 per token), and of fully vocalised Arabic 1295 tokens
  (1.24). An Arabic chunk can therefore pass both the 400 aimed at and
  the 512 the smaller embedding model reads, before the titles and
  heading are added. Lower the figure, or count tokens, before ingesting
  Arabic.
- **Every chunk's search vector is made under the English
  configuration**, an Arabic chunk's too: chunks do not carry their
  language yet. Arabic words are stored as written, with no stemming and
  no stop words removed.
- **Only the BGE-M3 embeddings have an index.** A search under any other
  model reads every embedding of that model. A second model needs its own
  partial index, in a migration.
- **A PDF with no text layer gives empty pages**, and so no chunks.
  Nothing reports it yet; the extraction grade will.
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

`tests/ingestion/`, with the English fixture PDF
`tests/fixtures/english-report.pdf` (`make_english_report.py` beside it
wrote the file and says what is on which page):

- `test_stages.py` calls the three stages as the command does, against
  the real database: what each stores (a chunk's search vector
  included), what running each again changes and does not, working on
  one of two documents, a file that is not a PDF, an embedding model of
  the wrong size.
- `test_split.py`, unit tests of the cutting and the headings, in Arabic
  and English. They assert what holds wherever a cut falls (nothing but
  whitespace is lost, no chunk is over the limit, a cut is at the best
  boundary on offer), never the offsets themselves.
- `test_command.py` runs `main()` with the arguments a person would type.

The embedding model is replaced by a deterministic one
(`HashingEmbedder` in `tests/helpers.py`). No test loads the real model.
