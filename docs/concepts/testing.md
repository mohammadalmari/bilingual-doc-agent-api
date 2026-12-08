# Testing

## What is this?

The tests run against the real app, built by `create_app()` with test
settings, and a real Postgres with pgvector. Each run creates a database of
its own, builds its tables with the app's migrations, empties them after
every test, and drops it at the end. No test loads or calls a real model.

The rules for writing tests are in the
[testing skill](../../.agents/skills/testing/SKILL.md). This page is about
how the suite is set up.

## Why a real database, and why a new one each run?

The database is not mocked because what the later features do (vector
search, full-text search, model-written `SELECT`s) is Postgres behaviour; a
fake would test the fake.

A database with a random name, because the alternative is running in the
one `.env` names. One test that empties tables would then empty the
developer's data. `tests/core/test_database.py` checks that the app under
test is connected to the run's own database and not to the one the URL
names.

## Where the code is

| What | Where |
| ---- | ----- |
| pytest options | `pytest.toml` |
| Coverage settings and the minimum | `.coveragerc` |
| Shared fixtures | `tests/conftest.py` |
| Shared constants, the stand-in embedding model and re-ranker, reading an event stream | `tests/helpers.py` |
| Tests, in a folder per feature that mirrors `app/` | `tests/core/`, `tests/ingestion/`, `tests/retrieval/`, `tests/answering/` |
| The scripted chat model | `tests/answering/conftest.py` |
| Fixture documents, and the scripts that wrote them | `tests/fixtures/` |
| The database CI uses | `.github/workflows/ci.yml` |

## How the tests are set up

### Which server

`TEST_DATABASE_URL` if set, else `DATABASE_URL`, else the app's default;
both are read from the environment or `.env`. The tests connect to the
database that URL names only to run `CREATE DATABASE` and, at the end,
`DROP DATABASE`. Its user needs the right to create databases and to create
the `vector` extension.

With pytest-xdist each worker is its own session, so each creates its own
database.

After creating the database and enabling `vector` in it, the fixtures run
the migrations to the newest one. The tests therefore run against the
schema a deployment has, and a broken migration fails every test.

### One shared app

Building an app opens a connection pool, so the tests share one. A module
that needs another, production mode for instance, overrides the
module-scoped `settings_overrides` fixture and gets an app of its own on
the same database; `tests/core/test_production.py` does.

| Fixture | Gives |
| ------- | ----- |
| `client` | An HTTP client that calls the app in-process, as the web app does: with the service credential the test settings pin |
| `stranger` | The same client without the service credential, for the refusals |
| `app` | The app, for `dependency_overrides` |
| `db` | A session from the app's own factory. Commit what a request should see |
| `settings` | The settings the app was built with |
| `embedder` | The stand-in embedding model, for a test that ingests |
| `reranker` | The stand-in re-ranker, for a test that calls the retrieval function |
| `make_document` | Puts a document in as rows, a page per text, then chunks and embeds it with the real stages. For a test where the text matters, not the file |
| `english_report` | The English fixture PDF put through the three real stages. Gives the document's id |
| `regional_figures` | The fixture spreadsheet's sheets extracted into tables, chunked and embedded by the real stages. Gives the document's id |
| `chat_model` (in `tests/answering/`, `tests/agent/`, `tests/conversations/`) | The scripted chat model the app will use. Set its `script`, for a follow-up its `rewrites`, and for a summary its `summary_notes` |
| `make_conversation` (in `tests/conversations/`) | Puts a conversation in as rows, its turns in order, each cited unless it is a refusal. Gives its thread id |

### Models are stand-ins

- **The embedding model** is `HashingEmbedder`: each word of a text is
  hashed to one of the 1024 dimensions. Texts that share words come out
  near each other, and the same text gives the same vector in every
  process. It is installed for every test.
- **The re-ranker** is `OrderKeepingReranker`: the first text it is
  given scores highest. Retrieval then returns what its two searches and
  their fusion put forward, in their order, so a test of those is not a
  test of a scoring rule made up for the tests. It is installed for every
  test. The app's own re-ranker is tested apart, in
  `tests/retrieval/test_reranker.py`, with the library that runs the
  model replaced.
- **The chat model** is `ScriptedChatModel`: a test lists the sentences
  to write and, for each, a phrase from the document; the model cites the
  passage it was shown that contains the phrase. It streams its reply a
  few characters at a time, as JSON, the way a provider's structured
  output arrives. `answerable` sets the flag it returns, and
  `retry_script` and `retry_answerable` what it says when asked a second
  time. A test that reaches the chat model without scripting it fails
  with a message that says so.

### The fixture PDF

`tests/fixtures/english-report.pdf` is a five-page report of an authority
that does not exist, written for the tests by
`tests/fixtures/make_english_report.py` (run it with
`uv run python -m tests.fixtures.make_english_report` to write the file
again). Its front matter is numbered in roman numerals, so the page the
document calls "1" is physical page 3, and one page is long enough to be
cut into two chunks. It is the only kind of PDF that is committed: files
of the corpus never are.

### The fixture spreadsheet

`tests/fixtures/regional-figures.xlsx`, written by
`tests/fixtures/make_spreadsheet.py`, has three sheets: `Spending`, a
title above an English table with an empty row in it and a figure stored
as text; `المدن`, Arabic headers and Arabic-Indic digits; and `Notes`, one
line of text and no table.

### What is reset after every test

- Dependency overrides on the app.
- Every row of every table, with one `TRUNCATE … RESTART IDENTITY CASCADE`.
  Tables and indexes stay, the extracted tables in the `extracted` schema
  too: a test that lists them filters by its document's name, and
  extracting a spreadsheet again replaces its own.

### Isolated from the machine

`FASTAPI_*` variables in the shell are dropped, the developer's `.env` is
ignored except for the two database URLs, the settings the tests assert on
are pinned, and production-mode log files go to a temporary folder.

## The coverage minimum

`.coveragerc` counts branches as well as lines and fails the run below 90%.
The total was 97.98% when it was set, with 20 tests, and 97.80% with 109.
Coverage shows what no test reaches; it does not show that a reached line
is checked.

## Commands

```bash
uv run pytest                                  # everything
uv run pytest tests/core                       # one folder
uv run pytest -k "health"                      # by name
uv run pytest -n auto                          # in parallel
uv run pytest --cov                            # as CI
uv run pytest -p randomly --randomly-seed=<n>  # repeat a random order
```

## What a first-time reader should know

- **Emptying tables is not free.** Truncating 5 tables of 100 rows took
  11.8 ms (median of 20 runs against a local Postgres 16), against 16.1 ms
  to create a database. It costs nothing today, with no tables; measure
  again when the suite has many.
- **A table a test creates stays until the run ends.** It is emptied, not
  dropped. `leftovers` in `tests/core/test_database.py` is one.
- **One test takes about eight seconds of a twelve-second run**:
  whichever of the two in `tests/answering/test_models.py` runs first
  imports sentence-transformers, and with it torch, to see that the app
  does not download a model. Nothing else imports them.
- **The stand-in embedding model compares whole words**, so for it
  "dinar" and "dinars" have nothing in common, and a text of the
  question's own stop words is the nearest there is. The tests of
  full-text search and of fusion are built on those two facts.
- **The scripted chat model reads the prompt.** It finds the passages by
  the `<passage handle="…">` layout. A change to how passages are shown
  breaks it in one place, `tests/answering/conftest.py`.
- **The order is random** (pytest-randomly). The seed is printed at the
  top of a run that is not `-q`; pass it back to repeat the order.
- **A run that is killed leaves its database behind.** It is named
  `test_<hex>`; drop it by hand.
- **CI uses a service container** with the `pgvector/pgvector` image. A
  plain `postgres` image fails `test_pgvector_is_enabled`.
