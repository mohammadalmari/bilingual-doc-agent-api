---
name: testing
description: How tests are written and organised in this repo - the pytest setup, the shared fixtures, and the rules every test follows. Use when writing, changing or reviewing tests, when fixing a bug, or when setting up test infrastructure.
---

# Testing

Tests here are written to catch a broken feature, not to confirm a finished
one. A test written after the code, to agree with it, passes whether or not
the feature works. Every rule below is a guard against that.

## What a test may assert on

Only behaviour visible from outside: the HTTP response, the events a question
produces, what is in the database afterwards, the verdict of a pure function.

Never chunk boundaries, retrieval scores, SQL text, prompt wording or graph
structure. All of those change under tuning, and a test tied to them fails
when nothing is broken.

Answer quality is not tested. It is measured by the eval harness with real
models and enforced by the gate. A test with a real model in it is an eval in
the wrong place.

## Setup

| What | Where |
| ---- | ----- |
| pytest options | `pytest.toml` |
| Coverage settings and the minimum | `.coveragerc` |
| Shared fixtures | `tests/conftest.py` |
| Request helpers and shared constants | `tests/helpers.py` |
| Tests, in a folder per feature that mirrors `app/` | `tests/core/`, `tests/<feature>/` |
| Fixture documents (short PDFs, one spreadsheet) | `tests/fixtures/` |

If `tests/` does not exist yet, the first test creates this setup. Build it
from [references/setup.md](references/setup.md), which has the config files
and a `conftest.py` that runs against the app as it is.

How the suite works:

- **A folder per feature.** `app/retrieval/` is tested in `tests/retrieval/`.
  Tests are not inside `app/`: that folder is copied whole into the
  production image, and fixtures cross features. A feature folder may have
  its own `conftest.py` for fixtures only it needs.
- **A real Postgres with pgvector.** The database is not mocked. Each run
  creates a database with a random name (one per worker when parallel),
  empties its tables after every test, and drops it at the end, so tests
  can't see each other's data and never touch development data. Which
  server: `TEST_DATABASE_URL` if set, else `DATABASE_URL`, else the app's
  default.
- **Scripted models.** The chat model is replaced by a scripted fake: the
  test says what the model returns. Embedding and re-ranking may be replaced
  by deterministic fakes. Ingestion is real, over the fixture documents.
- **One shared app.** Tests share one app built by `create_app(settings)`. A
  module that needs another, production mode for instance, overrides the
  module-scoped `settings_overrides` fixture and gets its own.
- **Isolated from the machine.** `FASTAPI_*` variables in the shell are
  dropped, the developer's `.env` is ignored, every setting a test asserts on
  is pinned, and log files go to a temporary folder.
- **Random order.** pytest-randomly shuffles the tests on every run. A test
  that only passes after another one is broken.
- **Async.** A module of async tests sets `pytestmark = pytest.mark.anyio`.

## The rules

Writing them:

1. **List the cases before writing code.** The normal path, each way it is
   refused, and each state it must leave behind. The list comes from the
   ticket's acceptance criteria, not from reading the implementation.
2. **Test first for bugs.** A fix starts with a test that fails.
3. **Prove a test can fail.** Break the behaviour once and watch the test go
   red, then restore it. A test that stays green is testing nothing or
   guarding dead code; say which, and remove whichever it is.
4. **One checklist for every endpoint:** success, invalid input, not signed
   in, not found, conflict, what changed in the database. For a streaming
   endpoint, also that the event sequence obeys the stream contract.
5. **Security features get an attack test,** written from the attacker's
   side: the statement that isn't a `SELECT`, the handle the model invented,
   the request without the forwarded login.
6. **Both languages.** Anything that handles text gets an Arabic case and an
   English case, and the cases where they differ: Arabic-Indic digits,
   diacritics, mixed direction.
7. **Isolate tests from the machine.** No dependence on the shell, the
   `.env`, the clock or the network.
8. **Assert on meaning.** Parse events, cookies and headers; don't match
   their text.
9. **Choose the level deliberately.** HTTP for behaviour, unit tests for pure
   logic, and a patch only to simulate a failure.

Keeping the suite small and fast:

10. **One HTTP test per behaviour.** Edge cases go into parametrized unit
    tests on the pure function.
11. **No duplicates.** Name the behaviour no existing test covers before
    adding one.
12. **A time budget:** the full suite under two minutes.

## How a test file reads

- The module docstring says what is covered and at which level: "Unit tests
  for text normalisation. No app, no database."
- A test's name is the behaviour, as a sentence:
  `test_a_question_with_no_relevant_passage_is_refused_without_calling_the_model`.
  Not `test_ask_2`, not `test_refusal_ok`.
- Arrange, act, assert, with a blank line between. One behaviour per test.
- Sections are marked with a comment line: `# --- POST /questions ---`.
- A comment beside a parametrize case says why the case is there, when the
  value alone doesn't.
- Paths and names the client depends on are written out in
  `tests/helpers.py`, not imported from the app: if the API prefix changed
  by accident, the tests should notice.
- Data is made by factory fixtures (`make_document`, `make_conversation`)
  that put rows straight into the database, typed with a `Protocol`. Only
  tests about ingestion ingest.
- Values inside `pytest.mark.parametrize` are the same in every process: no
  random ids, since they become test names and parallel workers must agree.
- A test leaves nothing on the shared app. Dependency overrides are reset
  after each test; anything else is the test's to undo.

## The coverage minimum

CI runs `uv run pytest --cov`. `.coveragerc` counts branches as well as lines
and sets `fail_under`, so the build fails when the tests pass but reach less
of `app/` than the minimum. Lower it only with the reason in the commit
message.

Coverage does not prove that a reached line is checked. A test that calls a
route and asserts nothing still counts, which is why rule 3 stays.

## Commands

```bash
uv run pytest                                  # everything
uv run pytest tests/retrieval                  # one feature
uv run pytest -k "refused"                     # by name
uv run pytest -n auto                          # in parallel
uv run pytest --cov                            # as CI: what no test reaches, and the minimum
uv run pytest --durations=10                   # the slowest tests
uv run pytest -p randomly --randomly-seed=<n>  # repeat a random order
```

With `--cov`, put a folder before the flag (`uv run pytest tests/core --cov`).
A run of one folder may report "below minimum": the minimum is for the whole
suite.

## Before saying the tests are done

- Every case from the list in rule 1 has a test, or a stated reason it
  doesn't.
- Each new test was seen to fail (rule 3). Report which break was used.
- `uv run pytest --cov` passes, as do format, lint and type checks: tests
  are held to the same ruff and ty rules as the app.
