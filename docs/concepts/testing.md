# Testing

## What is this?

The tests run against the real app, built by `create_app()` with test
settings, and a real Postgres with pgvector. Each run creates a database of
its own, empties its tables after every test, and drops it at the end.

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
| Shared constants | `tests/helpers.py` |
| Tests, in a folder per feature that mirrors `app/` | `tests/core/` |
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

### One shared app

Building an app opens a connection pool, so the tests share one. A module
that needs another, production mode for instance, overrides the
module-scoped `settings_overrides` fixture and gets an app of its own on
the same database; `tests/core/test_production.py` does.

| Fixture | Gives |
| ------- | ----- |
| `client` | An HTTP client that calls the app in-process |
| `app` | The app, for `dependency_overrides` |
| `db` | A session from the app's own factory. Commit what a request should see |
| `settings` | The settings the app was built with |

### What is reset after every test

- Dependency overrides on the app.
- Every row of every table, with one `TRUNCATE … RESTART IDENTITY CASCADE`.
  Tables and indexes stay.

### Isolated from the machine

`FASTAPI_*` variables in the shell are dropped, the developer's `.env` is
ignored except for the two database URLs, the settings the tests assert on
are pinned, and production-mode log files go to a temporary folder.

## The coverage minimum

`.coveragerc` counts branches as well as lines and fails the run below 90%.
The total was 97.98% when it was set, with 20 tests. Coverage shows what no
test reaches; it does not show that a reached line is checked.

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
- **The order is random** (pytest-randomly). The seed is printed at the
  top of a run that is not `-q`; pass it back to repeat the order.
- **A run that is killed leaves its database behind.** It is named
  `test_<hex>`; drop it by hand.
- **CI uses a service container** with the `pgvector/pgvector` image. A
  plain `postgres` image fails `test_pgvector_is_enabled`.
