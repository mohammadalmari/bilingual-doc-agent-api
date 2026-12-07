# Database

## What is this?

How the app talks to Postgres: one async SQLAlchemy engine per app, opened
when the app starts, and one session per request. The driver is psycopg 3.
Sessions are SQLModel's, and tables are declared as SQLModel classes in the
feature that owns them. Alembic migrations create them.

## Why does the app refuse to start without a database?

Creating an engine does not connect. Without a check, an unreachable
database would show up as a 500 on the first request, after the process had
already been reported as started. The lifespan runs one query, so a wrong
`DATABASE_URL` stops the process with the driver's error instead.

## Where the code is

| What | Where |
| ---- | ----- |
| Engine, session factory, `SessionDep`, the startup check | `app/core/database.py` |
| Opening and closing the engine | The lifespan in `app/main.py` |
| `DATABASE_URL` and how it is read | `app/core/settings/services.py` |
| The health check | `app/core/health.py` |
| Migrations | `alembic.ini`, `migrations/env.py`, `migrations/versions/` |
| The tables | The `models.py` of the feature that owns them, such as `app/ingestion/models.py` |

## How it works

### One engine, opened at startup

The lifespan creates the engine, which owns the connection pool, checks the
connection, and puts the engine and a session factory on `app.state`. At
shutdown it disposes of the engine. The engine is made in the lifespan and
not in `create_app()`: importing `app.main` must not connect, and the pool
belongs to the event loop that serves the requests.

Waiting for a connection gives up after 5 seconds
(`CONNECT_TIMEOUT_SECONDS`). A pooled connection is checked before use, so
one the server closed is replaced instead of failing a request.

A database error is logged with its statement and without the values
bound to it (`hide_parameters`). A question is bound to the full-text
search, and SQLAlchemy prints a failing statement's parameters unless
told not to: what people ask would collect in the error log. The cost is
a harder time reproducing a failed query from the log alone.

### A session per request

A route declares a `SessionDep` parameter and gets a session that is closed
when the request ends.

- **Whoever writes, commits.** The dependency never commits. A session
  closed without a commit rolls back, so a request that fails half-way
  leaves nothing behind.
- **Nothing else reads `app.state`.** `get_session` is the one place that
  does, which is also the one place a test overrides.

### The connection string

`DATABASE_URL` may be `postgresql://…`, `postgres://…` or
`postgresql+psycopg://…`; the first two are rewritten to the third. Tooling
and hosting providers hand out the plain form, and SQLAlchemy would open it
with psycopg2, which is not installed and not async. The value is a secret:
it does not appear when the settings are printed.

### Migrations

```bash
uv run alembic upgrade head                           # bring a database up to date
uv run alembic revision --autogenerate -m "add ..."   # draft one from changed models
```

The tables are created by Alembic, not by the app at startup. The
alternative, `SQLModel.metadata.create_all`, makes missing tables and
never changes an existing one, and the tables here change: a full-text
column was the first, a language per chunk and tables for spreadsheets
come next.

- **The connection string is the app's.** `migrations/env.py` reads
  `DATABASE_URL` through the settings; `alembic.ini` holds none. It
  connects with the same psycopg driver, used synchronously.
- **A model module must be imported in `migrations/env.py`** for
  `--autogenerate` to see its tables.
- **Models and migrations change together.** `uv run alembic check` says
  whether the database `.env` names matches the models, and
  `tests/core/test_migrations.py` does the same for the test database, so
  a model changed without a migration fails the suite.
- **Indexes are declared on the model too**, the vector index included.
  An index that only a migration knows is one `--autogenerate` offers to
  drop: the first version of `0001` had the vector index that way.
- **Read a generated migration before keeping it.** Autogenerate compares
  an index by its name and columns, not by its method or its `WHERE`, and
  does not compare the expression of a generated column: `0002` and the
  `chunk` model each spell `to_tsvector('english', text)`, and nothing
  fails when they differ.
- **Files are numbered**, `0001_corpus_tables.py`, so a listing shows the
  order.
- **The app does not check the schema at startup.** Against a database
  that was not migrated it starts, and a question ends in an `error`
  event.

### The health check

`GET /health` runs `SELECT 1` through a request's session and answers 503
when that fails, so a load balancer stops sending requests to an instance
that has lost its database.

## What a first-time reader should know

- **Enable pgvector before migrating.** The first migration declares a
  `vector` column and fails with `type "vector" does not exist` in a
  database without the extension. The migration does not create it:
  that needs a right the app's database user should not have.
- **pgvector must be enabled per database.** `CREATE EXTENSION vector` acts
  on the database it is run in. The app does not run it; the tests run it
  in the database they create. A server with pgvector installed does not
  enable it: a new development database needs `CREATE EXTENSION vector` run
  in it once. The compose database does it when it is first created, as
  its superuser (`compose/initdb/01-app-role.sh`), and compose's `migrate`
  container then runs the migrations before the API starts.
- **The app does not check that pgvector is there at startup.** Only the
  connection is checked.
- **`table_reader` belongs to the server, not the database.** Roles are
  shared by every database of a server, so the migration that makes the
  `extracted` schema creates the role only if it is missing, and its
  downgrade does not drop it. The app's user must be able to `SET ROLE` to
  it; see the README and [tables](../features/tables.md).
