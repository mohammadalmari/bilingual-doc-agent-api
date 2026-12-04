# Database

## What is this?

How the app talks to Postgres: one async SQLAlchemy engine per app, opened
when the app starts, and one session per request. The driver is psycopg 3.
Sessions are SQLModel's, so tables can be declared as SQLModel classes when
the first feature needs one; there are none yet.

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

### The health check

`GET /health` runs `SELECT 1` through a request's session and answers 503
when that fails, so a load balancer stops sending requests to an instance
that has lost its database.

## What a first-time reader should know

- **Migrations do not exist yet.** There are no tables. The ticket that adds
  the first one decides how they are created.
- **pgvector must be enabled per database.** `CREATE EXTENSION vector` acts
  on the database it is run in. The app does not run it; the tests run it
  in the database they create. A server with pgvector installed does not
  enable it: a new development database needs `CREATE EXTENSION vector` run
  in it once.
- **The app does not check that pgvector is there at startup.** Only the
  connection is checked.
