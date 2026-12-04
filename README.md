# Bilingual Doc Agent — API

A regulator holds thousands of Arabic and English PDFs and spreadsheets
(regulations, annual reports, circulars), and staff lose hours hunting for
answers in them. This agent lets them ask in Arabic or English and answers in
the same language, with citations to the exact document and page. It runs on
the customer's own infrastructure, including fully offline with a local model,
because the data can't leave the country.

This repository is the FastAPI service; the web UI lives in its own repository.

## Tooling

- [uv](https://docs.astral.sh/uv/) — dependency and environment management
- [ruff](https://docs.astral.sh/ruff/) — linting and formatting
- [ty](https://docs.astral.sh/ty/) — type checking

## Getting started

From this `api/` directory:

```bash
uv sync
cp .env.example .env   # then set DATABASE_URL in it
uv run fastapi dev
```

The app needs a Postgres 16 or later with the
[pgvector](https://github.com/pgvector/pgvector) extension available, and
refuses to start when it cannot connect to it. The `pgvector/pgvector:pg16`
image is one; point `DATABASE_URL` at it.

The API runs at http://127.0.0.1:8000 and interactive docs at http://127.0.0.1:8000/docs.

## Configuration

Settings are read from environment variables, falling back to `api/.env`; see
`.env.example` for every variable. `FASTAPI_DEBUG` is the one switch between
development and production behaviour, and production is the default: without
`FASTAPI_DEBUG=true` the app refuses to start unless `FASTAPI_ALLOWED_HOSTS` is
set, serves no interactive docs, redirects HTTP to HTTPS, and only allows the
CORS origins you list.

### Running in production

```bash
uv run fastapi run --forwarded-allow-ips=<proxy ip>
```

Behind a TLS-terminating proxy the server must trust the proxy's
`X-Forwarded-Proto` header, otherwise the HTTPS redirect loops forever.
`--forwarded-allow-ips` (or a real `FORWARDED_ALLOW_IPS` environment variable;
it is not read from `.env`) names the proxy to trust.

## Development

```bash
uv run pre-commit install  # once per checkout: run the checks before each commit
uv run ruff check .        # lint
uv run ruff format .       # format
uv run ty check            # type check
uv run pytest              # tests; add --cov for coverage and its minimum
```

The tests need a Postgres with pgvector too: `TEST_DATABASE_URL`, or
`DATABASE_URL` when that is not set. They create a database of their own on
that server and drop it afterwards, so development data is never touched. See
[docs/concepts/testing.md](docs/concepts/testing.md).
