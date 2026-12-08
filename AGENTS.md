# AGENTS.md

FastAPI service for a bilingual (Arabic/English) document agent that answers
questions with citations to the exact document and page. Setup, configuration
and running are in [README.md](README.md); every environment variable is in
[.env.example](.env.example).

## Constraints

- Arabic and English are equal: answers come back in the language of the
  question, and text handling must not assume left-to-right or ASCII.

## Commands

Use `uv` for everything; never `pip`. Add dependencies with `uv add` (or
`uv add --dev`), not by editing `pyproject.toml`, so `uv.lock` stays in step.

Before finishing a change, all of these must pass (CI and pre-commit run the
same ones):

```bash
uv run ruff format .
uv run ruff check .
uv run ty check
uv run pytest --cov
```

The tests need a Postgres with pgvector: `TEST_DATABASE_URL` in `.env`, or
`DATABASE_URL` when that is not set.

Tables are made by Alembic migrations. A change to a `models.py` comes with a
migration in the same commit (`uv run alembic revision --autogenerate -m
"..."`, then read what it wrote), and `uv run alembic upgrade head` applies
it to the development database.

The corpus is listed in `sources/manifest.toml`. `sources/SOURCES.md` is
generated from it: after editing the manifest, run `uv run python -m
app.ingestion sources`; never edit the list by hand. Downloaded documents
(`data/raw/`) are never committed. `uv run python -m app.ingestion
review-tables` writes a page for checking the PDFs' tables by hand to
`data/review/` (not committed). `uv run python -m app.ingestion index`
indexes the chunks for full-text search again under the configured
configurations without touching chunks or embeddings.

The eval items are in `evals/dataset.toml`. `uv run python -m app.evals run`
scores the answering function on them and writes a run file under
`data/evals/runs/` (not committed). It calls the hosted chat model and the
judge, so it costs money: run it when a change could move the scores, not as
one of the checks above. See [docs/features/evals.md](docs/features/evals.md).

`docker compose up --build` runs the database, the API, the web app (built
from `../bilingual-doc-agent-web`) and a TLS proxy, in production mode; see
the README's "Running with compose". It is for running
the app, not for the tests or development. A new setting the app needs in
compose is passed on in `compose.yaml`'s `x-api-environment`. Tracing in
a self-hosted Langfuse is the optional `tracing` profile, off unless
`FASTAPI_TRACING=true`; `sh compose/langfuse-secrets.sh` makes its secrets
once (README, "Tracing").

Fix the cause of a failure rather than suppressing it. When a suppression is
truly needed, name the rule: `# ty: ignore[rule-name]`, `# noqa: RULE`.

## Code

- **App factory.** Build everything inside `create_app()` in
  [app/main.py](app/main.py), not at import time: tests call it with their own
  settings.
- **Settings.** One `Settings` class, assembled from the modules in
  [app/core/settings/](app/core/settings/). Those modules import only from
  `environment`, never from each other. Read settings through `get_settings()`
  or a `SettingsDep` parameter; tests swap them with
  `app.dependency_overrides[get_settings]`.
- **Database.** One engine per app, opened by the lifespan in
  [app/main.py](app/main.py). Routes get a session through `SessionDep` from
  [app/core/database.py](app/core/database.py) and commit what they write.
- **Production is the default.** `FASTAPI_DEBUG` is the only dev/prod switch;
  don't add another. Don't loosen the security middleware, request size limit,
  allowed hosts or CORS allow-list for convenience.
- **Types.** ty is strict (see [ty.toml](ty.toml)): no bare `list`/`dict`,
  `@override` on overridden methods, no `Any` leaking through.
- **Comments** say why, not what. Keep them short.

## Workflow

A change that alters behaviour goes through these steps, in this order. The
[implement](.agents/skills/implement/SKILL.md) skill has the detail for each;
read it before starting a ticket.

1. **Understand** the ticket: its criteria, and the cases to test.
2. **Implement** it, following the skill for what you are writing.
3. **Check**: format, lint, types (the commands above).
4. **Run it** the way its caller will, and keep the output.
5. **Test** it: one test per case, each seen to fail once.
6. **Review**: a code review and a security review, each by a separate
   agent that has not seen your reasoning. Fix what is real.
7. **Document** it, in the same commit.

Tickets, the glossary and the ADRs live in the workspace folder that holds
this repo: `../.scratch/<feature>/issues/`, `../GLOSSARY.md`, `../docs/adr/`.
Use the glossary's terms in names and docs, and say so before contradicting
an ADR.

## Skills

Read the one that applies before writing. They are in
[.agents/skills](.agents/skills).

| Skill | Read it before |
| ----- | -------------- |
| `implement` | Starting a ticket, feature or fix |
| `fastapi` | Writing routes, dependencies, Pydantic models, streaming |
| `testing` | Writing or changing tests, or fixing a bug |
| `documentation` | Writing docs, or adding a feature, route or setting |
