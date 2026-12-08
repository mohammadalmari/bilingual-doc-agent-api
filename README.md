# Bilingual Doc Agent — API

A public portfolio demo: an agent that answers questions over 50–200 public
government-style documents in Arabic and English (regulations, annual reports,
circulars; PDFs and spreadsheets). A person asks in Arabic or English and gets
an answer in the same language, with citations to the exact document and page.
It runs with a hosted model or fully offline with a local model, chosen by
configuration.

This repository is the FastAPI service; the web UI lives in its own repository.

## Tooling

- [uv](https://docs.astral.sh/uv/) — dependency and environment management
- [ruff](https://docs.astral.sh/ruff/) — linting and formatting
- [ty](https://docs.astral.sh/ty/) — type checking

The project pins Python 3.14 (`.python-version`). The libraries later work
depends on were checked against it on 2026-12-04, before any was added: torch
2.15.0, pymupdf 2.2, langgraph 1.2.25, sentence-transformers 6.3.0 and
FlagEmbedding 1.4.2 (for BGE-M3 and `bge-reranker-v2-m3`) and openpyxl 3.1.5
installed and imported on 3.14.4 (macOS arm64), and resolved as wheels for
Linux x86_64. The pin was kept.

## Getting started

From this `api/` directory:

```bash
uv sync
cp .env.example .env         # then set DATABASE_URL and ANTHROPIC_API_KEY
uv run alembic upgrade head  # create the tables
uv run fastapi dev
```

The app needs a Postgres 16 or later with the
[pgvector](https://github.com/pgvector/pgvector) extension available, and
refuses to start when it cannot connect to it. The `pgvector/pgvector:pg16`
image is one; point `DATABASE_URL` at it. Installed is not enabled: run
`CREATE EXTENSION vector` once in that database, before the migrations
(see [docs/concepts/database.md](docs/concepts/database.md)).

Questions about a spreadsheet's data run a query the chat model wrote, as
the role `table_reader`, which can read the extracted tables and nothing
else ([docs/features/tables.md](docs/features/tables.md)). The migrations
create it when the user they run as may; otherwise they stop and print what
a superuser must run. The user in `DATABASE_URL` must be able to `SET ROLE
table_reader`: a superuser can; for any other user, as a superuser,
`GRANT table_reader TO <user> WITH INHERIT FALSE, SET TRUE`. Without it a
spreadsheet's questions are answered from the table's description only,
and the log says why.

A question needs something to answer from. The corpus is listed in the
sources manifest, `sources/manifest.toml`, and the documents themselves
are downloaded, never committed (see
[sources/SOURCES.md](sources/SOURCES.md) for what they are and their
licences, and [docs/features/ingestion.md](docs/features/ingestion.md)):

```bash
uv run python -m app.ingestion download   # fetch each, and check its checksum
uv run python -m app.ingestion grade      # which would be in the corpus, and why not
uv run python -m app.ingestion ingest     # read, chunk and embed them
```

Tables in the PDFs are found by PyMuPDF's table finder and can be queried
like a spreadsheet's. To check by hand how the corpus's tables come out,
`uv run python -m app.ingestion review-tables` writes a page showing each
beside its extraction to `data/review/pdf-tables.html` (see
[docs/features/tables.md](docs/features/tables.md#the-review-of-pdf-tables)).

`download` fails, saying which document, when a file is not the one the
manifest lists. When an origin address stops working, point
`FASTAPI_SOURCES_MIRROR` at a copy. On macOS, run `ingest` natively, not
in a container: the embedding model then runs on the GPU, and the last
line of the output says so (`on mps:0`).

Any other PDF can be put in one stage at a time:

```bash
uv run python -m app.ingestion extract report.pdf --id report-2023 --title-en "Annual Report 2023"
uv run python -m app.ingestion chunk
uv run python -m app.ingestion embed
```

After changing a full-text configuration
(`FASTAPI_FULL_TEXT_CONFIGURATION_ARABIC` or `_ENGLISH`),
`uv run python -m app.ingestion index` indexes the stored chunks again
under it, keeping their embeddings. A second embedding model needs only
`embed`, run with `FASTAPI_EMBEDDING_MODEL` naming it.

Arabic and English PDFs both work. A PDF with a page whose text comes out
garbled, reversed or as a picture is kept out of the corpus whole, and
`grade` and `extract` say which page and why.

The first `embed` downloads the embedding model, BGE-M3, about 2.3 GB,
into the Hugging Face cache. The re-ranker, `bge-reranker-v2-m3`, is about
the same size and is fetched once by hand:

```bash
uv run hf download BAAI/bge-reranker-v2-m3
```

The app itself never downloads either: with both on disk, finding the
passages for a question needs no internet connection. A different
re-ranker also needs its refusal threshold in
`FASTAPI_RERANKER_THRESHOLDS`, and its threshold for a summary's document
name in `FASTAPI_DOCUMENT_NAME_THRESHOLDS`, or the app does not start. Then ask:

```bash
curl -N http://127.0.0.1:8000/questions -H 'Authorization: Bearer dev-only-service-token' -H 'Content-Type: application/json' -d '{"question": "What does the report say about leakage?"}'
```

Every route but `/health` answers only the web app, which sends the
service credential `API_SERVICE_TOKEN`; in debug mode it is
`dev-only-service-token`, as above. The answer streams as server-sent events, with a citation to the document
and page for every sentence (see
[docs/features/answering.md](docs/features/answering.md)). The chat model
is Claude by default and needs `ANTHROPIC_API_KEY`; without it the app
starts in debug mode and a question ends in an `error` event.

### The local model

The same questions can be answered by a local model on
[Ollama](https://ollama.com), with no internet connection. Two settings
switch it, and nothing else changes:

```bash
FASTAPI_CHAT_MODEL_PROVIDER=ollama
FASTAPI_CHAT_MODEL=gemma4:e4b
```

With a local model the agent takes the fixed router rather than free tool
choice, unless `FASTAPI_AGENT_MODE` says otherwise: `gemma4:e4b` answered
better with it in the evals, and in half the time. See
[docs/features/agent.md](docs/features/agent.md#known-costs-and-limits).

The tag verified is **`gemma4:e4b`** (6.6 GB), with Ollama 0.40.19 on
macOS: see [docs/features/answering.md](docs/features/answering.md) for
what was run. Pull it once with `ollama pull gemma4:e4b`. Ollama is
looked for at `http://localhost:11434`; `FASTAPI_OLLAMA_BASE_URL` points
elsewhere.

The API runs at http://127.0.0.1:8000 and interactive docs at http://127.0.0.1:8000/docs;
their Authorize button takes the service credential.

## Configuration

Settings are read from environment variables, falling back to `api/.env`; see
`.env.example` for every variable. `FASTAPI_DEBUG` is the one switch between
development and production behaviour, and production is the default: without
`FASTAPI_DEBUG=true` the app refuses to start unless `FASTAPI_ALLOWED_HOSTS`
and `API_SERVICE_TOKEN` are set (the token must not be the development
default), and `ANTHROPIC_API_KEY` too when the chat model is the hosted one;
it serves no interactive docs, redirects HTTP to HTTPS, and only allows the
CORS origins you list.

### Running with compose

One command starts the database, the API, the web app and a TLS proxy in
front of them, with the production settings. The web app is built from its
own repo, checked out beside this one under the same parent folder:

```text
<any folder>/
├── bilingual-doc-agent-api/   this repo: compose.yaml, run from here
└── bilingual-doc-agent-web/   the web app, built by compose
```

```bash
docker compose up --build
```

Then open the chat at `https://localhost:8443` and sign in with
`DEMO_USERNAME` and `DEMO_PASSWORD`. The browser warns about the
certificate until it trusts Caddy's root (below).

**On macOS, start Ollama on the host first** (`ollama serve`, or the
Ollama app), with the model pulled: Docker on macOS has no GPU, so the
local model does not run in a container there (ADR 7). The API reaches it
at `http://host.docker.internal:11434`. On Linux with an NVIDIA GPU, the
`gpu` profile runs Ollama in a container instead; pull the model into it
once:

```bash
OLLAMA_BASE_URL=http://ollama:11434 docker compose --profile gpu up --build
docker compose exec ollama ollama pull gemma4:e4b
```

Compose reads its values from the shell or from `.env`. Every `docker
compose` command needs these five, so put them in `.env`:

- `POSTGRES_PASSWORD`, letters and digits: it goes into a connection
  string.
- `DEMO_USERNAME` and `DEMO_PASSWORD`: the web app's demo login.
- `SESSION_SECRET`, at least 32 characters (`openssl rand -base64 32`):
  signs the web app's session cookie.
- `API_SERVICE_TOKEN`: the credential the web app sends the API with every
  request (`openssl rand -hex 32`). Compose gives the same value to both,
  and the API refuses every request but the health check without it.

The web repo's `.env.example` says more about the last four. It passes
on the chat model's settings
(`FASTAPI_CHAT_MODEL_PROVIDER`, `FASTAPI_CHAT_MODEL`,
`FASTAPI_AGENT_MODE`, `ANTHROPIC_API_KEY`) and the retrieval models' (see the list in
`compose.yaml`). `FASTAPI_DEBUG` and `DATABASE_URL` in `.env` are not
read: the API in compose always runs in production mode, against the
compose database. `OLLAMA_BASE_URL` overrides where Ollama is looked for,
`POSTGRES_PORT` the database's port on this machine (5433),
`HUGGINGFACE_HUB` where the models are on disk (`~/.cache/huggingface/hub`),
and `FASTAPI_SOURCES_DIR` where the downloaded documents are (`data/raw`),
which the API serves to open a citation.

What is configured, and what is not loosened:

- **The browser reaches the web app only.** Caddy serves it at
  `https://localhost:8443`, the one port published, on this machine only.
  The web app checks the demo login and forwards to the API over the
  compose network, at `https://api:8444`: also Caddy, on a port that is
  not published. `api` is a name Caddy answers to on that network; the API
  has no port of its own on the host.
- **HTTPS, both hops.** Caddy's certificates come from its own local
  authority, and the API redirects plain HTTP as it does in production.
  The API listens on 127.0.0.1 inside the network it shares with Caddy, so
  the proxy is the only way in, and the only address whose
  `X-Forwarded-Proto` it trusts. The `caddy-root` service copies the
  authority's root certificate, without its key, into a volume the web app
  reads, and Node trusts it through `NODE_EXTRA_CA_CERTS`. To trust it in
  a browser (add it to the system's or the browser's trusted roots), or to
  ask the API from inside the network the way the web app does:

  ```bash
  docker compose cp caddy:/data/caddy/pki/authorities/local/root.crt caddy-root.crt
  docker compose exec web node -e 'fetch("https://api:8444/health").then(r => r.text()).then(console.log)'
  ```

  The API's HSTS header reaches the web app, not the browser. A browser
  that called the API at `https://localhost:8443` before this layout may
  still hold HSTS for `localhost`, which sends every `http://localhost`
  address, on any port, to HTTPS; clear it in Chrome at
  `chrome://net-internals/#hsts` (delete `localhost`).
- **Allowed hosts** are `api` only, the name the web app asks for.
  **CORS** allows no origin: the browser never calls the API.
- **The documents are mounted read-only** from the sources folder; only
  ingestion, run natively, writes there.
- **The models are mounted read-only** from the host's Hugging Face cache,
  and the API never downloads (`HF_HUB_OFFLINE=1`). They run on CPU in
  the container, which adds seconds to a question on macOS (ADR 7). The
  image installs CPU-only torch, the version in `uv.lock`, from PyTorch's
  own index, so that it does not carry the CUDA libraries.
- **The API logs in as `app`, not as the superuser.** `app` owns the
  database and its tables, and `POSTGRES_PASSWORD` is its password. The
  superuser enables pgvector when the database is first created and then
  has no password: it is reachable only with
  `docker compose exec db psql --username postgres`. `app` may also `SET
  ROLE table_reader`, the role a model-written query runs as, and does not
  inherit it.
- **The proxy has no admin API** (`admin off`): it would listen on
  `localhost:2019`, with no login, in the network the API shares.
- **Every package in the image is checked against a hash**: the lock's,
  and for the CPU torch wheels the two pinned in the `Dockerfile`, which
  stop the build when `uv.lock` moves to another torch.

On Linux without the `gpu` profile, a host Ollama must listen on more than
127.0.0.1 for a container to reach it, and Ollama's API has no login: keep
it off any network others can reach.

The compose database starts empty. A `migrate` container creates the
tables; the corpus is ingested natively, so that embedding uses the GPU
(ADR 7), into the compose database's port, with `POSTGRES_PASSWORD` set
in the shell too:

```bash
docker compose up -d --wait db
DATABASE_URL=postgresql://app:$POSTGRES_PASSWORD@localhost:5433/bilingual_doc_agent uv run alembic upgrade head
DATABASE_URL=postgresql://app:$POSTGRES_PASSWORD@localhost:5433/bilingual_doc_agent uv run python -m app.ingestion ingest
```

The tests and day-to-day development keep using the database `.env`
names; the compose database is for running the app.

A compose volume created before `table_reader` existed has no such role,
since the init script runs only on an empty volume, and the migrations stop
saying so. Create it once, then run the migrations again:

```bash
docker compose exec db psql --username postgres --dbname bilingual_doc_agent -c "CREATE ROLE table_reader NOLOGIN; GRANT table_reader TO app WITH INHERIT FALSE, SET TRUE;"
```

### Tracing

With tracing on, every question is a trace in a self-hosted
[Langfuse](https://langfuse.com). The trace holds the retrieval,
re-ranking, model calls and tool steps, and the question's cost, latency
and tokens. It is off by default. Off, Langfuse is never loaded, nothing is
sent, and none of its services run. Langfuse and the services it needs
(its own Postgres, ClickHouse, Redis and MinIO) start only under the
`tracing` profile.

**Its memory cost.** It needs about 3 GB of memory. Measured with
`docker stats` on macOS (2026-12-08), after one question:
- the Langfuse web service: 0.9–1.4 GB;
- its worker: 0.9 GB;
- ClickHouse: 0.5–0.7 GB;
- the rest: 0.2 GB.

That is beside a local model's own memory: `gemma4:e4b` is 6.6 GB on
disk. Docker Desktop's VM had 7.75 GB here. On a 32 GB machine the two fit,
but they compete. That is why tracing is optional.

The first time, make the profile's secrets. This writes
`compose/langfuse.env`, which is never committed, and prints Langfuse's
sign-in and a project key pair:

```bash
sh compose/langfuse-secrets.sh
```

Put the key pair in `.env` as `LANGFUSE_PUBLIC_KEY` and
`LANGFUSE_SECRET_KEY`. Langfuse creates its project with those keys on its
first start. Then start it with tracing on:

```bash
FASTAPI_TRACING=true docker compose --profile tracing up --build
```

Langfuse is at http://localhost:3000, and its sign-in is the one the script
printed. Only that address is published, and only on this machine; sign-up
is off. To trace the app run natively instead, start only Langfuse and run
the app with `FASTAPI_TRACING=true`. It finds Langfuse at
`http://localhost:3000` unless `LANGFUSE_BASE_URL` says otherwise:

```bash
docker compose --profile tracing up -d langfuse-web langfuse-worker
```

With tracing on and Langfuse down, questions are still answered; their
traces are lost. Each model call's cost comes from `evals/prices.toml`, the
eval harness's table, so a local model's calls cost zero beside their
tokens. A chat model with no entry there is traced without a cost, and the
app says so when it starts. The eval harness does not use tracing (ADR 6).
See [docs/concepts/tracing.md](docs/concepts/tracing.md).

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
uv run alembic upgrade head  # apply the migrations to the database .env names
uv run alembic check         # do the models and that database agree?
uv run python -m app.ingestion sources  # regenerate sources/SOURCES.md after editing the manifest
uv run python -m app.evals run  # score the answers on evals/dataset.toml; asks the hosted models, so it costs money
uv run python -m app.ingestion index  # re-index the chunks for full-text search after changing a configuration
uv run python -m app.evals run --answer-only  # score a chat model on answering alone, with no agent
```

The eval run needs the ingested corpus and the models the app answers with,
and `ANTHROPIC_API_KEY` for its judge. See
[docs/features/evals.md](docs/features/evals.md).

The tests need a Postgres with pgvector too: `TEST_DATABASE_URL`, or
`DATABASE_URL` when that is not set. They create a database of their own on
that server and drop it afterwards, so development data is never touched. See
[docs/concepts/testing.md](docs/concepts/testing.md).
