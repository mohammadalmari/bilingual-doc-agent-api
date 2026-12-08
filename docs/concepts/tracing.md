# Tracing

## What is this?

When `FASTAPI_TRACING` is on, each question sent to `POST /questions` is one
trace in a self-hosted Langfuse:

- the trace's root is the question, with its answer or its failure;
- under it are the agent's graph steps and every call of the chat model,
  with each call's tokens and cost;
- the tool steps (`search_documents`, `query_table`) are there, and under a
  search, its retrieval and re-ranking.

The trace's latency is the question's. Running it is in the
[README](../../README.md#tracing).

## Why

- **Why optional?** Self-hosted Langfuse is six containers and about 3 GB
  of memory. On the machine the local model runs on, that memory competes
  with the model's.
- **Why self-hosted?** A trace holds the question and the passages it was
  answered from. `LANGFUSE_BASE_URL` defaults to this machine, never to
  Langfuse's cloud.
- **Why not read cost from Langfuse in the evals?** That would need a
  Langfuse in CI. The harness counts tokens itself and prices them from
  `evals/prices.toml` (ADR 6). Tracing prices from the same table, so a
  question costs the same in both places.

## Where the code is

| What | Where |
| ---- | ----- |
| The switch, the keys, the address | `app/core/settings/tracing.py` |
| The tracer interface; tracing off; `step` | `app/core/tracing.py` |
| Langfuse: the trace, the callback, the cost | `app/core/langfuse.py` |
| One trace per question | `ask` in `app/answering/router.py` |
| Retrieval and re-ranking steps | `retrieve` in `app/retrieval/service.py` |
| Tool steps | `Tools.run` in `app/agent/tools.py` |
| The profile's services | `compose.yaml`, `compose/langfuse-secrets.sh` |

## How it works

- **The route opens the trace.** The lifespan builds one tracer. The route
  opens a trace for each question with `tracer.question` and records how
  it ended with `trace.finish`. The eval harness calls the same answering
  function without a route, so it is never traced.
- **Model calls are recorded by Langfuse's LangChain callback.** The
  callback is put in place through a LangChain configure hook (a context
  variable), not passed in each call's config. Several calls pass
  callbacks of their own (the reply's token counts), and a list passed
  there replaces the callbacks a call would otherwise inherit. Through the
  hook, every run started while the question is answered gets it,
  including the follow-up's rewrite before the graph starts.
- **Retrieval, re-ranking and tool steps are marked where they run,** with
  `step(name, kind)`. Outside a traced question `step` does nothing, so
  the code that calls it does not know whether tracing is on.
- **Cost is sent, not inferred.** Langfuse's own price list does not know
  the newest hosted models or any local model. A local model would show
  no cost rather than zero. So each call's cost is computed from
  `evals/prices.toml` and sent with its tokens. Langfuse uses a cost that
  is sent over its own.
- **A tracer provider of its own.** Langfuse would otherwise register as the
  process's global OpenTelemetry provider. Its own keeps anything else in
  the process from being sent to Langfuse.
- **Off is the class in `app/core/tracing.py`, which does nothing.**
  `app.core.langfuse` is imported only when tracing is on. A test checks
  in a fresh interpreter that tracing off loads no Langfuse module, and
  that the eval harness does not either.

## What a first-time reader should know

- **Spans go out in batches from a background thread.** With Langfuse
  down, questions are answered and their traces are lost. Stopping the
  app waits out the last flush, off the event loop.
- **A question refused before the model is asked** (no passage at the
  threshold) has no model call, so its trace has no cost.
- **The cost is an upper bound,** as the eval harness's is. Input tokens
  served from the provider's prompt cache are priced at the full input
  rate.
- **The tests send traces to an in-memory exporter,** not to Langfuse
  (`tests/agent/test_tracing.py`). They check what would be sent:
  - one trace per question;
  - its steps;
  - its tokens and cost;
  - zero cost for a local model.

  Langfuse itself was checked by hand, once, with the profile running and
  one question to the hosted model. That one trace had:
  - 17 observations;
  - tokens that summed to the answer's;
  - a cost of $0.066 from the price table;
  - a latency of 22.7 s.

  No local model was asked live; its zero cost rests on the tests.
- **The profile's secrets are made once.** Langfuse's volumes keep the
  secrets they were first started with. To change them, remove the volumes
  (`docker compose --profile tracing down -v`) and the file, then run
  the script again.
