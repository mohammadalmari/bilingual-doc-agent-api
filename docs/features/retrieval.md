# Retrieval

`app/retrieval/`: finding the passages a question is answered from.

## What it owns

- No tables and no routes. It reads the tables
  [ingestion](ingestion.md) fills.
- The retrieval function, `retrieve`: a question in, the nearest passages
  out. [Answering](answering.md) is its one caller today; whatever
  answers a question later goes through it too.

## The modules

| Module | Holds |
| ------ | ----- |
| `service.py` | `retrieve`, the `Passage` it returns, the one SQL query |

## Rules that are easy to break

- **One path from a question to chunks.** Nothing else queries `chunk` or
  `embedding` to answer a question. A filter added to `retrieve` (one
  document, a date range) then holds for everything that answers.
- **The question is embedded with the model the chunks were embedded
  with, and only that model's rows are searched.** Distances between
  vectors of two models mean nothing, though Postgres will compute them.
  The query's `WHERE embedding.model = :model` is what keeps a second
  model's rows out (ADR 4).
- **A passage carries where it is from**: the document's id and titles,
  the physical page and the page label. The caller makes citations from
  these and never asks the chat model for them (ADR 2).

## Key decisions

- **Vector search only, for now.** Full-text search and re-ranking are
  later tickets; the function's signature does not change when they
  arrive.
- **Cosine distance** (`<=>`), since the embedder returns unit-length
  vectors. `score` is `1 - distance`.
- **The query is written as SQL text**, not built with the ORM: it has to
  keep the shape the per-model index can serve, an equality on `model`
  and an `ORDER BY` on the distance operator alone. It has no part a
  caller can change except the bound parameters.
- **Eight passages** (`PASSAGE_LIMIT`). The number is not tuned; the eval
  harness will set it.

## Known costs and limits

- **No floor on the score.** The nearest eight passages come back however
  far they are, so an unrelated question still gets passages. Deciding
  that nothing is near enough belongs to the refusal ticket.
- **A model other than BGE-M3 is searched without an index**; see
  [ingestion](ingestion.md#known-costs-and-limits).
- **Embedding the question blocks a worker thread** for as long as the
  model takes, once per question. It is not cached.
- **The first question loads the model.** With BGE-M3 on an Apple-silicon
  Mac the first `retrieve` took 12.6 s and the next four 28 to 206 ms,
  against the six chunks of the fixture (one run of five questions, two
  of them Arabic). The model is loaded on first use, not at startup.
- **Not measured yet**: how long a search takes on a corpus of real size.

## Tests

`tests/retrieval/test_retrieve.py` calls `retrieve` as answering does, on
the ingested fixture PDF: the nearest passage is the one about the
question and names its page and label, the limit holds, and embeddings of
another model are not searched. Scores, and the order past the first
passage, are not asserted: they change under tuning.
