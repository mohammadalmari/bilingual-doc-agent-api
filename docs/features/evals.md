# Evals

`app/evals/`: scoring the answering function on hand-written eval items.

## What it owns

- No tables and no routes. It reads the tables
  [ingestion](ingestion.md) fills, and asks questions through
  `answer_question`, the [agent](agent.md) `POST /questions` streams
  ([answering](answering.md)), and through `retrieve`
  ([retrieval](retrieval.md)).
- The eval dataset, `evals/dataset.toml`, and the price table,
  `evals/prices.toml`.
- The command `uv run python -m app.evals run`, its run files under
  `data/evals/runs/` and the judge's cache, `data/evals/judgements.json`.
  `data/evals/` is not committed.

## The modules

| Module | Holds |
| ------ | ----- |
| `dataset.py` | `EvalItem`, the expected sources (`PageSource`, `SheetSource`), loading and checking the dataset |
| `scores.py` | Citation recall and precision, percentiles, means: the scores that need no model |
| `judge.py` | The pinned judge, its two rubrics, the judgement cache |
| `prices.py` | Reading the price table, the cost of a question |
| `harness.py` | Asking one item and scoring it; a run of items |
| `report.py` | The run file's format, the summary, the printed table |
| `gate.py` | The gate: the verdict on a run against the baseline, and the pull-request comment |
| `__main__.py` | The command: its options, the checks before a run, writing the file |

## Running it

```bash
uv run python -m app.evals run
uv run python -m app.evals run --chat-model claude-sonnet-5-5 --item ar-wdr-2026-1
uv run python -m app.evals run --agent-mode router
uv run python -m app.evals run --answer-only
```

It needs what the app needs to answer (the database with the corpus
ingested, the embedding model and re-ranker on disk, the chat model's
key) and `ANTHROPIC_API_KEY` for the judge. `--embedding-model`,
`--chat-model`, `--agent-mode`, `--full-text-arabic` and
`--full-text-english` replace the settings for one run, and the run file
records each; `--k` sets how many of retrieval's passages count for
retrieval recall (8 by default, as many as answering uses); `--item`, which
may be repeated, runs only those items; `--output` names the file.
`--answer-only` asks without the agent, for a model that is to answer and
not to call tools: see below. It cannot be given with `--agent-mode`.
Which chat model provider is used is `FASTAPI_CHAT_MODEL_PROVIDER`'s, so a
local model is run as

```bash
FASTAPI_CHAT_MODEL_PROVIDER=ollama FASTAPI_CHAT_MODEL=gemma4:e4b uv run python -m app.evals run --answer-only
```

It prints a table of the items and the summary, and writes the run file.
It ends with status 1 before anything is asked when the dataset does not
check out, the chat model has no price, nothing is embedded with the
embedding model, or the chunks were not indexed under the full-text
configurations; and after writing the file when an item ended in an error.

## The dataset

Each item has an id, a question, an expected answer, its expected sources,
a language (`ar` or `en`), a type (`fact`, `number` or `refusal`) and
whether it is a cross-language question; a follow-up also has the
question asked before it (`previous`). The header of
`evals/dataset.toml` describes each field. It holds 24 items on the first
ten documents of the manifest: five English, five Arabic, four
cross-language (English questions on an Arabic-only report), four
refusals, two in each language, and six follow-ups.

**A follow-up item is asked in two turns.** Its `previous` question is
asked first and not scored; its `question`, which only makes sense after
it ("And what did Jordan do?"), is then asked with that turn as its
conversation, as `POST /questions` asks a follow-up, and only its answer
is scored. The six are four English and two Arabic, two of them in the
other language than the question before (the answer must follow the
follow-up), and one refusal: "What about in Morocco?" after a figure the
report gives only for Egypt.

**An expected source is a list of places, any one of which counts.** The
World Bank publishes some reports in both languages: an answer that cites
the Arabic edition's page has cited the same source as one that cites the
English page. A place is a document's manifest id and a physical page, or
a sheet.

**The dataset is checked when it is read**: ids are unique, every document
is in the manifest, a refusal has no sources and every other item has some,
and the question reads, by the function answering uses to pick the answer's
language, as the language the item names. A mislabelled item would be
scored against the wrong language.

## The scores

Per item, in the run file, and as means in its summary:

| Score | How |
| ----- | --- |
| Answer correctness | The judge: correct 1, partly correct 0.5, incorrect 0 |
| Citation recall | Expected sources with at least one place cited, over expected sources |
| Citation precision | Cited places among any expected source's places, over places cited; none when nothing was cited |
| Support check | The judge, for each cited sentence and passage pair: supported 1, not 0; the mean |
| Retrieval recall at k | Citation recall, of the places of `retrieve`'s top k passages; in the summary also over each slice apart: Arabic, English and cross-language items |
| Refusal accuracy | Refused when it should be, answered when it should be |
| Latency | Seconds from the question to the answer's last event; p50 and p95 |
| Cost | The answer's input and output tokens, priced from `evals/prices.toml` |

## Answer-only runs

**`--answer-only` leaves the agent out.** The question is searched as it
is asked, retrieval's passages go to the answering step under their
handles, and the chat model is asked for the answer and nothing else: no
tool is offered, no route asked for, no table queried. A follow-up is
still rewritten into a standalone question first, by the same model. It
is how ALLaM and Jais are scored: they are not the agent's model (the
spec), and their tool calling is not to be relied on. The run file says
`answer_only: true` and has no `agent_mode`.

A table passage reaches the model as its description, since nothing
queries it, so a question only a table's figures answer is harder here
than through the router.

## The embedding and local-model comparison (provisional)

**Provisional: run on all 24 items of the current dataset, not on the
tuning set**, which does not exist yet (ticket 23 splits the dataset). The
maintainer chose to build the comparison now and run it again on the
tuning set once it exists. Measured on 2026-12-08 on an Apple-silicon Mac
(the embedding model and re-ranker on MPS, Ollama 0.40.21 for the local
models), with the judge as above. The run files are under
`data/evals/runs/t21-*.json` on that machine, which is not committed.

The models compared:

| Model | What was run |
| ----- | ------------ |
| `BAAI/bge-m3` | The default embedding model |
| `intfloat/multilingual-e5-large` | 2.2 GB of safetensors; embedded by the `embed` stage alone over the same 902 chunks (count, ids and text unchanged), with its `query: ` and `passage: ` prefixes ([ingestion](ingestion.md#rules-that-are-easy-to-break)) |
| `gemma4:e4b` | The local model, in router mode and answer-only |
| ALLaM | `hf.co/bartowski/ALLaM-AI_ALLaM-7B-Instruct-preview-GGUF:Q4_K_M`, 4,263,194,400 bytes, a community GGUF of `ALLaM-AI/ALLaM-7B-Instruct-preview`; answer-only |
| Jais | `hf.co/mradermacher/jais-adapted-7b-chat-GGUF:Q4_K_M`, 4,263,157,440 bytes, a community GGUF of `inception42/jais-adapted-7b-chat`; answer-only |

### Retrieval

Retrieval recall at 8, end to end (both legs, fused, re-ranked), with
`gemma4:e4b` in router mode answering:

| Run | Arabic (5) | English (5) | Cross-language (4) |
| --- | ---------- | ----------- | ------------------ |
| BGE-M3, `arabic` | 1.00 | 1.00 | 1.00 |
| multilingual-e5, `arabic` | 1.00 | 1.00 | 1.00 |
| BGE-M3, `simple` for Arabic words | 1.00 | 1.00 | 1.00 |

In all three the expected page is the first passage for every one of the
14 items scored. **The end-to-end numbers cannot tell the options apart
on this dataset**, so each leg was also measured alone, with a one-off
script outside the repo: each item's question through retrieval's own
vector query (`_NEAREST`, 30 rows) or full-text query (`_MATCHING`), and
the rank of the first chunk on an expected page. Mean reciprocal rank,
and the share of items with the expected page first:

| Vector leg alone | Arabic (5) | English (5) | Cross-language (4) |
| ---------------- | ---------- | ----------- | ------------------ |
| BGE-M3 | 1.00, 5 of 5 first | 0.75, 3 of 5 first (ranks 1, 4, 1, 2, 1) | 0.88, 3 of 4 first |
| multilingual-e5 | 0.62, 2 of 5 first (ranks 1, 3, 1, 2, 4) | 0.72, 3 of 5 first (one at rank 12) | 1.00, 4 of 4 first |

| Full-text leg alone, Arabic items | Ranks | Mean reciprocal rank |
| --------------------------------- | ----- | -------------------- |
| `arabic` | 1, 1, 1, 1, 2 | 0.90 |
| `simple` | 1, 1, 1, 1, 2 | 0.90 |

### Answering

Answer correctness overall, then over the answerable items of each slice
(Arabic and English include their follow-ups); the other scores as the
summary gives them. All with BGE-M3 and `arabic`.

| Model | Correctness (Arabic, English, cross-language) | Citation recall | Precision | Support | Refusal accuracy (refusal items refused, answerable refused) | Latency p50 / p95 | Errors |
| ----- | --------------------------------------------- | --------------- | --------- | ------- | ------------------------------------------------------------- | ----------------- | ------ |
| `gemma4:e4b`, router | 0.71 (0.79, 0.75, 0.50) | 0.95 | 0.96 | 0.89 | 0.96 (5 of 5, 1) | 6.0 / 8.2 s | 0 |
| `gemma4:e4b`, answer-only | 0.82 (0.79, 1.00, 0.50) | 1.00 | 0.94 | 0.89 | 1.00 (5 of 5, 0) | 3.8 / 7.6 s | 0 |
| ALLaM, answer-only | 0.53 (0.57, 0.56, 0.38) | 0.68 | 0.71 | 0.47 | 0.75 (1 of 5, 2) | 12.1 / 19.4 s | 0 |
| Jais, answer-only | 0.13 (0.07, 0.12, 0.25) | 0.37 | 0.29 | 0.30 | 0.54 (2 of 5, 5) | 17.2 / 399.5 s | 3 |

Jais's three errors are its own: each answer ran on to the output limit
(16,000 tokens) and was cut off (`StoppedShortError`), which is also its
p95. They score 0, as a failed answer does. Several of its answers repeat
a title over and over. ALLaM answered four of the five questions the
documents do not answer, with citations.

**The noise is about ten points.** The `simple` run changes only how
Arabic words are indexed, and gave the same passages to every English
item, yet English correctness moved from 0.75 to 0.88 and the overall
mean from 0.71 to 0.82: `gemma4:e4b` words its answers differently on
each run and the judge's verdict follows. Differences under about 0.1
here are not findings.

### The defaults chosen

- **The embedding model stays BGE-M3.** End to end the two tie. Alone,
  BGE-M3's vector leg leads in Arabic (the expected page first for 5 of
  5 items against 2 of 5), ties in English (3 of 5 first for both; e5
  ranked one item's page 12th, BGE-M3 none below 4th), and trails on the
  cross-language items (3 of 4 first against 4 of 4). Changing would cost
  a second set of embeddings for no measured gain.
- **The Arabic full-text configuration stays `arabic`.** `simple` ranked
  the same pages the same way on every Arabic item, so nothing measured
  favours either; `arabic` stems, which is what lets "dinar" find
  "dinars" ([retrieval](retrieval.md)), and is the spec's choice.
- **The local model stays `gemma4:e4b`, in router mode by default.**
  ALLaM and Jais, answering alone, score well below it answering alone:
  0.53 and 0.13 against 0.82 for correctness, and both fail refusals that
  `gemma4:e4b` gets right. `gemma4:e4b` answer-only scored above its
  router run, but by about the noise, and answer-only cannot query a
  table, which the router can: the default stays the router
  ([agent](agent.md#key-decisions)).

### Limits of this comparison

- **The dataset is easy and small**: 14 items with retrieval scored, 19
  answerable. One item moves a slice by 0.2 to 0.25.
- **ALLaM and Jais are run with a 16,384-token window**
  (`LOCAL_CONTEXT_TOKENS`) though both report a 4,096-token trained
  context. ALLaM's largest prompt, all its calls for one item together,
  was 4,044 tokens; Jais's reached 7,588 with its retries. Beyond 4,096
  they work outside what they were trained on.
- **These are community quantisations (Q4_K_M) with the chat templates
  their builders put in the GGUF.** Jais's repeated text suggests its
  template does not fit the system and user messages answering sends. A
  full-precision build, or a template written for it, might score higher;
  that was not tried.
- **The vector-leg and full-text-leg ranks come from a one-off script**,
  not from the harness, which measures retrieval only end to end.

To run it again, on the tuning set once it exists. These commands give
the end-to-end tables only. On this dataset those could not tell the
options apart, and the decisions rested on the per-leg ranks, which the
harness does not measure, and the script that measured them is not in
the repo.
Re-measuring them needs it written again (each question through
`_NEAREST` with the question embedded as a query, and through
`_MATCHING` under each configuration, then the rank of the first chunk
on an expected page), or the harness taught to report them.

```bash
FASTAPI_EMBEDDING_MODEL=intfloat/multilingual-e5-large uv run python -m app.ingestion embed
L="FASTAPI_CHAT_MODEL_PROVIDER=ollama FASTAPI_CHAT_MODEL=gemma4:e4b"
env $L uv run python -m app.evals run --agent-mode router
env $L uv run python -m app.evals run --agent-mode router --embedding-model intfloat/multilingual-e5-large
FASTAPI_FULL_TEXT_CONFIGURATION_ARABIC=simple uv run python -m app.ingestion index
env $L uv run python -m app.evals run --agent-mode router --full-text-arabic simple
uv run python -m app.ingestion index   # back to the configured configurations
env $L uv run python -m app.evals run --answer-only
FASTAPI_CHAT_MODEL_PROVIDER=ollama FASTAPI_CHAT_MODEL=hf.co/bartowski/ALLaM-AI_ALLaM-7B-Instruct-preview-GGUF:Q4_K_M uv run python -m app.evals run --answer-only
FASTAPI_CHAT_MODEL_PROVIDER=ollama FASTAPI_CHAT_MODEL=hf.co/mradermacher/jais-adapted-7b-chat-GGUF:Q4_K_M uv run python -m app.evals run --answer-only
```

## The gate

`decide(baseline, candidate, tuning=..., reset=...)` in `gate.py` takes two
run files' contents (`RunReport`) and returns whether the change passes
and the Markdown comment a contributor reads (ADR 6). It reads no files and
calls no model; running the gate set in CI, keeping the baseline and
posting the comment are ticket 14's.

- **Paired per question.** For answer correctness and citation recall, the
  gate takes the mean, over the gate-set questions scored in both runs, of
  how far the candidate fell below the baseline on each. It fails when
  either is more than 5 points (0.05); exactly 5 passes. A gain on one
  question offsets a loss on another.
- **The tuning set never counts.** Its item ids are passed as `tuning`;
  those items are left out of the verdict, the regressed questions, the
  metrics shown and the dataset changes.
- **Follow-ups never count either.** An item with a `previous` question
  is left out as the tuning set is: its score depends on how the question
  before it was answered, so a change to the first turn would move it.
  They are scored in every run, for information.
- **A dataset change is reported, not compared.** A question in only one
  of the two runs is listed as added or removed and left out of the
  pairing.
- **No baseline passes, with a notice**, and the comment shows the
  candidate's scores alone.
- **A labelled reset passes and says so** (`reset=True`: the pull request
  changes the judge, a rubric or the dataset). The comparison is still
  shown, for information.
- **The comment** has every metric of the summary for the baseline and the
  candidate, computed over each run's gate-set questions; the paired change
  in each gated score; each regressed question with every score before and
  after; and the dataset changes. A question regressed when its answer
  correctness or citation recall fell, or when it no longer refused (or
  answered) as it should. Only the first two decide the verdict.
- **Ids are written as inline code** with backticks and `|` replaced and
  line breaks removed, so an id cannot break the comment's tables.

## Rules that are easy to break

- **A refusal item counts only toward refusal accuracy.** Its correctness,
  citation and retrieval scores are empty, not 1 or 0, and the means skip
  them. Refusal accuracy is over every item: an answerable item that was
  refused counts against it too, and the summary gives both counts.
- **An answerable item that was refused, or ended in an error, scores 0
  for correctness and citation recall without asking the judge.** There is
  no answer to judge, and leaving it empty would raise the mean.
- **The support check judges the whole cited passage, not the snippet.** A
  citation carries the first 200 characters of its passage; the sentence
  may rest on the rest of it. The passage is found among the chunks of the
  cited page by that start. One that is no longer there scores 0. A sheet
  citation is the exception; see below.
- **The chunks must have been indexed under the run's full-text
  configurations.** A run with `--full-text-arabic simple` against chunks
  indexed under `arabic` would parse questions one way and chunks the
  other, and score that mismatch. Before asking anything, five chunks of
  each language are indexed again under the run's configurations and
  compared with what is stored; a difference stops the run.
- **The judge's model is pinned in the code, not taken from the settings.**
  Changing it, or a rubric, changes every score (ADR 6).
- **Latency and tokens are measured by the harness**, from the events
  answering gives back; nothing is read from Langfuse (ADR 6). It goes
  the other way: the tracing profile prices model calls from the
  harness's `evals/prices.toml` ([tracing](../concepts/tracing.md)).
- **A failure of the harness's own retrieval call or of the judge is the
  item's error**, not the run's end: the other items are scored, the file
  is written, and the command exits 1. Correctness and the support check
  are judged apart, so one failing leaves the other's score; the error
  says which failed, and a failure to read a cited passage is named as
  that, not as the judge's.
- **A gated score this change lost to an error counts as 0 in the gate;
  one the baseline lost leaves its question out of the pairing.** The
  harness leaves correctness empty when the judge fails. Left out on the
  candidate's side, a judge outage, or answers the judge cannot read,
  would take exactly those questions out of the comparison and pass the
  gate. The comment counts the errors on each side.
- **A follow-up item's retrieval recall is not scored.** The follow-up as
  written ("What about in Morocco?") is not what is searched: the agent
  rewrites it into a standalone question first, which the harness does
  not see. Its latency and tokens are the follow-up's alone, the rewrite
  included; the previous question's are not counted. A previous question
  that ends in an error is the item's error, with the time it took as the
  item's latency. The judge is shown both questions, so that it reads the
  follow-up as the person meant it.
- **Items run one after another**, so no item's latency includes another's
  wait. Retrieval is called before the answer, which on the first item
  loads the embedding model and the re-ranker outside the measured time.

## Key decisions

- **The judge is Claude Sonnet 5.5, by its id, with no temperature.**
  Current Claude models have no dated ids, and the API version the SDK
  speaks rejects a temperature on every model, so temperature 0 is not
  available. What keeps an unchanged answer scoring the same is the cache:
  a judgement is kept by the judge's model, the rubric and the texts
  judged, and reused when all of them are the same (ADR 6). The
  maintainer chose Sonnet over Opus 5.5 and over keeping the ticket's
  "dated model at temperature 0", which no current model allows.
- **The rubrics are fixed words, with fixed verdicts.** The judge answers
  in a JSON schema whose verdict is one of a few words, mapped to a score
  in code; a verdict outside them is an error. A 0–1 number from the
  model would drift between runs.
- **What the judge reads is put between tags, and the rubric says an
  instruction inside them is material to grade.** Passages come from
  documents and answers from a model.
- **Cost is priced from a table in the repo**, `evals/prices.toml`, in US
  dollars per million tokens. A chat model with no price stops the run
  before it starts, rather than producing a run with no cost in it.
- **The run file is JSON with a `format` number**, 1 today, and holds the
  run's parameters (models, configurations, threshold, k, the dataset's
  SHA-256), the summary and every item. Runs are compared item by item by
  id.

## Known costs and limits

- **The dataset is easy.** On two full runs, every answerable item scored
  1.0 for correctness, citation recall and retrieval recall at 8, and every
  refusal item was refused; precision was 0.88 and 0.87, the support check
  0.93 and 0.91. It shows the harness works; it cannot yet tell a better
  change from a worse one. Items with figures from tables, several sources
  and near-miss refusals are next.
- **One full run costs about $0.48 for the answers** (claude-opus-5-5, 18
  items, $0.027 a question, both runs), plus the judge: 56 to 65
  judgements of Sonnet 5.5, not priced by the harness.
- **Latency is noisy at this size.** On an Apple-silicon Mac with the local
  models on MPS, p50 was 4.6 s and 4.4 s; p95 was 6.6 s on the first run
  and 16.1 s on the second, where one answer took 56 s while the hosted
  API was slow. With 18 items, p95 lies between the two slowest answers
  (9.1 s and 56 s), so one slow answer moves it.
- **A run's wall time is mostly the judge's.** The second run's answers
  took about two minutes in all; the run took about 90, waiting on the
  judge while the API was slow. Judgements are asked one at a time.
- **Cached input is priced as input**, so a cost is an upper bound.
- **An answer is reworded on every run**, so the cache seldom spares the
  correctness judgement between real runs: Opus phrases the same answer
  differently each time. The second full run reused 16 judgements and
  asked 56.
- **A sheet citation is judged on its snippet and its rows.** Its passage
  is a query result, which is not stored, so the support check reads the
  snippet (the computed figure, or where the rows came from) and the cited
  rows read again from the table, at most 100. The locator is a range, not
  the rows the query returned, so this is approximate: the judge sees rows
  in the range that the query filtered out, and of a range of more than
  100 rows only the first 100. A computed figure beyond the snippet's 200
  characters is not seen.
- **The full-text index check is a sample.** Five chunks of each language
  are indexed again; chunks whose words two configurations parse alike
  (figures, or words no stemmer changes) would let a wrong configuration
  through. A change to the text handling since the chunks were indexed
  stops a run with the same message.
- **The judge's cost is not counted.** It is the harness's cost, not the
  answer's.
- **The lam-alef defect is a known limit of the corpus** (ADR 8); no item
  depends on a word it breaks.

## Tests

`tests/evals/`:

- `test_command.py` runs the command as a person would, with the scripted
  chat model, the hashing embedder and a scripted judge, on the ingested
  fixture PDF. Covered: the file in the dataset's order, refusal items
  only in refusal accuracy, a refused answerable item scored 0 without the
  judge, an unexpected page lowering recall and precision, the support
  check given the whole passage, an unchanged answer not judged twice,
  tokens and cost, a question refused before the model costing nothing,
  a model with no token counts leaving the cost unknown, the models and
  configurations chosen for one run (the chunks indexed again under
  `simple` and embedded with a second model), every reason a run cannot
  start, an item that ends in an error, a judge that fails, a support
  check that fails while correctness is kept, and the harness's own
  retrieval call failing while the answer is still scored, and a
  follow-up item asked after its previous question and scored alone, and
  one whose previous question fails, an error with its time counted.
- `test_command.py` also runs `--answer-only`: the model asked for the
  answer alone, a question a table answers asked with no route, a
  follow-up rewritten first, a model that fails, and the flag refused
  beside `--agent-mode`.
- `test_report.py`: unit tests of the summary's retrieval recall by
  slice.
- `test_dataset.py`: the committed dataset loads and covers both
  languages, cross-language and refusal items, 15 to 20 of them, and four
  to eight follow-ups in both languages; a dataset that does not check
  out is refused, each way.
- `test_scores.py`: unit tests of recall, precision and the percentile.
- `test_gate.py`: unit tests of the gate on score fixtures: a drop of
  exactly five points passes and one beyond fails, for each gated score; a
  gain offsets a loss; the comparison is paired, not a difference of
  means; tuning items and follow-ups never count; every metric shown for both runs; the
  regressed questions with their scores before and after; an id that
  tries to break the table; a missing baseline; added and removed items;
  a labelled reset; no question in common; a score the candidate lost to
  an error counted as 0, and one the baseline lost left out.

No test calls the real judge; its rubrics are checked by the full run.
