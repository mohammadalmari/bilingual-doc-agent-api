# Agent

`app/agent/`: the LangGraph agent that decides which tools a question
needs, `search_documents`, `query_table` or both, shows each tool step as
it runs, and hands what they found to the answering step.

## What it owns

- `answer_question`, the function `POST /questions` streams and the eval
  harness asks. Its events are the stream contract's
  ([answering](answering.md#the-stream-contract)); it adds no event and no
  step name.
- The two tools, as the model is given them: `search_documents` wraps the
  retrieval function ([retrieval](retrieval.md)), `query_table` wraps the
  one of [tables](tables.md). Neither is rewritten.
- The two graphs, one per mode, and the setting that picks one,
  `FASTAPI_AGENT_MODE` (see `.env.example`). Unset, it follows the chat
  model's provider: `tools` for the hosted model, `router` for a local
  one.
- No tables and no routes.

## The modules

| Module | Holds |
| ------ | ----- |
| `graph.py` | `answer_question`; the graph of each mode and its steps; the round limit |
| `tools.py` | The tools' schemas (`SearchDocuments`, `QueryTable`), running them, and `Found`: the passages found for one question under their passage handles |
| `rewrite.py` | A follow-up rewritten into a standalone question, and the language it is answered in |
| `prompt.py` | The agent's instructions, the router's question and schema, and the rewrite's |

## The two modes

**Free tool choice** (`tools`, the hosted model's default). The model is
given both tools and the question, and calls what it chooses: two searches
for a question with two parts, a search then a query for a figure in a
table, a second query after one failed. Each call is a `status` event,
`searching` or `querying`. When it calls nothing more, or after four rounds
(`MAX_TOOL_ROUNDS`), the answer is written from every passage found.

- A search's passages are shown to the model under their handles, and a
  table among them also as its name, columns and first five rows, so that
  the model can write a query of it. A search whose best passage is under
  the re-ranker threshold shows nothing and keeps nothing.
- A query's result is a passage like any other. The first result of a
  table takes the table passage's place under its handle, as the router's
  does; a later query of the same table gets a handle of its own. Each is
  located at the rows it came from (a sheet's rows, or a PDF table's page).
- A query that is refused or fails is not an error: the model is told why
  and may query again.

**The fixed router** (`router`, a local model's default), for a model
whose tool calling is unreliable. The question is searched as asked. When a table is among the
passages found, the model is asked one thing, whether the question is one
for a table (`ROUTE_SCHEMA`); if it is, the highest-ranked table passage is
queried once, by the model writing one `SELECT` from the table's columns
and first rows (`query_passage` in `app/answering/service.py`). Then the
answer. The steps are `searching`, `querying` when a table is queried, and
`answering`.

Both end in the same answering step, `answer_from_passages`: handles,
handle validation, the retry and both refusal layers are those of
[answering](answering.md#refusal), whatever the mode.

## A follow-up

`answer_question` takes the conversation's earlier turns (`history`) when
the question is a follow-up ([conversations](conversations.md)). Before
either graph runs, the model is shown the latest turns, each question and
the start of its answer (1,000 characters), and the follow-up, and writes
the standalone question it means (`REWRITE_SCHEMA`): "And what did it
cost?" after a question on the pipeline programme becomes "How much did
the pipeline replacement programme cost?"; "وماذا عن البلدان المرتفعة
الدخل؟" after the refugee-spending question becomes "كم ينفق المجتمع
الدولي سنوياً في المتوسط على كل لاجئ تستضيفه البلدان المرتفعة الدخل؟".
Both graphs then run on that question as on any other: it is what is
searched, classified, queried and answered, and what refusal layer one
judges. The call's tokens count in `final.usage`.

- **The answer is in the follow-up's language, as the person wrote it**
  (`follow_up_language`), not the standalone question's: asked to rewrite
  "And in 2022?" in an Arabic conversation, a model can write the
  question in Arabic. A follow-up with no words to read ("2022?") takes
  the language of the question before it.
- **A rewrite that is not a question** (empty, longer than a search may
  be, not the schema's shape) leaves the follow-up as it was asked, which
  is searched as it is. A rewrite cut off at the output limit is an
  error, as everywhere else.
- **No step is shown for the rewrite.** The stream contract has no step
  name for it; the `searching` status comes once it is done.
- **Every follow-up is rewritten**, one more model call, even one that
  already stands alone: telling them apart would itself take a model.
  The first question of a conversation is not.

## Rules that are easy to break

- **The model never writes the answer in the agent.** It only finds
  passages; the answer is asked for afterwards, from the passages under
  their handles (ADR 2). What the model replies when it stops calling
  tools is not shown.
- **A query may read only a table a search has shown.** `query_table` is
  given the names of those tables (`only`), so the result's locator is a
  table the agent knows the document and place of. Before any search no
  table may be read.
- **The tools' arguments are the model's, so they are checked**: against
  each tool's schema (a search of at most 2000 characters, a query of at
  most 4000, a language of `ar` or `en`, dates as dates), and a query by
  `query_table`'s four guards. A call that fails the check is answered
  with why, and the model goes on.
- **Refusal layer one judges the person's question, and still costs no
  answer model.** The model's searches are its own words, and a passage
  close to one of them may be far from the question asked. So with free
  tool choice every passage kept is scored again against the question
  before the answer (`Tools.against_question`), a query's result as the
  table passage it replaced, and the answer model is not called when none
  reaches the threshold. The model has been asked which tool to call, so
  `final.usage` counts those calls. The router asks nothing before searching, and asks for the
  route only when a table was found among passages that reach the
  threshold.
- **A tool choice cut off at the output limit is an error**, as an answer
  is: a tool call cut off is not one to run.
- **Every step in the stream is one the contract has.** A search is
  `searching` and a query `querying`, however many the model makes; the
  web app shows its generic text for `querying`.

## Key decisions

- **Two modes, one answering step.** The spec asks for a fixed router as
  the local model's fallback if its tool calling proves unreliable in
  evals. The router is the path answering took before the agent, with the
  "best passage is a table" rule replaced by the model's word on the
  question.
- **The default mode follows the provider.** The local model's evals
  (below) were better with the router, and the hosted model's tool calling
  is reliable, so each gets the mode it answers best in without a second
  setting to switch; `FASTAPI_AGENT_MODE` still overrides either.
- **The router searches before it classifies.** Both of its routes start
  with a search, and a question with no table among its passages has
  nothing to query, so the model is asked for the route only then. A
  question refused at the threshold costs no model call, as before.
- **The query result replaces the table's passage.** Shown both, the
  model can cite the description, whose locator is the whole table,
  instead of the rows.
- **The agent's state lives in `Found`, outside the graph.** The graph
  carries the model's conversation and the round count; the passages under
  their handles, the tables shown and the token counts are per question
  and read by the answering step, which is not a message.
- **A language filter keeps mixed chunks.** A chunk tagged mixed has a
  fifth or more of its words in each script; leaving it out of an Arabic
  search would drop Arabic tables with English headers.
- **The existing answering tests run in the router mode.** They were
  written for the fixed path and count calls of the answer model; the
  maintainer chose to keep them unchanged in that mode, and the scripted
  model records the agent's decisions apart from answer calls.

## Known costs and limits

- **Free tool choice costs at least two more model calls per question**
  than the router: one to choose a search, one to stop. The run below
  with `claude-opus-5-5` sent 40,420 input tokens for a two-part question
  (two searches, one query, one answer), against about 4,200 for a
  one-search answer from the router.
- **The router queries one table.** Its highest-ranked table passage may
  not be the one the question is about: "ما نسبة الحصول على الكهرباء في
  الأردن عام 2014 بحسب مؤشرات الطاقة؟" queried another country's sheet and
  was refused; with free tool choice it was answered from Jordan's sheet,
  row 80.
- **Free tool choice re-ranks once more per question**: the passages kept,
  against the question, for refusal layer one. Up to 16 pairs on the
  re-ranker, on the CPU.
- **Limits per question, whatever the model asks for**: four rounds of
  tool choice (`MAX_TOOL_ROUNDS`), six tool calls (`MAX_TOOL_CALLS`; a call
  past them is answered as not run) and 16 passages (`MAX_PASSAGES`; a
  search cut short tells the model so). A question, or a passage addressed
  to the model, can ask for any number of searches. A question that needs
  more is answered from what was found; the local model's context window
  is 16,384 tokens ([answering](answering.md#rules-that-are-easy-to-break)).
- **The local model answers better with the router.** `gemma4:e4b` on
  Ollama, the 18 eval items, judged by `claude-sonnet-5-5`, one run of each
  mode (2026-12-08, `data/evals/runs/gemma4-e4b-*.json`, not committed):

  | | `tools` | `router` |
  | --- | --- | --- |
  | Answer correctness | 0.79 | 0.82 |
  | Citation recall | 0.86 | 1.00 |
  | Citation precision | 0.96 | 0.89 |
  | Support check | 0.92 | 0.88 |
  | Retrieval recall at 8 | 1.00 | 1.00 |
  | Refusal accuracy | 0.89 (2 answerable refused) | 1.00 |
  | Latency p50 / p95 | 12.5 s / 19.9 s | 6.2 s / 8.7 s |

  So with a local model the mode is `router` unless
  `FASTAPI_AGENT_MODE` is set (the maintainer's decision); with the hosted
  model it is `tools`. The `tools` run was made before the call and
  passage limits and the re-scoring against the question were added; the
  router run after the limits, before the re-scoring, which does not
  touch the router. With free tool choice the model refused two answerable
  items (`en-wdr-2026-2`, `xl-climate-4`); the router answered every one,
  but `xl-climate-1` and `xl-climate-4` wrongly.

Run by hand with `claude-opus-5-5`, `FASTAPI_DEBUG=true uv run fastapi
dev`, the manifest's documents ingested, one run of each (2026-12-08):

- Free tool choice: "What was the electricity access rate in Egypt in the
  MENA energy indicators, and what does the World Development Report 2026
  say about AI and jobs?" searched twice, queried once and was answered
  with the Egypt sheet's row 80 and four WDR 2026 pages. The Arabic
  question on Jordan above was answered in Arabic from the Jordan sheet's
  row 80. "What was the population of Mars in 1850?" searched twice and
  was refused at the threshold, without the answer model.
- The router: the refugee-spending eval question was answered from two
  pages, the English and the Arabic edition, with no query; the Mars
  question was refused with no model call at all.

## Tests

`tests/agent/`, over HTTP with the fixture documents ingested by the real
stages and the scripted chat model, whose tool calls and route a test
scripts:

- `test_free_tool_choice.py`: a search then a table query, in English and
  Arabic, cited to the rows the query returned; a question split into two
  searches, each passage shown once; a text question with no query;
  searches narrowed by language and by dates; a model that searches
  nothing, and searches that find nothing close, refused without the
  answer model; an invented handle retried then refused; refused queries
  (not a select, two statements, outside the schema, the system
  catalogue), a query before any search, and a query of a table no search
  showed, none of them run; a failed query followed by a good one; two
  queries of one table, each with its own handle; a table found again
  after its query, shown as the result; a search close to the model's
  words but not to the question, refused at the threshold; the round
  limit; a reply with 50 tool calls, of which six run; a search cut short
  by the passage limit; tool calls that cannot run; a failing and a
  cut-off tool choice; a follow-up searched and judged as the standalone
  question it was rewritten into.
- `test_follow_up_language.py`: unit tests of the language a follow-up is
  answered in.
- `test_found.py`: handles, the passage limit and the call limit of
  `Found`.
- `test_fixed_router.py`: a question the router sends to the documents,
  or answers with no route, is answered with no query; no table found
  means no route asked; a table question queries one table once.

The answering tests (`tests/answering/`) run in the router mode, the
tests' default in `tests/conftest.py`, and cover the table route.
