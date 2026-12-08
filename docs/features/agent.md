# Agent

`app/agent/`: the LangGraph agent that decides which tools a question
needs, `search_documents`, `query_table` or both, shows each tool step as
it runs, and hands what they found to the answering step. Asked for a
report on a topic, it drafts one instead (`draft_report`): several
sections, every paragraph cited. Asked for a summary of one document, it
writes one instead (`summarize_document`), every sentence cited to a page.

## What it owns

- `answer_question`, the function `POST /questions` streams and the eval
  harness asks. Its events are the stream contract's
  ([answering](answering.md#the-stream-contract)); it adds no event and no
  step name.
- The tools, as the model is given them: `search_documents` wraps the
  retrieval function ([retrieval](retrieval.md)), `query_table` wraps the
  one of [tables](tables.md); neither is rewritten. `draft_report` drafts
  a report ([below](#a-report)), and `summarize_document` writes a summary
  ([below](#a-summary)), both with free tool choice only.
- The two graphs, one per mode, and the setting that picks one,
  `FASTAPI_AGENT_MODE` (see `.env.example`). Unset, it follows the chat
  model's provider: `tools` for the hosted model, `router` for a local
  one.
- The summary cache, `summary`: a summary per document, chat model and
  language ([below](#the-summary-cache)). No routes.

## The modules

| Module | Holds |
| ------ | ----- |
| `graph.py` | `answer_question`; the graph of each mode and its steps; the round limit |
| `tools.py` | The tools' schemas (`SearchDocuments`, `QueryTable`, `DraftReport`, `SummarizeDocument`), running the first two, and `Found`: the passages found for one question under their passage handles |
| `report.py` | `draft_report`: a report's plan, its searches, writing and checking each section; the report's limits |
| `summary.py` | `summarize_document`: finding the document, its pages in runs, the notes, the summary, reading and keeping the cache |
| `models.py` | The summary cache's table, `Summary`, and `clear_summaries`, which ingestion calls |
| `rewrite.py` | A follow-up rewritten into a standalone question, and the language it is answered in |
| `prompt.py` | The agent's instructions, the router's question and schema, the rewrite's, a report's plan and sections, and a summary's notes and summary |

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
[answering](answering.md#refusal), whatever the mode. The one exception is
a report, which free tool choice drafts in its place.

## A report

With free tool choice the model is also given `draft_report`, which takes
a topic. It calls it, and nothing else, when the person asks for a report,
an overview or a write-up on a topic rather than asking a question:
"Write a report on climate change and refugees" or "اكتب تقريراً عن تغير
المناخ واللاجئين". The report is then the answer, drafted as the graph's
last step (`app/agent/report.py`):

1. **The plan.** The model is shown the topic and asked for the sections,
   in order: a heading for each, in the language of the request, and one
   search to write it from (`PLAN_SCHEMA`). At most five sections
   (`MAX_SECTIONS`) are kept, each heading once; a plan with no usable
   section is one section on the topic, searched as the topic.
2. **The searches.** Each section's search is run, a `searching` status
   apiece. A section keeps up to three passages (`PASSAGES_PER_SECTION`)
   that reach the re-ranker threshold for its search, and none that an
   earlier section kept. The report has its own passage handles: passages
   the model's own searches kept before it asked for the report are
   neither cited nor counted against the report's room (15 passages).
3. **The writing.** One `answering` status, then each section with
   passages is written from its own passages only (`SECTION_SCHEMA`), as
   paragraphs, each naming the handles it rests on. A paragraph is
   streamed once it is whole and its handles checked: its `token` (the
   section's `## heading` before its first paragraph) then a `citation`
   per handle.
4. **The `final`.** `answer` is the report's Markdown, `sentences` its
   paragraphs in order, one entry each, and `report` its sections, each a
   heading and its paragraphs ([answering](answering.md#the-stream-contract)).
   The turn keeps all three ([conversations](conversations.md)).

What a report leaves out:

- **A paragraph without a handle shown for its section** is not streamed
  and not in the report. This departs from ADR 2, where a sentence left
  without a citation triggers one retry and then a refusal: the ticket
  asks for unsupported parts of a report to be left out, not padded, so
  the paragraph is dropped and the rest of its section stands.
- **A section with no paragraph left is left out**, heading and all. A
  section whose search found nothing close enough, or only passages an
  earlier section kept, is not written at all: the model is not asked.
- **A report with no section left is a refusal**, in the language of the
  request. When no search found anything close enough, the writing model
  is not called, as with refusal layer one.

Run by hand with `claude-opus-5-5` and free tool choice, the manifest's
documents ingested (2026-12-08): "Write a report on climate change and
refugees, drawing on the documents." planned five sections, searched five
times, and gave five sections of thirteen paragraphs citing twelve
passages, no passage in two sections (13,995 input tokens, 4,003 output).
A first run, before sections stopped sharing passages, had two sections
saying the same thing. The Arabic request gave four Arabic sections of ten
paragraphs citing twelve passages, its fifth planned section left out. "Write a report on the colonisation of Mars in
the 19th century." was refused. With the router the same English request
got an ordinary cited answer, with no `report`.

## A summary

With free tool choice the model is also given `summarize_document`, which
takes a document as the person named it. It calls it, and nothing else,
when the person asks for a summary of one document: "Summarise the World
Development Report 2023 overview" or "لخّص تقرير التنمية في العالم 2023".
The summary is then the answer, written as the graph's last step
(`app/agent/summary.py`):

1. **The document.** The name is searched, a `searching` status. The
   document of the best passage at the document-name threshold
   (`FASTAPI_DOCUMENT_NAME_THRESHOLDS`, 0.5 for `bge-reranker-v2-m3`) is
   the one summarised; with none at it the answer is a refusal and no
   model is asked. A document of more than 40 runs of pages
   (`MAX_SUMMARY_RUNS`) is refused too, unread.
2. **The cache.** A summary of that document by this chat model in this
   language is sent as it was kept: `answering`, each sentence's `token`
   and `citation` events, `final`. No model is asked.
3. **Notes, page by page.** Every chunk of the document, in reading
   order, is read with `document_passages` ([retrieval](retrieval.md))
   and given a passage handle. Whole pages (a spreadsheet's sheets), in
   order, go into runs of at most 12,000 characters (`RUN_CHARACTERS`);
   a page is never split, and one longer than that is a run of its own.
   For each run a `summarizing` status, with `done` (pages read before
   this run) and `total` (the document's pages), then the model writes
   notes on it, each sentence naming the handles it rests on
   (`NOTES_SCHEMA`). Once every page is read, one more `summarizing`,
   with `done` equal to `total`: long notes are condensed after it.
4. **The summary.** The notes are shown under the handles they cite: each
   handle holds the notes that rest on its passage. Notes longer than one
   run are first condensed the same way, a run of handles at a time, at
   most three times (`MAX_CONDENSE_ROUNDS`). Then the summary is written
   and checked by the answering step, `answer_from_passages`, as an
   answer is: `answering`, each sentence's `token` and `citation`
   events, `final`.

What is checked:

- **A note's handle not shown for its run is dropped**, and a note left
  with none is not kept. A note cannot cite a page of another run.
- **The summary's sentences follow ADR 2**, as an answer's do: a handle
  not shown is stripped, a sentence left without one makes the answer
  retried once, and then refused. Unlike a report's paragraphs, an
  uncited sentence is not simply dropped: a summary is an answer, and the
  ticket asks for the existing rule.
- **A citation is of the document's own passage**: its page and the start
  of its text, not the notes shown under its handle
  (`answer_from_passages`'s `citing`).

### The summary cache

One row per document, chat model (`chat_model_name`: provider and model
name, `anthropic:claude-opus-5-5`) and language, unique together. It keeps
the `final`'s answer, sentences and citations, and the ids of the chunks
cited.

- **A summary is kept before its `final` is sent**, in the request's
  session: the route writes the turn to the same session once it has the
  `final`, and two writers on one session at once fail.
- **A refusal is not kept.** The next request tries again, and reads the
  whole document again.
- **A summary that cannot be kept is still sent.** If writing the cache
  fails, the failure is logged, the session rolled back and the `final`
  sent: the cache saves work, and the summary passed its checks.
- **Re-ingesting a document deletes its summaries.** `extract` and
  `extract_spreadsheet` call `clear_summaries` in the transaction that
  replaces the pages ([ingestion](ingestion.md)). As a second guard, a
  summary whose cited chunks no longer all exist is not served and is
  replaced; re-ingestion always gives chunks new ids.
- **The language is part of the key** (the maintainer's decision): an
  English summary is not served for an Arabic request.
- **The eval harness does not use the cache**: it passes no
  `chat_model_name`, so a summary item is written every time.

Run by hand with `claude-opus-5-5`, `FASTAPI_DEBUG=true uv run fastapi
dev`, the manifest's documents ingested (2026-12-08):

- "Summarise the World Development Report 2023 overview on migrants and
  refugees." read 41 pages in 12 runs and gave 11 sentences, every one
  cited, to 16 pages of `wb-wdr-2023-overview-en`, in 2 min 46 s (80,390
  input tokens, 16,494 output). The same request again was sent from the
  cache, the same answer and citations, the only model call the tool
  choice (1,699 input tokens).
- The Arabic request "لخّص نظرة عامة على تقرير التنمية في العالم 2023 عن
  المهاجرين واللاجئين." summarised the Arabic edition,
  `wb-wdr-2023-overview-ar`, in Arabic: 10 sentences cited to 18 pages,
  in 3 min 51 s.
- "Summarise the annual report of the Lunar Mining Corporation." and
  "لخّص التقرير السنوي لشركة التعدين القمرية." are refused after their
  search, with no model asked. With the question threshold in their place
  the English one summarised the World Development Report 2026 instead.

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
  web app shows its generic text for `querying`. A report's plan has no
  step; each of its searches is `searching`, its writing `answering`. A
  summary's search for its document is `searching`, each run of its pages
  `summarizing` with `done` and `total`, and its writing `answering`;
  condensing long notes has no step of its own.
- **A report's text is the model's, so it is flattened.** Each heading
  and paragraph becomes one line, with no `#` at its start, and a mark at
  a paragraph's start that would open a block (a code fence, an HTML
  block, a list item, a quote, a rule, a table row, `1.`) is escaped with a backslash in
  `answer` (`markdown_line`). So the model cannot add headings or other
  structure to the Markdown, nor leave a fence open over the rest of the
  report; the headings the report has are the ones the server writes.
  `sentences` and `report` keep the paragraph as written, unescaped. A
  heading is cut at 120 characters.
- **A report's section sees only its own passages**, and may cite only
  their handles: a handle shown to another section is as invalid as one
  never shown.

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
- **The local model is `gemma4:e4b`, not ALLaM or Jais.** Scored as
  answer-only models on the 24 current eval items (provisional), ALLaM
  and Jais were well below `gemma4:e4b` answering alone (correctness
  0.53 and 0.13 against 0.82) and answered questions the documents do
  not; see [evals](evals.md#the-embedding-and-local-model-comparison-provisional).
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
- **A report only with free tool choice** (the maintainer's decision).
  Giving the router a report route would ask the model for a route after
  every search, one more call for most questions with a local model, to
  serve a rare request. With the router a report request is answered as
  a question.
- **A summary only with free tool choice** (the maintainer's decision),
  for the reason a report is: with the router a summary request is
  answered as a question.
- **The document is found by searching its name** (the maintainer's
  decision). Rejected: listing every document's id and title in the
  agent's instructions, 50 to 200 lines in every question's prompt for a
  rare request; and a `document_id` field on the request, which the web
  app has no way to fill.
- **A summary is an answer**: `answer`, `sentences` and `citations`, no
  new field in `final` (the maintainer's decision). Sentences carry their
  own citations already; a report needs `report` only for its headings.
- **`summarizing` is a new step, with `done` and `total`** (the
  maintainer's decision), the one change to the stream contract this
  feature makes. A long document takes minutes, and `answering` repeated
  with no count would look like a hang. Both fields are null for the
  other steps.
- **Pages are read in runs, not one call per page** (the maintainer's
  decision). One call a page would make a 41-page overview 41 calls; in
  runs of 12,000 characters it was 12. A run's size is what fits the local
  model's 16,384-token context with the instructions and the reply, in
  Arabic too.
- **A document is found by a threshold of its own, not a question's**
  (the maintainer's decision). The question threshold, 0.005, is set low
  so that answerable questions get through, and a name that matches no
  document passed it: "the annual report of the Lunar Mining Corporation"
  scored 0.005 against the World Development Report 2026, and that report
  was summarised in its place. Re-ranker scores of 11 names against the
  corpus with `bge-reranker-v2-m3` (2026-12-08):

  | Names | Best passage's score |
  | --- | --- |
  | A document's own name, English or Arabic ("the World Development Report 2026", "تقرير التنمية في العالم 2023", "Example Water Authority Annual Report 2023") | 0.71 to 1.00 |
  | A name matching no document, English or Arabic ("the Mars colonisation plan 2090", "التقرير السنوي لشركة التعدين القمرية") | 0.001 to 0.006 |

  0.5 sits between the two, per re-ranker model as the question
  thresholds are (`FASTAPI_DOCUMENT_NAME_THRESHOLDS`). Rejected: asking
  the model whether the document found is the one named, one more call
  for every summary; and a constant in the code, which would hold for one
  re-ranker's scale only.
- **The notes are shown under the passage handles they cite**, not under
  handles of their own. The summary then cites the document's own
  handles, so a citation is made only from a handle that was shown and
  resolves to one page (ADR 2); a handle per note would have to be turned
  into several pages after the fact.
- **A report is a `final` with one more field, not a new event.**
  `answer` and `sentences` keep their meaning, so the eval harness, kept
  turns and today's web app read a report as an answer of paragraphs;
  `report` gives the sections for rendering and download (web ticket 32).
- **A report's paragraphs are streamed only once checked.** An answer
  streams sentences as they are written and `final` may take one back; a
  report's paragraphs wait until their handles are read, so nothing
  streamed is taken back and the tokens, joined, are `final.answer`.
- **Sections do not share passages.** In the first run by hand two
  sections were written from the same two passages and said the same
  thing; a passage now goes to the first section that finds it.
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
- **A report costs a plan and a call per section written**, on top of the
  tool choice: up to seven model calls and five searches. Its searches do
  not count towards `MAX_TOOL_CALLS`; `MAX_SECTIONS` bounds them. Its
  passages are its own, up to 15, apart from the model's `MAX_PASSAGES`:
  in review, a report asked for after two searches of the model's had
  found no room left and was refused.
- **A report's sections are judged by their own searches.** Refusal layer
  one for a report asks whether any section's search found a passage at
  the threshold, not whether the passages are close to the person's
  words: a report's sections are meant to reach beyond them. Whether a
  paragraph is backed by what it cites is the support check's, in evals,
  as for answers; the eval dataset has no report items yet.
- **With the router there is no report.** A local model's report request
  gets an ordinary answer.
- **With the router there is no summary either**, for the same reason; a
  summary request gets an ordinary cited answer.
- **The document-name threshold was measured, not tuned**: on 11 names
  against the corpus, not on the tuning set, and the eval dataset has no
  summary items. A real document named in words far from its text (a
  nickname, an acronym) may score under 0.5 and be refused.
- **A first summary is slow and costs a call per run.** The 41-page
  overview above took 2 min 46 s and 96,884 tokens with the hosted model;
  with the local model it has not been run. Kept summaries cost only the
  tool choice. Every document can be summarised once per chat model and
  language, so what the cache can cost is bounded by the corpus. A
  summary that ends in a refusal is not kept, so asking for it again costs
  the whole document again: unlike a question, a summary's cost grows with
  the length of its document, not with `MAX_TOOL_CALLS`. So a document
  of more than 40 runs (about 480,000 characters; the longest in the
  corpus, a 63-page overview, is far under it) is refused without being
  read (`MAX_SUMMARY_RUNS`), as security review asked: the refusal says
  the documents do not contain an answer, which for such a document is
  not the reason. Notes are not kept for a refused summary.
- **A page longer than a run is sent whole**, on its own. No page of the
  corpus is near 12,000 characters, but one that is could overflow the
  local model's context.
- **Notes still longer than one run after three condensing rounds** are
  sent as they are; for the corpus's documents one round has been enough.
- **Two requests for the same summary at once both write it**; the second
  replaces the first. Neither waits for the other.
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
- `test_draft_report.py`: a report leaving out a section its search found
  nothing for; its Markdown, paragraphs, citations and streamed tokens; a
  `searching` step per section; an Arabic report; a paragraph citing a
  handle not shown to its section, and an empty one, left out; a section
  whose passages an earlier one took; headings and paragraphs that try to
  add Markdown structure, and one kept as written but escaped in the
  Markdown; a report asked for after the model's own searches filled the
  passage limit; a section reply that is not one; at most three
  passages per section, each section shown only its own; refusals when no
  search finds anything (English and Arabic) and when no section is
  written; a plan that is not one; an empty topic; a cut-off plan or
  section; a report kept with its turn.
- `test_summarize_document.py`: a summary with every sentence cited to
  its page, the citation of the document's own passage; a second request
  served from the cache with no model call; an Arabic request not served
  the English summary, written in Arabic and cited to the Arabic
  document; a spreadsheet summarised sheet by sheet; a `summarizing` step
  for each run of pages with its counts, and a last one once all are
  read; notes too long for one call condensed, and condensing stopped
  after its rounds when notes never get shorter; a summary sent though
  keeping it failed; a name nothing matches, refused
  with no model call; a summary citing only a handle it was not shown,
  retried then refused and not kept; a note citing a handle of another
  run, not shown under it; notes cut off at the output limit, an error;
  a document longer than a summary may read, refused unread; a name
  matching no document, in English and Arabic, refused though a passage
  passes the question threshold;
  a summary kept for one chat model not served for another;
  re-ingesting a PDF and a spreadsheet clears their summaries; a kept
  summary whose chunks are gone, not served.
- `test_summary_runs.py`: unit tests of pages put into runs, whole and in
  order.
- `test_report_plan.py`: unit tests of the sections kept from a plan, of
  the one-line text of headings and paragraphs, and of the block marks
  escaped in the Markdown, in both scripts' digits.
- `test_found.py`: handles, the passage limit and the call limit of
  `Found`.
- `test_fixed_router.py`: a question the router sends to the documents,
  or answers with no route, is answered with no query; no table found
  means no route asked; a table question queries one table once; a report
  request is answered as a question, and so is a summary request.

The answering tests (`tests/answering/`) run in the router mode, the
tests' default in `tests/conftest.py`, and cover the table route.
