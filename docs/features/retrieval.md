# Retrieval

`app/retrieval/`: finding the passages a question is answered from.

## What it owns

- No tables and no routes. It reads the tables
  [ingestion](ingestion.md) fills.
- The retrieval function, `retrieve`: a question in, the passages that
  best answer it out. [Answering](answering.md) is its one caller today;
  whatever answers a question later goes through it too.
- `document_passages`: every chunk of one document, in reading order, as
  passages, for a summary ([agent](agent.md#a-summary)).
- The re-ranker, the one object that runs the re-ranking model.

## The modules

| Module | Holds |
| ------ | ----- |
| `service.py` | `retrieve`, the `Passage` it returns, `DateRange`, the three SQL queries; `document_passages` and its query |
| `fusion.py` | `reciprocal_rank_fusion`, a pure function |
| `reranker.py` | The `Reranker` interface, the sentence-transformers one, `RerankerDep` |

## How a question becomes passages

1. **Two searches, the legs**, each give up to 30 chunk ids, best first:
   - *Vector search.* The question is embedded and compared by cosine
     distance with the chunks' embeddings under the same model.
   - *Full-text search.* The question is normalised as chunks are
     (diacritics, alef forms, digits; see
     [ingestion](ingestion.md#normalisation)) and split by script
     (`search_terms` in `service.py`). Its Arabic words, less a list of
     Arabic stop words, are parsed under the Arabic configuration, and the
     rest under the English one; the two queries are joined by OR and
     matched against each chunk's `search_vector`
     ([ingestion](ingestion.md#the-tables)). A chunk matches when it has
     any of the question's terms. The chunk with the most different terms
     of the question comes first; Postgres's rank (`ts_rank`) orders
     chunks that have as many.
2. **Fusion.** The two lists are merged by reciprocal rank fusion: a
   chunk earns `1 / (60 + rank)` from each list it is in, and the sums
   decide the order.
3. **Re-ranking.** The best 30 of the merged list are read, each with the
   question, by the re-ranker, `bge-reranker-v2-m3` unless
   `FASTAPI_RERANKER_MODEL` names another. Its order is the one returned,
   cut to eight passages, and each passage carries its score.

Both legs take the same three optional filters: `document_ids`, a
`date_range` on the document's publication date, which ingestion takes
from the sources manifest, and a `language`, `ar` or `en`, on the chunk's
language. A language keeps the chunks tagged with it and those tagged
mixed, which have a fifth or more of their words in each script: an
Arabic table with English headers is one. The [agent](agent.md)'s
`search_documents` passes the dates and the language the model asks
for.

The re-ranker's weights are fetched once, by a person:

```bash
uv run hf download BAAI/bge-reranker-v2-m3
```

## Rules that are easy to break

- **One path from a question to chunks.** Nothing else queries `chunk` or
  `embedding` to answer a question. The filters of `retrieve` then hold
  for everything that answers. A summary reads a whole document with
  `document_passages`, the one other path, kept in this module so that a
  filter on what may be read is added to both.
- **A filter is applied in both legs**, in the same words. A chunk let
  through by one leg alone is a candidate like any other, so a filter
  missing from one leg is a filter that does not hold.
- **An empty `document_ids` lets nothing through.** It is a filter no
  document passes, not the absence of one: a caller that worked out the
  set of documents someone may read, and found none, must get nothing.
- **One id passed as a string is a `TypeError`.** A string is a
  collection of strings, its characters, so the mistake type-checks, and
  read that way it matches no document: the caller would take it for
  "nothing found".
- **The question is embedded with the model the chunks were embedded
  with, and only that model's rows are searched.** Distances between
  vectors of two models mean nothing, though Postgres will compute them.
  The query's `WHERE embedding.model = :model` is what keeps a second
  model's rows out (ADR 4).
- **The question is parsed under the configurations the chunks were
  indexed under**, and normalised and split by the same functions
  (`normalise` and `split_scripts` in `app/ingestion/text.py`). The route
  and the chunk stage both read the configurations from the settings
  (`FASTAPI_FULL_TEXT_CONFIGURATION_ARABIC` and `_ENGLISH`), and
  `retrieve` takes them as an argument with no default, so a caller
  cannot forget them. Parsed under another configuration, "dinar" and
  "dinars" are two words again; after changing the setting, run the
  ingestion command's `index`, which keeps the chunks and their
  embeddings.
- **The app never downloads the re-ranker, and loads it by folder, not
  by name**, for the reasons the embedder does
  ([ingestion](ingestion.md#rules-that-are-easy-to-break)). Without the
  weights a question ends in an `error` event, and the log names the
  model and the command that fetches it. With both models on disk,
  `retrieve` was run with every connection that leaves the machine
  refused and recorded: five questions, no attempt.
- **Both models block.** The embedder is called through `asyncify`. The
  re-ranker's `score` is async and takes its own worker thread.
- **`retrieve` ends the session's transaction before the re-ranker
  starts.** An open transaction is a connection kept from the pool, and
  the re-ranker takes a second or more: the first version held it
  through the scoring, so sixteen questions at once would have left no
  connection for the next request. It only reads, so it rolls back; a
  caller with uncommitted writes in the session loses them, and objects
  it loaded through the session before the call are expired.
- **The re-ranker reads at most 1,024 tokens of a question and a text
  together** (`MAX_PAIR_TOKENS` in `reranker.py`). The first version set
  no limit, which left the model's own, 8,192. The route counts a
  question's characters, not its tokens: 2,000 characters of vocalised
  Arabic are 1,700 tokens, a pair with a chunk came to 2,004 to 2,885,
  and 30 of them went through the model in one pass, whose memory grows
  with the square of the length. One request could exhaust the process.
  With the limit, 30 pairs of that question took 3.3 s (MPS, one run),
  and what is over is cut from the longer of the two.
- **The re-ranker scores one question at a time, and the others wait in
  async code**, on a limiter of one that the re-ranker owns. Each pass
  may take the memory the limit above allows, so passes must not
  overlap. The second version made them wait on a lock inside the worker
  thread: every waiting question then held one of the 40 threads the
  whole app shares, so 40 questions at once left none for anything else,
  and a question whose caller had gone was still scored when its turn
  came. Waiting on the limiter holds no thread, and a question given up
  on leaves the queue. A pass that has started runs to its end.
- **A passage carries where it is from**: the document's id and titles,
  the physical page and the page label. The caller makes citations from
  these and never asks the chat model for them (ADR 2).

## Key decisions

- **Two legs, because each misses what the other finds.** An embedding
  holds what a text is about and blurs its exact words: a circular's
  number or a name is one token among hundreds. Full-text search finds
  exactly those and nothing that is phrased differently.
- **Fused by rank, not by score.** A cosine distance and a full-text rank
  are in units that cannot be compared or added. Ranks can. The constant
  60 is the one the method was published with; it is not tuned.
- **Any of the question's terms, not all.** `plainto_tsquery` joins the
  terms with AND, and a question is a sentence: no chunk has every word
  of "What does the circular say about leakage?". The ANDs are turned
  into ORs, and the rank puts chunks with more of the terms first.
  `websearch_to_tsquery` was the alternative; it keeps AND, and gives
  quotes and a minus sign in a question a meaning nobody intended.
- **Chunks are ordered by how many different terms of the question they
  have, before Postgres's rank.** The first version ordered by
  `ts_rank_cd` alone. Once the terms are ORed, that rank adds 0.1 for
  every occurrence of any of them: for "What does the report say about
  circular 17?" a chunk saying "report" three times scored 0.3 and the
  one chunk with "circular 17" scored 0.2. With more than 30 such chunks
  the circular never left the leg. `ts_rank` alone was tried next: it
  damps the repeats of one term, but a chunk that repeats two of the
  terms still comes before a chunk with three of them once each (0.048
  against 0.046, measured). Postgres has no measure of how rare a term
  is; counting different terms is the nearest thing that needs no
  statistics.
- **The question is parsed by Postgres, from a bound parameter.** It is
  never written into a query as text. What is rewritten (`&` to `|`) is
  Postgres's own printed form of the parsed query, in which every term is
  quoted.
- **The search vector is written by the chunk stage**, in the same
  statement that inserts the chunk, so no chunk is without one. It was a
  column Postgres computed until the configurations became settings,
  which a generated column cannot read.
- **Arabic stop words are taken out of the question, in Python.**
  Postgres's Arabic configuration has no stop-word list, and a list of
  its own needs a file on the database server. Only the question's are
  removed (`ARABIC_STOP_WORDS` in `service.py`): a chunk's stop words are
  terms no question has, so they match nothing. Without the list, a
  chunk with "في", "من" and "عن" had three of the question's terms, and
  35 such chunks pushed the one with the question's real word out of the
  leg.
- **The re-ranker reads the chunk's text alone**, not the titles and
  heading the embedder is given. Not tuned.
- **The re-ranker has the last word.** The order of the merged list
  decides only which 30 chunks it reads, and the order between passages
  it scores the same.
- **The legs run one after the other**, on the request's one connection.
- **The queries are written as SQL text**, not built with the ORM: the
  vector leg has to keep the shape the per-model index can serve, an
  equality on `model` and an `ORDER BY` on the distance operator alone.
  They have no part a caller can change except the bound parameters; a
  filter that is not asked for is bound as NULL.
- **Eight passages, 30 per leg, 30 re-ranked** (`PASSAGE_LIMIT`,
  `LEG_LIMIT`, `CANDIDATE_LIMIT`). None is tuned; the eval harness will
  set them.

- **BGE-M3 stays the embedding model, over multilingual-e5.** Compared on
  the 24 current eval items (provisional, until the tuning set exists):
  end to end they tie; BGE-M3's vector leg alone leads in Arabic, ties
  in English and trails on cross-language items.
  The `arabic` full-text configuration stays too: `simple` ranked every
  Arabic item the same. Numbers in [evals](evals.md#the-embedding-and-local-model-comparison-provisional).

## Known costs and limits

- **No floor on the score here.** The best eight passages come back
  however low the re-ranker scored them. Deciding that nothing is good
  enough is answering's: a question whose best passage is under the
  threshold is refused there (see
  [answering](answering.md#refusal)).
- **The Arabic stop-word list is short and hand-made**: about seventy
  particles, pronouns and question words, normalised. A word fused with
  its prefix ("وفي", "بعد" as "وبعد") is not on it and stays a term.
- **Full-text search does nothing for a cross-language question**, except
  through numbers: an Arabic question has no word an English chunk holds,
  but "٢٠٢٣" and "2023" are now the same term. Such a question rests on
  the vector leg otherwise.
- **A document with no publication date is in no date range.**
- **A filter is checked after the vector index has chosen its
  neighbours** when Postgres plans the search through the index. A filter
  that keeps few chunks of a large corpus can then come back short from
  the vector leg. On the sizes tried (300 chunks, one of them in the
  document asked for) Postgres filtered first and found it. pgvector's
  `hnsw.iterative_scan` is the remedy if the corpus shows it.
- **A model other than BGE-M3 and multilingual-e5-large is searched
  without an index**; see
  [ingestion](ingestion.md#known-costs-and-limits).
- **Nothing bounds how many questions wait for the re-ranker.** They are
  scored one after the other, so the twentieth of twenty asked at once
  waits for nineteen passes. A caller who gives up leaves the queue; one
  who stays is served in turn. A limit on waiting questions belongs with
  the rate limit the route does not have yet
  ([answering](answering.md#known-costs-and-limits)).
- **Embedding the question holds one of the app's shared worker
  threads** for as long as the model takes, once per question. Neither
  model's result is cached.
- **Re-ranking is the larger cost of the two, and it grows with the
  candidates, not the corpus.** `bge-reranker-v2-m3` on an Apple-silicon
  Mac (MPS) scored 30 texts of 1,400 characters, a full set of
  candidates of nearly the largest chunk size, in 0.87 s (median of five
  calls). On a CPU it will be several times that; not measured.
- **The first question loads both models.** They are loaded on first
  use, not at startup. With BGE-M3 and `bge-reranker-v2-m3` the first
  `retrieve` took 16.7 s and the next four 0.25 to 1.0 s, against the six
  chunks of the fixture (one run of five questions, one of them Arabic).
- **The scores are far apart, not spread out.** In that run the passage
  that answered the question scored 0.94 to 0.996 and every other one
  under 0.002; for a question the report cannot answer the best was
  0.0004. A question that is one bare term scores low even on the right
  passage: "What about the dinar?" put the page that gives the figures
  in dinars first, at 0.0099. The refusal threshold has to be tuned with
  such questions in the set.
- **Not measured yet**: how long the searches take on a corpus of real
  size.

## Tests

`tests/retrieval/`:

- `test_retrieve.py` calls `retrieve` as answering does, on the ingested
  fixture PDF and on documents put in as rows. Each leg is seen alone:
  a question of stop words is one only vector search matches, and an
  embedding model nothing was embedded with leaves only full-text
  search. Covered: a word in another form (English), an exact Arabic
  word, an Arabic question spelt with vowel marks, hamza, alef maqsura or
  tatweel against plain text, Arabic-Indic digits against Western ones
  and back, an Arabic word in another form under the Arabic configuration
  and not under `simple`, a chunk with the question's term against 35
  repeating Arabic stop words, a question with no term in it (Arabic stop
  words only, too) or with the characters a full-text
  query is written in, a chunk with three of the question's terms once
  against 35 that repeat two of them, a chunk both legs find coming
  first, the
  re-ranker's order and score, how many candidates it is given, that no
  transaction is open while it reads, the document filter and the date
  range in each leg, the language filter in each leg (mixed chunks kept
  by both languages), and one document id passed as a string.
- `test_fusion.py`, unit tests of reciprocal rank fusion.
- `test_reranker.py`, the app's own re-ranker with the library's
  cross-encoder replaced by one that records how it is used: the limit
  on a pair's tokens, that questions asked at once are scored one after
  the other, that those waiting hold none of the shared worker threads,
  and that one given up on while it waits is never scored. A patch,
  because the real model cannot be run in a test; the stand-in takes the
  library's place in `sys.modules`, so torch is not imported.

The re-ranker is replaced by one that keeps the order it is given
(`OrderKeepingReranker` in `tests/helpers.py`), so what comes back is
what the legs and their fusion put forward. Scores are asserted only
where a test's own re-ranker fixes them. That a keyword-only question
cites the right page, that the app does not download a re-ranker, and
that a failing search does not put the question in the log, are tested
over HTTP in `tests/answering/`.
