# Features

One page per folder under `app/`: what the folder owns, the rules that are
easy to break in it, and the decisions behind it. `app/core/` has no page;
what it holds is covered by the [concepts](../concepts/index.md).

| Page | What it covers |
| ---- | -------------- |
| [Ingestion](ingestion.md) | The sources manifest and its download, the grader report, the corpus tables, the three stages (extract, chunk, embed) and the command that runs them, the embedding model |
| [Retrieval](retrieval.md) | The retrieval function: vector and full-text search, their fusion, the re-ranker, the filters |
| [Agent](agent.md) | The LangGraph agent: the tools `search_documents`, `query_table` and `draft_report`, free tool choice and the fixed router, `FASTAPI_AGENT_MODE` |
| [Answering](answering.md) | `POST /questions`, the stream contract, the chat model interface, turning passage handles into citations |
| [Conversations](conversations.md) | Each answered question kept as a turn of its conversation under a thread id; `GET /conversations` and one conversation with its turns |
| [Documents](documents.md) | `GET /documents/{id}` and its file: a corpus document's details (titles, page labels) and original file, with byte ranges, for opening a citation |
| [Tables](tables.md) | A spreadsheet's sheets as real tables, the table catalogue, `query_table` and its guards, the rows behind a sheet locator |
| [Evals](evals.md) | The eval dataset, the eval command, the scores, the pinned judge and its cache, the price table, the run file |

A question passes through all four: ingestion filled the tables, the agent
finds passages in them with its tools (retrieval, and a table query),
answering shows the passages to the chat model and streams the cited
answer. [Citations](../concepts/citations.md) follows one
citation through them. [Evals](evals.md) asks the dataset's questions
through the same agent and scores what comes back.

## Adding a feature

Create the page with the feature outline (see the `documentation` skill) and
add a row here.
