# Documentation

How the API works and why it is built the way it is. The
[README](../README.md) covers installing and running it.

| Section | What is in it |
| ------- | ------------- |
| [API overview](api.md) | Every route, what it needs, and where the full reference is |
| [Concepts](concepts/index.md) | Topics that span several parts of the code |
| [Features](features/index.md) | One page per folder under `app/`: what it owns, its rules, and the decisions behind it |

## Which page do I want?

- "How do I call this endpoint?" Open `/docs` on a running server, or see
  the [API overview](api.md).
- "Why does the model never write a page number?" The
  [citations](concepts/citations.md) page.
- "How do I get a PDF into the database?" The
  [ingestion](features/ingestion.md) page.
- "Which events does a question produce, and in what order?" The
  [answering](features/answering.md) page.
- "How does the agent decide to search or to query a table, and which
  mode should the local model use?" The [agent](features/agent.md) page.
- "How good are the answers, and how do I check a change?" The
  [evals](features/evals.md) page.
- "How does the app reach Postgres, who commits, and how are tables
  made?" The [database](concepts/database.md) page.
- "What did this question cost, and where did its time go?" The
  [tracing](concepts/tracing.md) page.
- "Which database do the tests run in, and what is reset between them?" The
  [testing](concepts/testing.md) page.

## Keeping these pages true

Docs change in the same commit as the code they describe:

- A new folder under `app/` gets a page in `features/` and a row in
  `features/index.md`.
- A new topic that spans features gets a page in `concepts/` and a row in
  `concepts/index.md`.
- A new or changed route gets its row in `api.md`.
- A new setting gets its entry in `.env.example`, with a comment.
- A new rule, decision or limit goes on the page of the thing it is about.
- A changed behaviour: search `docs/` and `README.md` for the old one.
- A new command goes in the README's "Development" section and `AGENTS.md`.
