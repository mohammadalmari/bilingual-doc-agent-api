# Documentation

How the API works and why it is built the way it is. The
[README](../README.md) covers installing and running it.

| Section | What is in it |
| ------- | ------------- |
| [API overview](api.md) | Every route, what it needs, and where the full reference is |
| [Concepts](concepts/index.md) | Topics that span several parts of the code |

There are no feature pages yet: `app/` holds only `core/`. The first feature
folder adds `features/index.md` and its own page.

## Which page do I want?

- "How do I call this endpoint?" Open `/docs` on a running server, or see
  the [API overview](api.md).
- "How does the app reach Postgres, and who commits?" The
  [database](concepts/database.md) page.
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
