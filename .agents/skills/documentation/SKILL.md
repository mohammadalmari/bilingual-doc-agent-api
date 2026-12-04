---
name: documentation
description: How this repo is documented - what goes in docs/, the README, .env.example, docstrings and comments, and the outline every docs page follows. Use when writing or updating documentation, when a change adds a feature, a route, a setting or a decision, or when reviewing whether docs still match the code.
---

# Documentation

The docs describe the code as it is and record why it is that way. What the
code does is in the code; a page earns its place by recording the reason,
the rule, or the mistake that led to it.

## Where things go

| What | Where |
| ---- | ----- |
| Installing, running, configuring, the development commands | `README.md` |
| Every environment variable, with a comment on what it does | `.env.example` |
| Request and response shapes, field rules, error codes | Nowhere by hand: FastAPI generates them (`/docs`, `/openapi.json`) |
| A map of every route: what it needs and what it is for | `docs/api.md` |
| One feature: what it owns, its rules, its decisions | `docs/features/<name>.md`, one page per folder under `app/` |
| A topic that spans features (retrieval, citations, security, testing) | `docs/concepts/<topic>.md` |
| What a module is for and what it must not do | The module's docstring |
| Why a line is the way it is | A short comment beside it |
| What the conventions are, for whoever writes code here | `AGENTS.md` and the skills |
| A domain term | `GLOSSARY.md` in the workspace folder, not here |
| A decision that is hard to reverse | An ADR in the workspace folder; pages here cite it as "ADR 4" |

`docs/README.md` is the index: a row per section and a short "which page do
I want?".

## Keeping the pages true

Docs change in the same commit as the code they describe. For each change,
go down this list:

- A new folder under `app/` gets a page in `docs/features/` and a row in
  `docs/features/index.md`.
- A new topic that spans features gets a page in `docs/concepts/` and a row
  in `docs/concepts/index.md`.
- A new or changed route gets its row in `docs/api.md`.
- A new setting gets its entry in `.env.example`, with a comment, and a
  mention in the README if someone must set it to run the app.
- A new rule, a decision between alternatives, or a limit found while
  building goes on the feature's page, under the heading it belongs to.
- A changed behaviour: search `docs/` and `README.md` for the old one and
  correct every place.
- A new command or check goes in the README's "Development" section and in
  `AGENTS.md`.

If `docs/` does not exist yet, the first feature creates `docs/README.md`
and the two index pages along with its own page.

A change that touches none of these needs no docs change. Say so rather
than writing a page for the sake of one.

## The outlines

Every page of a kind has the same headings, so a reader knows where to
look. The full outlines, with an example of each section, are in
[references/outlines.md](references/outlines.md). In short:

**A feature page** (`docs/features/<name>.md`):

1. One line: the folder, and what it does
2. What it owns (tables, routes, what builds on it)
3. The modules (a table: module, what it holds)
4. The tables (fields and indexes, with the reason for each index)
5. Rules that are easy to break
6. Key decisions
7. Known costs and limits
8. Tests

**A concept page** (`docs/concepts/<topic>.md`):

1. What is this?
2. Why (the question a reader would ask: "Why two legs?", "Why handles?")
3. Where the code is (a table: what, where)
4. How it works
5. What a first-time reader should know

Leave a heading out when the page has nothing for it. Don't add an empty
one.

## How to write them

- **Lead with the rule, then the reason.** "**A handle the model was not
  shown is stripped**, not trusted: the model can invent one that happens to
  look valid." The bold part is what must stay true; the rest is why.
- **Say what was rejected.** A decision is only recorded if the page names
  the alternative and why it lost.
- **Give numbers with how they were measured.** "20 at once took 0.1 s" and
  what was run to get it. No "fast", "scalable" or "robust".
- **Record the mistake.** If the first version did it another way and that
  was wrong, say what it did and what went wrong. That is the sentence that
  stops someone from doing it again.
- **State the limits.** What the feature does not do, and what would break
  it, under "Known costs and limits".
- **Use the glossary's words.** If the glossary says "passage handle", the
  page does not say "citation id". A concept with no glossary term is a
  sign to stop and check.
- **Plain sentences, present tense, no history.** The page says how things
  are. How they came to be is in the commit log, except for a recorded
  mistake.
- **Tables for where and what, prose for why.**
- **Both languages where it matters.** An example of text handling shows an
  Arabic case and an English one.
- **Never copy what is generated.** No request or response bodies, no field
  lists, no list of settings outside `.env.example`.
- **Link, don't repeat.** A rule lives on one page; others link to it.
- Wrap lines at 79 columns. Relative links between pages.

## Docstrings and comments

- A module's docstring says what the module is for, what depends on it, and
  any rule about what it may import. See `app/core/settings/environment.py`.
- A function gets a docstring when its name and types don't say enough:
  why it exists, what it guarantees, what the caller must not do. Not a
  restatement of the signature, and no `Args:`/`Returns:` sections that
  repeat the type hints.
- A route's docstring is public: FastAPI puts it in the generated
  reference. Write it for someone calling the API.
- Comments say why, not what, and stay short.

## Before saying the docs are done

- Each item of "Keeping the pages true" was checked against the change.
- Every path, command, route and setting name on a touched page exists:
  open it or run it.
- No page states something the tests or the code contradict.
