# Conversations

`app/conversations/`: keeping each answered question as a turn of its
conversation, so that a follow-up can be read against the turns before it
and an earlier conversation can be listed and opened again.

## What it owns

- The tables `conversation` and `turn` (migration `0006`).
- `GET /conversations` and `GET /conversations/{thread_id}`.
- What `POST /questions` ([answering](answering.md)) reads before a
  follow-up (`history`) and writes after a `final` (`record_turn`).
  Rewriting the follow-up is the [agent](agent.md#a-follow-up)'s.

The conversation list of the web app (ticket 31) builds on both routes and
on the `thread_id` of `final`.

## The modules

| Module | Holds |
| ------ | ----- |
| `models.py` | The two tables |
| `service.py` | A conversation's latest turns for a follow-up, keeping a turn, listing and reading conversations |
| `router.py` | The two routes |

## The tables

`conversation`: `id`, the thread id (a random UUID the server makes),
`created_at`, and `updated_at`, set again when a turn is added. Indexed on
`updated_at`, which the list is ordered by.

`turn`: the conversation it belongs to, its `position` from 1 (unique per
conversation), the `question` as the person wrote it, the `final` event's
`answer`, `refusal`, `sentences` and `citations` (JSONB, in the stream
contract's shapes), its `report` (JSONB, null except for a drafted
report), and `created_at`. Deleted with its conversation.

## How a question becomes a turn

1. `POST /questions` without `thread_id`: answered as any question. When
   the stream ends in a `final`, a conversation is made with the question
   as its turn 1, and the `final` sent carries its `thread_id`.
2. With `thread_id`: the conversation's latest five turns
   (`HISTORY_TURNS`) are read before anything else; an unknown id is a
   404 before the stream starts. The [agent](agent.md#a-follow-up)
   rewrites the follow-up into a standalone question and answers that.
   The `final` is kept as the next turn, the question as the person wrote
   it.

## Rules that are easy to break

- **A turn is kept only from a `final`.** A question that ends in an
  `error` leaves nothing: without `thread_id` it starts no conversation, so
  a client never holds a thread id with no turns.
- **The `final` is sent after its turn is committed**, since it carries
  the thread id. A turn that cannot be kept ends the stream in an `error`
  instead of a `final` that names a conversation not written.
- **A citation is kept as the answer gave it**, document id, title,
  locator and snippet, not as a reference to a chunk. Re-ingesting a
  document replaces its chunks; a reopened conversation still shows what
  was cited, and the locator still opens the page.
- **The question kept is the one the person wrote**, not the rewritten
  one: reopening a conversation shows what was asked.
- **Two questions answered at once on one thread** each lock the
  conversation's row before taking the next position, so they cannot
  take the same one (and the unique constraint would refuse it).

## Key decisions

- **The thread id is returned in `final`, not in a response header.** A
  header would have to be sent before the answer, so the conversation
  would exist before it is known whether there is a turn to keep in it.
  In `final` it names a conversation that holds the turn. The stream
  contract keeps its five events; `final` gains a field.
- **The list's title is the first question.** No model is asked to name a
  conversation: it would cost a call per conversation and could drift
  from what was asked.
- **The conversation's earlier turns are read from the database, not sent
  by the client.** A client could otherwise put words in the assistant's
  earlier answers that the rewrite would treat as said.

## Known costs and limits

- **Anyone who reaches the API can list and read every conversation.**
  There are no user accounts (the spec's demo login is one shared
  credential, and accounts are out of scope), so a conversation belongs to
  no one. The thread id is random, but the list hands every id out.
  Ticket 29 restricts the API to the web app.
- **Nothing is deleted.** No route deletes a conversation, and none
  expires.
- **The list is one page**: `limit` from 1 to 100, 50 by default, with no
  way to ask for the next page.

## Tests

`tests/conversations/`, over HTTP:

- `test_follow_ups.py`, with the fixture PDFs ingested and the scripted
  chat model, whose rewrite a test scripts: a question without a thread id
  starts a conversation that keeps its answer and citations; a follow-up
  that only makes sense with the turn before it is searched as the
  standalone question (the re-ranker records what it was asked) and
  cited to its page; a follow-up answered in its own language, Arabic in
  an English conversation and English in an Arabic one, kept as a
  refusal; only the latest five turns shown to the rewrite; a rewrite
  that is not a question; an unknown thread id (404, nothing asked or
  kept) and one that is not a UUID (422); a question ending in an error,
  new or a follow-up, keeps nothing; a turn that cannot be kept ends in
  an `error`.
- `test_conversations.py`, with conversations put in as rows
  (`make_conversation`): an empty list, the order and titles, the limit
  and its range, a conversation's turns in order with their citations
  and a refusal, an unknown and a malformed thread id.
