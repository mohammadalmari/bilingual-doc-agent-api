---
name: implement
description: The steps for building a ticket, feature or fix in this repo, in order - understand, implement, check, run it, test, review by two separate agents, document. Use whenever asked to implement, build, add or fix something here, or to pick up a ticket.
argument-hint: "[ticket number or path]"
---

# Implementing a change

Eight steps, in this order. Each one ends with something you can show: a
list, a command's output, a report. Don't start a step until the one before
it has that.

The ticket: $ARGUMENTS

## 1. Understand

Read, before any code:

- **The ticket.** Tickets are files in the workspace folder that holds this
  repo: `../.scratch/<feature>/issues/NN-<slug>.md`, with the spec beside
  them at `../.scratch/<feature>/spec.md`. Given a number, find the file.
  Given no ticket, work from what was asked and say so.
- **The parts of the spec the ticket rests on.**
- **`../GLOSSARY.md`** for the terms the ticket uses, and any ADR in
  `../docs/adr/` that covers the area.
- **The code it touches**, and the page for it in `docs/` if there is one.

Then write down, in your reply:

- What is to be built, in two or three sentences, in the glossary's words.
- The acceptance criteria, as a checklist.
- The cases to test: the normal path, each way it is refused, each state it
  must leave behind. From the ticket, not from an implementation.
- What is out of scope.

Stop and ask if the ticket is blocked by one that isn't done, if a
criterion can be read two ways, or if doing it would contradict an ADR.
A wrong guess here costs every later step.

## 2. Implement

- Read the skill for what you are about to write before writing it:
  `fastapi` for routes, dependencies, Pydantic models and streaming.
- Follow `AGENTS.md`: the app factory, the one `Settings` class, production
  as the default, strict types.
- Build what the criteria ask for and nothing else. No refactoring on the
  way past; note it instead.
- Name things with the glossary's words.
- Dependencies with `uv add`. A new setting gets its `.env.example` entry
  now, not in step 7.
- Docstrings on routes are part of the code: FastAPI publishes them.

For a bug, do step 5's first test before this step: a test that fails
because of the bug.

## 3. Check

```bash
uv run ruff format .
uv run ruff check .
uv run ty check
```

All three pass before going on. Fix the cause; a suppression names its rule
and has a reason.

In Claude Code two hooks do this on their own: each edited Python file is
formatted, and a turn cannot end while changed Python fails lint or types.
Run the commands here anyway. The hooks are the net, not the step.

## 4. Run it

Checks passing does not mean it works. Use the feature the way its caller
will:

```bash
FASTAPI_DEBUG=true uv run fastapi dev
```

- A route: call it with `curl` (`curl -N` for a stream). The normal case,
  one refusal, and for anything that handles text, once in Arabic and once
  in English.
- A command or a function with no route: run it, or call it with
  `uv run python -c`.

Keep the command and its output: that is the evidence, and step 8 reports
it. Stop the server when done.

Something behaves wrong: it becomes the first test of step 5, written to
fail, before the fix.

It cannot be run here (no database, no model key): say exactly that. Don't
describe it as working.

## 5. Test

Follow the `testing` skill. In short:

- One test per case from step 1's list, at the level the skill says.
- See each new test fail once: break the behaviour, watch it go red,
  restore it.
- `uv run pytest --cov` passes, and so does step 3 again.
- A test that failed once is a failing test. Find out why before going on;
  never report it as flaky. One that depends on timing is fixed to wait for
  the thing it needs.

## 6. Review

Two reviews by two separate agents, each in a fresh context, at the same
time:

- **`code-reviewer`**: the ticket's criteria, bugs, conventions, the tests.
- **`security-reviewer`**: attack paths through what was added.

Give each one the ticket's path and what to compare against (`main`, or
"uncommitted"). Nothing else: not what you built, not why, not what you are
unsure of. A reviewer told the author's reasoning tends to agree with it.
The one exception is a decision the maintainer made that the ticket does
not record: pass it on in the maintainer's words, as part of the ticket.

Their definitions are `.claude/agents/code-reviewer.md` and
`.claude/agents/security-reviewer.md`. An agent without subagents starts a
fresh session for each, with that file as its instructions.

Then, for each finding:

1. Check that it is real: read the line, reproduce it.
2. Real and a bug or a hole: write the test that shows it, then fix it.
3. Real and not a bug: fix it.
4. Not real, or not worth doing: say why, in one line. Don't fix what isn't
   broken to make a reviewer happy.

After the fixes:

- Repeat steps 3 and 5 in full.
- A fix that changed code that runs, not only a test or a page of docs:
  do step 4 again for what it touched.
- The fixes changed how the feature works: review once more, and only once.
  What a second round of fixes changes goes unreviewed; say so in the
  report.

The same holds for a fix made after the commit, such as a failure in CI:
checks, tests and step 4 again before it is committed.

## 7. Document

Follow the `documentation` skill: go down its "Keeping the pages true" list
against the change. Docs go in the same commit as the code.

## 8. Report

End with:

- Each acceptance criterion: met or not, and the evidence (the test, or
  step 4's command and output).
- What was run and its result: checks, tests, coverage.
- Each review finding and what was done with it.
- Anything not done, not verified, or left for a person to decide.

Scratch files (a trial script, a sample document, a screenshot) are made
outside the repo, in a temporary folder, and never in its root.

Don't commit unless asked. Stage files by name, not with `git add -A`, and
read `git status` first. When asked: one commit with code, tests and docs
together, in the style of `git log` (`feat(scope): ...`).

## Smaller changes

A typo, a comment, a one-line config change does not need all eight steps. Do
the ones that apply and say which you skipped and why. Anything that
changes behaviour gets steps 3, 5 and 6 at least.
