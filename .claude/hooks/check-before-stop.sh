#!/usr/bin/env bash
# Stop hook: the agent may not end a turn while Python it has changed fails
# the checks that pre-commit and CI run. An instruction to "run the checks"
# works most of the time; this is for the rest.
set -u

input=$(cat)

# The agent is already continuing because this hook blocked it once. Let it
# stop now, so a failure it cannot fix is reported instead of looped on.
if [ "$(jq -r '.stop_hook_active // false' <<<"$input")" = "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-$(pwd)}" || exit 0

# Only when Python has changed since the last commit: a turn that answered a
# question, or one whose work is already committed, has nothing to check.
if [ -z "$(git status --porcelain -- '*.py' '*.pyi' 2>/dev/null)" ]; then
  exit 0
fi

failures=""
check() {
  local output
  if ! output=$("$@" 2>&1); then
    # The end of the output has the summary; the whole of it can be long.
    failures+=$'\n'"--- failed: $*"$'\n'"$(tail -n 40 <<<"$output")"$'\n'
  fi
}

check uv run --locked ruff format --check .
check uv run --locked ruff check .
check uv run --locked ty check

if [ -n "$failures" ]; then
  {
    echo "Changed Python does not pass the checks yet."
    echo "$failures"
    echo "Fix the cause (see AGENTS.md, Commands). If something here cannot"
    echo "be fixed in this turn, say which check fails and why in your reply."
  } >&2
  # Exit 2 keeps the agent working, with the text above as the reason.
  exit 2
fi
