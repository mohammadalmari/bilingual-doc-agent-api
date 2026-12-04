#!/usr/bin/env bash
# PostToolUse hook (Edit|Write): format the Python file that was just edited,
# with the locked ruff, the same one pre-commit and CI use.
#
# Format only. `ruff check --fix` is deliberately not run here: in the middle
# of a change it deletes an import before the code that uses it is written.
# Lint and types are checked when the turn ends (check-before-stop.sh).
set -u

file=$(jq -r '.tool_input.file_path // empty')

case "$file" in
  *.py | *.pyi) ;;
  *) exit 0 ;;
esac

project=${CLAUDE_PROJECT_DIR:-$(pwd)}
# A file outside the project (a scratch file, another repo) is not ours.
case "$file" in
  "$project"/*) ;;
  *) exit 0 ;;
esac
[ -f "$file" ] || exit 0

cd "$project" || exit 0
if ! output=$(uv run --locked ruff format --force-exclude --quiet "$file" 2>&1); then
  # Usually a syntax error. Exit 2 sends this to the agent; the edit stands.
  echo "ruff format could not format $file:" >&2
  echo "$output" >&2
  exit 2
fi
