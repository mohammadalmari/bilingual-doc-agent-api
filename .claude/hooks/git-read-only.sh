#!/usr/bin/env bash
# PreToolUse hook (Bash) for the reviewer agents. A reviewer needs the shell
# to read the diff, and a shell can also write; this keeps it to one plain
# git read command at a time. Named in each agent's frontmatter.
set -u

command=$(jq -r '.tool_input.command // empty')

refuse() {
  {
    echo "Reviewers are read-only. $1"
    echo "Allowed: one of git diff, log, show, status, ls-files, blame,"
    echo "merge-base, rev-parse per call, with no pipes, redirection or"
    echo "chaining. Use Read, Grep and Glob for everything else."
  } >&2
  # Exit 2 blocks the call and shows the reviewer the text above.
  exit 2
}

# Chaining, pipes, redirection, substitution, or a second line.
case "$command" in
  *[\;\&\|\>\<\`\$]* | *$'\n'*) refuse "No shell operators." ;;
esac

if ! [[ "$command" =~ ^git[[:space:]]+(diff|log|show|status|ls-files|blame|merge-base|rev-parse)([[:space:]]|$) ]]; then
  refuse "Not a git read command."
fi

# Options that make a read command write a file or run another program.
case "$command" in
  *--output* | *--ext-diff* | *--textconv*) refuse "That option is not allowed." ;;
esac
