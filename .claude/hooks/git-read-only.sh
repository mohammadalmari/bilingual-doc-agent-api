#!/usr/bin/env bash
# PreToolUse hook (Bash) for the reviewer agents. A reviewer needs the shell
# to read the diff, search the code and list a folder, and a shell can also
# write; this keeps it to one plain read command at a time. Named in each
# agent's frontmatter.
set -u

command=$(jq -r '.tool_input.command // empty')

refuse() {
  {
    echo "Reviewers are read-only. $1"
    echo "Allowed, one per call, with no pipes, redirection or chaining:"
    echo "  git diff | log | show | status | ls-files | blame | merge-base | rev-parse"
    echo "  git grep -n 'text'        search tracked files (two patterns: -e one -e two)"
    echo "  ls <folder>               list a folder, such as ../docs/adr"
    echo "git may take -C <folder> first. Read files with Read."
  } >&2
  # Exit 2 blocks the call and shows the reviewer the text above.
  exit 2
}

# Chaining, pipes, redirection, substitution, or a second line. This also
# refuses a "|" inside a quoted search pattern: use -e twice instead.
case "$command" in
  *[\;\&\|\>\<\`\$]* | *$'\n'*) refuse "No shell operators." ;;
esac

git_read='^git([[:space:]]+-C[[:space:]]+[^[:space:]]+)?[[:space:]]+(diff|log|show|status|ls-files|blame|merge-base|rev-parse|grep)([[:space:]]|$)'
list='^ls([[:space:]]|$)'
if ! [[ "$command" =~ $git_read || "$command" =~ $list ]]; then
  refuse "Not a read command."
fi

# Options that make a read command write a file, run another program, or
# read files git does not track (which is where secrets live).
case "$command" in
  *--output* | *--ext-diff* | *--textconv* | *--open-files-in-pager* | *" -O"* | *--no-index*)
    refuse "That option is not allowed."
    ;;
esac
