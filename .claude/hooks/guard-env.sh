#!/usr/bin/env bash
# PreToolUse hook (Read|Edit|Write|Bash): keep agents out of the real
# environment files, and leave .env.example open.
#
# .env holds real secrets. .env.example holds none, and a change that adds a
# setting has to edit it. A permission rule on ".env" turned out to block
# both, and only for the file tools: a shell command could still read or
# write .env. This hook covers the file tools and the shell, and tells the
# two files apart.
#
# It is a guard against the ordinary case, not a sandbox: a command that
# builds the name indirectly is not caught.
set -u

input=$(cat)
tool=$(jq -r '.tool_name // empty' <<<"$input")

refuse() {
  {
    echo "$1 is an environment file with real secrets. Agents don't read,"
    echo "write, list or copy it. Work from .env.example, which you may read"
    echo "and edit, and ask the maintainer to change the real file."
  } >&2
  # Exit 2 blocks the call and shows the agent the text above.
  exit 2
}

# .env and .env.<anything> are secret, except .env.example.
is_secret() {
  case "$1" in
    .env.example) return 1 ;;
    .env | .env.*) return 0 ;;
    *) return 1 ;;
  esac
}

if [ "$tool" = "Bash" ]; then
  command=$(jq -r '.tool_input.command // empty' <<<"$input")
  # A glob on the name (.env*, .env?) reaches the real file too.
  if grep -qE '(^|[^[:alnum:]_.-])\.env[*?[]' <<<"$command"; then
    refuse "A pattern starting with .env"
  fi
  # Every file-like mention of .env or .env.<suffix>. "process.env.NAME" and
  # ".venv" are not mentions: the dot must start the name.
  while IFS= read -r name; do
    [ -n "$name" ] || continue
    if is_secret "$name"; then refuse "$name"; fi
  done < <(grep -oE '(^|[^[:alnum:]_.-])\.env(\.[[:alnum:]_-]+)*' <<<"$command" | sed -E 's/^[^.]//')
  exit 0
fi

file=$(jq -r '.tool_input.file_path // empty' <<<"$input")
[ -n "$file" ] || exit 0
name=${file##*/}
if is_secret "$name"; then refuse "$name"; fi
exit 0
