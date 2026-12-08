#!/bin/sh
# Writes compose/langfuse.env: fresh secrets for the tracing profile's
# services (compose.yaml, `--profile tracing`), and the sign-in for
# Langfuse's web interface. Run once, before the profile's first start:
#
#   sh compose/langfuse-secrets.sh
#
# It never overwrites the file: Langfuse's volumes keep the secrets they were
# first started with, and new ones would lock it out of its own data. To
# start over, remove the volumes (`docker compose --profile tracing down -v`)
# and the file, then run this again.
#
# It also prints a project key pair for the API to send traces with. Langfuse
# makes the project with those keys on its first start, so they go in the
# environment compose reads before that start.
set -eu

cd "$(dirname "$0")"
target=langfuse.env

if [ -e "$target" ]; then
  echo "compose/$target exists already; see this script's header to start over." >&2
  exit 1
fi

secret() { openssl rand -hex "$1"; }

db_password=$(secret 24)
minio_password=$(secret 24)
user_password=$(secret 12)

# Readable by its owner only.
umask 077
cat >"$target" <<EOF
# Written by compose/langfuse-secrets.sh. Never committed.
POSTGRES_PASSWORD=$db_password
DATABASE_URL=postgresql://langfuse:$db_password@langfuse-db:5432/langfuse
CLICKHOUSE_PASSWORD=$(secret 24)
REDIS_AUTH=$(secret 24)
MINIO_ROOT_PASSWORD=$minio_password
LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY=$minio_password
LANGFUSE_S3_MEDIA_UPLOAD_SECRET_ACCESS_KEY=$minio_password
NEXTAUTH_SECRET=$(secret 32)
SALT=$(secret 32)
ENCRYPTION_KEY=$(secret 32)
LANGFUSE_INIT_USER_EMAIL=operator@example.com
LANGFUSE_INIT_USER_NAME=Operator
LANGFUSE_INIT_USER_PASSWORD=$user_password
EOF

cat <<EOF
Wrote compose/$target.

Langfuse's sign-in, once the profile is up (http://localhost:3000):
  operator@example.com / $user_password

If they are not set yet, add the project's keys to the environment compose
reads, beside FASTAPI_TRACING=true:
  LANGFUSE_PUBLIC_KEY=pk-lf-$(secret 16)
  LANGFUSE_SECRET_KEY=sk-lf-$(secret 16)
EOF
