#!/bin/sh
# Run once, by the database's superuser, when the compose database is first
# created. Later starts with the same volume skip it.
#
# The migrations need pgvector enabled already, and enabling it takes a right
# the app should not have (docs/concepts/database.md). So the superuser does
# that here and nothing else: the API and the migrations log in as `app`,
# which owns the database and its tables but is not a superuser. A hole in
# the app then cannot run programs in this container or read its files.
set -eu

psql --set ON_ERROR_STOP=1 --username postgres --dbname "$POSTGRES_DB" \
    --set password="$POSTGRES_PASSWORD" <<'SQL'
CREATE EXTENSION IF NOT EXISTS vector;
CREATE ROLE app LOGIN PASSWORD :'password';
-- The owner of the database owns its public schema too (pg_database_owner),
-- which is what the migrations need to create tables in it.
ALTER DATABASE bilingual_doc_agent OWNER TO app;
-- POSTGRES_PASSWORD is app's now, and the API holds it. Without a password
-- the superuser cannot log in over the network at all, only through this
-- container's own socket: `docker compose exec db psql --username postgres`.
ALTER ROLE postgres PASSWORD NULL;
SQL
