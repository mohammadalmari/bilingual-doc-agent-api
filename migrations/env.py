"""
How Alembic reaches the database.

Run by ``uv run alembic ...``, and by the tests against their own database.
Synchronous: psycopg 3 serves the same ``postgresql+psycopg://`` URL with or
without asyncio, and a migration has nothing to wait for.
"""

from logging.config import fileConfig

from alembic import context
from sqlalchemy import create_engine, pool
from sqlmodel import SQLModel

# Imported for its tables: autogenerate compares the database with them.
import app.agent.models
import app.conversations.models
import app.ingestion.models  # noqa: F401
from app.core.settings import get_settings

config = context.config

# Only when run from the command line. The tests build a Config without a
# file: fileConfig would switch off the loggers they assert on.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)


def _database_url() -> str:
    # The tests pass the URL of the database they created; everything else
    # uses the one the app is configured with.
    given = config.attributes.get("database_url")
    if isinstance(given, str):
        return given
    return get_settings().database_url.get_secret_value()


def run_migrations() -> None:
    # NullPool: a migration is one short-lived connection.
    engine = create_engine(_database_url(), poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=SQLModel.metadata)
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


run_migrations()
