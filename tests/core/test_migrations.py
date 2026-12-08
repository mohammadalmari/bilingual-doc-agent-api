"""
The migrations against the models: the test database is built by the
migrations, and here it is compared with the tables the code declares.

A table that only the database has is not looked at: other tests make
tables of their own in it.
"""

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from asyncer import asyncify
from pydantic import SecretStr
from sqlalchemy import NullPool, create_engine
from sqlalchemy.schema import SchemaItem
from sqlmodel import SQLModel

import app.agent.models
import app.conversations.models
import app.ingestion.models  # noqa: F401 - declares the tables being compared

pytestmark = pytest.mark.anyio


def _differences(url: SecretStr) -> list[object]:
    def compared(
        _item: SchemaItem, name: str | None, kind: str, reflected: bool, _other: object
    ) -> bool:
        if kind == "table" and reflected:
            return name in SQLModel.metadata.tables
        return True

    engine = create_engine(url.get_secret_value(), poolclass=NullPool)
    try:
        with engine.connect() as connection:
            context = MigrationContext.configure(connection, opts={"include_object": compared})
            return list(compare_metadata(context, SQLModel.metadata))
    finally:
        engine.dispose()


async def test_the_migrated_database_has_the_tables_the_models_declare_column_for_column(
    database_url: SecretStr, _test_database: None
) -> None:
    """A model changed without a migration works in no deployed database."""
    differences = await asyncify(_differences)(database_url)

    assert differences == []
