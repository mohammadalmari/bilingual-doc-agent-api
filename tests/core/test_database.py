"""
The database the app and the tests share: which one it is, what it has, that
a test starts with it empty, and how the connection string is read. Through
the app's own session factory; the connection-string tests need no database.
"""

import pytest
from asgi_lifespan import LifespanManager
from pydantic import SecretStr
from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import OperationalError
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.settings import Settings
from app.main import create_app
from tests.conftest import EmptyTables
from tests.helpers import UNREACHABLE_DATABASE_URL

pytestmark = pytest.mark.anyio


async def _scalar(db: AsyncSession, sql: str) -> object:
    return (await (await db.connection()).execute(text(sql))).scalar_one()


# --- which database ---


async def test_the_app_is_connected_to_this_runs_own_database(
    db: AsyncSession, database_name: str, server_url: SecretStr
) -> None:
    """Guards development data: tests never run in the database .env names."""
    connected_to = await _scalar(db, "SELECT current_database()")

    assert connected_to == database_name
    assert connected_to != make_url(server_url.get_secret_value()).database


async def test_pgvector_is_enabled(db: AsyncSession) -> None:
    """Fails on a plain Postgres image: the vector type comes from the extension."""
    distance = await _scalar(db, "SELECT '[1,2,3]'::vector <-> '[1,2,4]'::vector")

    assert distance == 1.0


async def test_startup_fails_when_the_database_is_unreachable(settings: Settings) -> None:
    """Better a process that won't start than one that fails its first request."""
    unreachable = settings.model_copy(update={"database_url": SecretStr(UNREACHABLE_DATABASE_URL)})
    app = create_app(unreachable)

    with pytest.raises(OperationalError):
        async with LifespanManager(app):
            pass


# --- emptied between tests ---
# Two tests that each expect an empty table and leave a row behind. Whichever
# runs second fails if the first one's row survived. That shows the emptying
# happens after a test, but only when both run in one database: always in a
# serial run, which is what CI does, by chance with `-n`. The test after them
# shows that the emptying works, wherever it runs.


async def _expect_empty_then_leave_a_row(db: AsyncSession) -> None:
    connection = await db.connection()
    await connection.execute(text("CREATE TABLE IF NOT EXISTS leftovers (id serial PRIMARY KEY)"))

    rows_before = (await connection.execute(text("SELECT count(*) FROM leftovers"))).scalar_one()
    await connection.execute(text("INSERT INTO leftovers DEFAULT VALUES"))
    await db.commit()

    assert rows_before == 0


async def test_a_row_one_test_commits_is_gone_in_the_next(db: AsyncSession) -> None:
    await _expect_empty_then_leave_a_row(db)


async def test_a_row_one_test_commits_is_gone_in_the_next_either_way_round(
    db: AsyncSession,
) -> None:
    await _expect_empty_then_leave_a_row(db)


async def test_emptying_removes_committed_rows_and_restarts_ids_but_keeps_the_table(
    db: AsyncSession, empty_tables: EmptyTables
) -> None:
    await _expect_empty_then_leave_a_row(db)

    await empty_tables()

    assert await _scalar(db, "SELECT count(*) FROM leftovers") == 0
    assert await _scalar(db, "INSERT INTO leftovers DEFAULT VALUES RETURNING id") == 1


# --- the connection string ---


@pytest.mark.parametrize(
    "given",
    [
        "postgresql://user:pass@db.example.com:5432/docs",  # what tooling prints
        "postgres://user:pass@db.example.com:5432/docs",  # what some hosts hand out
        "postgresql+psycopg://user:pass@db.example.com:5432/docs",  # already explicit
    ],
)
def test_any_postgres_url_is_opened_with_the_async_driver(given: str) -> None:
    settings = Settings(_env_file=None, debug=True, DATABASE_URL=given)

    url = make_url(settings.database_url.get_secret_value())

    assert url.drivername == "postgresql+psycopg"
    assert (url.username, url.password, url.host, url.port, url.database) == (
        "user",
        "pass",
        "db.example.com",
        5432,
        "docs",
    )


def test_the_connection_string_is_not_shown_when_settings_are_printed() -> None:
    settings = Settings(
        _env_file=None, debug=True, DATABASE_URL="postgresql://user:hunter2@localhost/docs"
    )

    assert "hunter2" not in repr(settings)
