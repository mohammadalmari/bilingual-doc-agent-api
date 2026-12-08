"""
Shared fixtures.

Tests run against a real Postgres with pgvector, in a database with a random
name that exists only for this run (one per worker when run in parallel). Its
tables are made by the app's own migrations and emptied after every test, so
tests can't see each other's data, and the database is dropped at the end.

Which server: ``TEST_DATABASE_URL`` if set, else ``DATABASE_URL``, else the
app's default. Both are read from the environment or ``.env``. The database
that URL names is only connected to, to create and drop the test one; nothing
in it is read or written.

Building an app costs time, so tests share one. A module that needs a
different one (production mode, say) overrides the module-scoped
``settings_overrides`` fixture and gets its own.

No test loads or calls a real model. The embedder and the re-ranker are
replaced by deterministic ones for every test; the chat model by one that
fails until a test scripts it (``tests/answering/conftest.py``).

Async tests opt in with ``pytestmark = pytest.mark.anyio`` at the top of the
module.
"""

import os
import uuid
from collections.abc import AsyncGenerator, Awaitable, Callable, Sequence
from datetime import date
from pathlib import Path
from typing import Any, NoReturn, Protocol, cast

import pytest
from alembic import command
from alembic.config import Config
from asgi_lifespan import LifespanManager
from asyncer import asyncify
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import NullPool, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

# The tests pin every setting they depend on, so nothing may leak in from the
# shell: drop all FASTAPI_* variables, and the service credential, for this
# process. Then turn debug on,
# because importing app.main builds the module-level app from the environment
# (the tests never use that app), and outside debug it refuses to start
# without FASTAPI_ALLOWED_HOSTS.
for _name in [name for name in os.environ if name.startswith("FASTAPI_")]:
    del os.environ[_name]
os.environ.pop("API_SERVICE_TOKEN", None)
os.environ["FASTAPI_DEBUG"] = "true"

from app.answering.chat_model import get_chat_model  # noqa: E402
from app.core.database import SessionFactory  # noqa: E402
from app.core.settings import Settings, get_settings  # noqa: E402
from app.core.settings.environment import ROOT_DIR  # noqa: E402
from app.ingestion.chunk import chunk  # noqa: E402
from app.ingestion.embed import embed  # noqa: E402
from app.ingestion.embedder import get_embedder  # noqa: E402
from app.ingestion.extract import extract  # noqa: E402
from app.ingestion.models import Document  # noqa: E402
from app.main import create_app  # noqa: E402
from app.retrieval.reranker import get_reranker  # noqa: E402
from app.tables.extract import extract_spreadsheet  # noqa: E402
from tests.helpers import (  # noqa: E402
    ARABIC_REPORT,
    ARABIC_REPORT_PDF,
    BROKEN_REPORT,
    BROKEN_REPORT_PDF,
    ENGLISH_REPORT,
    ENGLISH_REPORT_PDF,
    FULL_TEXT,
    REGIONAL_FIGURES,
    SERVICE_TOKEN,
    SPREADSHEET,
    TABLES_REPORT,
    TABLES_REPORT_PDF,
    HashingEmbedder,
    OrderKeepingReranker,
    bearer,
    page_row,
)

# asgi-lifespan gives startup 5 seconds by default, which a busy database
# server can exceed; a slow start should be slow, not an error.
STARTUP_TIMEOUT = 30


class DatabaseUrls(BaseSettings):
    """Where the tests may find a Postgres. Nothing else is read from .env."""

    model_config = SettingsConfigDict(
        env_file=ROOT_DIR / ".env", env_ignore_empty=True, extra="ignore"
    )

    test_database_url: SecretStr | None = Field(default=None, validation_alias="TEST_DATABASE_URL")
    database_url: SecretStr | None = Field(default=None, validation_alias="DATABASE_URL")


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


# --- the test database ------------------------------------------------------


@pytest.fixture(scope="session")
def database_name() -> str:
    """With pytest-xdist each worker is its own session, so each gets its own."""
    return f"test_{uuid.uuid4().hex}"


@pytest.fixture(scope="session")
def server_url() -> SecretStr:
    """A database on the server the tests may use, to create theirs from."""
    urls = DatabaseUrls()
    url = urls.test_database_url or urls.database_url
    # Through Settings either way, so that the URL is read as the app reads
    # it; with neither set, the shell's DATABASE_URL or the app's default.
    values: dict[str, Any] = {} if url is None else {"DATABASE_URL": url}
    return Settings(_env_file=None, debug=True, **values).database_url


@pytest.fixture(scope="session")
def database_url(server_url: SecretStr, database_name: str) -> SecretStr:
    """The same server and credentials, pointing at this run's own database."""
    url = make_url(server_url.get_secret_value()).set(database=database_name)
    return SecretStr(url.render_as_string(hide_password=False))


def _migrate(url: SecretStr) -> None:
    """Bring a database to the newest migration, as `alembic upgrade head` does."""
    # Built without alembic.ini, whose logging setup would switch off the
    # loggers the tests listen to.
    config = Config()
    config.set_main_option("script_location", str(ROOT_DIR / "migrations"))
    config.attributes["database_url"] = url.get_secret_value()
    command.upgrade(config, "head")


def _one_off_engine(url: SecretStr) -> AsyncEngine:
    # AUTOCOMMIT: CREATE and DROP DATABASE cannot run inside a transaction.
    # NullPool: no connection may stay open to a database about to be dropped.
    return create_async_engine(
        url.get_secret_value(), isolation_level="AUTOCOMMIT", poolclass=NullPool
    )


@pytest.fixture(scope="session")
async def _test_database(
    server_url: SecretStr, database_url: SecretStr, database_name: str
) -> AsyncGenerator[None]:
    """
    Create the database before the first app starts and drop it at the end.

    Once per run, not per test: a database per test would also mean an app
    and a connection pool per test.
    """
    server = _one_off_engine(server_url)
    # The name is ours (`test_` and hex digits), so quoting it is enough.
    async with server.connect() as connection:
        await connection.execute(text(f'CREATE DATABASE "{database_name}"'))
    try:
        # An extension belongs to one database, so having it in the server's
        # other databases does not put it in this one.
        database = _one_off_engine(database_url)
        async with database.connect() as connection:
            await connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        await database.dispose()
        # The tables come from the migrations, so the tests run against the
        # schema a deployment has. Alembic blocks; keep it off the event loop.
        await asyncify(_migrate)(database_url)
        yield
    finally:
        async with server.connect() as connection:
            # FORCE: a connection a failed test left open must not leave the
            # database behind.
            await connection.execute(text(f'DROP DATABASE "{database_name}" WITH (FORCE)'))
        await server.dispose()


# --- settings ---------------------------------------------------------------


def _build_settings(database_url: SecretStr, scratch: Path, overrides: dict[str, Any]) -> Settings:
    values: dict[str, Any] = {
        "debug": True,
        # Pinned, so that the defaults changing can't change what the tests
        # assert on.
        "cors_allowed_origins": [],
        "cors_allow_credentials": False,
        # Not a key. Set so that production-mode apps start, and so that one
        # in the developer's shell is never used.
        "ANTHROPIC_API_KEY": "not-a-key",
        # What the shared client sends, as the web app would.
        "API_SERVICE_TOKEN": SERVICE_TOKEN,
        # Production-mode apps write log files; keep them out of the project.
        "log_dir": scratch / "logs",
        # The fixed router: the path the answering tests were written for
        # before the agent, which they keep. Free tool choice, the default,
        # is tested by the modules that override this.
        "agent_mode": "router",
        **overrides,
    }
    # `_env_file=None`: ignore the developer's .env so runs are repeatable.
    # The database URL is passed in, so a DATABASE_URL in the shell loses too.
    return Settings(_env_file=None, DATABASE_URL=database_url, **values)


@pytest.fixture(scope="session")
def default_settings(database_url: SecretStr, tmp_path_factory: pytest.TempPathFactory) -> Settings:
    return _build_settings(database_url, tmp_path_factory.mktemp("scratch"), {})


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    """Override in a test module (keep it module-scoped) for other settings."""
    return {}


@pytest.fixture(scope="module")
def settings(
    default_settings: Settings,
    database_url: SecretStr,
    settings_overrides: dict[str, Any],
    tmp_path_factory: pytest.TempPathFactory,
) -> Settings:
    if not settings_overrides:
        return default_settings
    return _build_settings(database_url, tmp_path_factory.mktemp("scratch"), settings_overrides)


# --- app --------------------------------------------------------------------


def _unscripted_chat_model() -> NoReturn:
    raise AssertionError("This test reaches the chat model: script it with `chat_model`")


def _use_settings(app: FastAPI, settings: Settings) -> None:
    # Routes read settings through SettingsDep, which would otherwise load
    # them from the environment and ignore what this app was built with.
    app.dependency_overrides[get_settings] = lambda: settings
    # No test may load the real embedding model or re-ranker, or call the
    # real chat model.
    app.dependency_overrides[get_embedder] = HashingEmbedder
    app.dependency_overrides[get_reranker] = OrderKeepingReranker
    app.dependency_overrides[get_chat_model] = _unscripted_chat_model


@pytest.fixture(scope="session")
async def _default_app(default_settings: Settings, _test_database: None) -> AsyncGenerator[FastAPI]:
    """The one app most tests share."""
    app = create_app(default_settings)
    _use_settings(app, default_settings)
    # httpx doesn't run startup/shutdown; LifespanManager does.
    async with LifespanManager(app, startup_timeout=STARTUP_TIMEOUT):
        yield app


@pytest.fixture(scope="module")
async def _module_app(
    settings: Settings, default_settings: Settings, _default_app: FastAPI
) -> AsyncGenerator[FastAPI]:
    if settings is default_settings:
        yield _default_app
        return
    # This module overrides the settings, so it gets an app of its own. It
    # uses the same database, which already exists.
    app = create_app(settings)
    _use_settings(app, settings)
    async with LifespanManager(app, startup_timeout=STARTUP_TIMEOUT):
        yield app


async def _empty_tables(engine: AsyncEngine) -> None:
    """Delete every row of every table, keeping the tables and their indexes."""
    async with engine.begin() as connection:
        tables = await connection.execute(
            text(
                "SELECT quote_ident(schemaname) || '.' || quote_ident(tablename) FROM pg_tables"
                " WHERE schemaname NOT IN ('pg_catalog', 'information_schema')"
            )
        )
        names = ", ".join(row[0] for row in tables)
        if names:
            # One statement for all of them, so foreign keys between the
            # tables don't dictate an order.
            await connection.execute(text(f"TRUNCATE {names} RESTART IDENTITY CASCADE"))


@pytest.fixture
async def app(_module_app: FastAPI, settings: Settings) -> AsyncGenerator[FastAPI]:
    yield _module_app
    # Undo what a test may have left behind in the shared app and database.
    _module_app.dependency_overrides.clear()
    _use_settings(_module_app, settings)
    await _empty_tables(_module_app.state.engine)


type EmptyTables = Callable[[], Awaitable[None]]


@pytest.fixture
def empty_tables(app: FastAPI) -> EmptyTables:
    """What runs after every test, for the test that checks it."""
    return lambda: _empty_tables(app.state.engine)


@pytest.fixture
async def db(app: FastAPI) -> AsyncGenerator[AsyncSession]:
    """
    A session from the app's own factory, so that a test checks the database
    the request wrote to. Commit what a request should see.
    """
    sessions = cast(SessionFactory, app.state.sessions)
    async with sessions() as session:
        yield session


@pytest.fixture
async def client(app: FastAPI) -> AsyncGenerator[AsyncClient]:
    """A client that calls the API as the web app does, with the service credential."""
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://localhost", headers=bearer(SERVICE_TOKEN)
    ) as client:
        yield client


@pytest.fixture
async def stranger(app: FastAPI) -> AsyncGenerator[AsyncClient]:
    """A client that calls the API directly, without the service credential."""
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://localhost") as client:
        yield client


# --- the corpus -------------------------------------------------------------


@pytest.fixture
def embedder() -> HashingEmbedder:
    """The deterministic embedder, for a test that ingests or counts its calls."""
    return HashingEmbedder()


@pytest.fixture
def reranker() -> OrderKeepingReranker:
    """The stand-in re-ranker, for a test that calls the retrieval function."""
    return OrderKeepingReranker()


@pytest.fixture
async def english_report(db: AsyncSession, embedder: HashingEmbedder) -> str:
    """
    The English fixture PDF, put through the three real stages. Only the
    embedding model is a stand-in. Gives the document's id.
    """
    await extract(db, ENGLISH_REPORT_PDF, ENGLISH_REPORT)
    await chunk(db, configurations=FULL_TEXT)
    await embed(db, embedder)
    return ENGLISH_REPORT.id


@pytest.fixture
async def arabic_report(db: AsyncSession, embedder: HashingEmbedder) -> str:
    """The Arabic fixture PDF that extracts well, through the three real stages."""
    await extract(db, ARABIC_REPORT_PDF, ARABIC_REPORT)
    await chunk(db, ARABIC_REPORT.id, configurations=FULL_TEXT)
    await embed(db, embedder, ARABIC_REPORT.id)
    return ARABIC_REPORT.id


@pytest.fixture
async def broken_report(db: AsyncSession, embedder: HashingEmbedder) -> str:
    """
    The Arabic fixture PDF with failing pages, through the three real stages
    as any document would be. Its first page reads well, and is the only one
    of any fixture that mentions the port (الميناء).
    """
    await extract(db, BROKEN_REPORT_PDF, BROKEN_REPORT)
    await chunk(db, BROKEN_REPORT.id, configurations=FULL_TEXT)
    await embed(db, embedder, BROKEN_REPORT.id)
    return BROKEN_REPORT.id


@pytest.fixture
async def regional_figures(db: AsyncSession, embedder: HashingEmbedder) -> str:
    """
    The fixture spreadsheet, put through the three real stages: its sheets'
    tables extracted, one chunk each, embedded. Gives the document's id.
    """
    await extract_spreadsheet(db, SPREADSHEET, REGIONAL_FIGURES)
    await chunk(db, REGIONAL_FIGURES.id, configurations=FULL_TEXT)
    await embed(db, embedder, REGIONAL_FIGURES.id)
    return REGIONAL_FIGURES.id


@pytest.fixture
async def tables_report(db: AsyncSession, embedder: HashingEmbedder) -> str:
    """
    The fixture PDF with ruled tables, through the three real stages: its
    pages chunked and each table extracted, one chunk each. Gives its id.
    """
    await extract(db, TABLES_REPORT_PDF, TABLES_REPORT)
    await chunk(db, TABLES_REPORT.id, configurations=FULL_TEXT)
    await embed(db, embedder, TABLES_REPORT.id)
    return TABLES_REPORT.id


class MakeDocument(Protocol):
    async def __call__(
        self, id_: str, pages: Sequence[str], *, publication_date: date | None = None
    ) -> str: ...


@pytest.fixture
def make_document(db: AsyncSession, embedder: HashingEmbedder) -> MakeDocument:
    """
    Puts a document in as rows, one page per text, then chunks and embeds
    it with the real stages: for a test where the text is what matters, not
    the file it came in. Gives the document's id.
    """

    async def make(id_: str, pages: Sequence[str], *, publication_date: date | None = None) -> str:
        db.add(
            Document(
                id=id_,
                title_en=f"Document {id_}",
                kind="pdf",
                checksum="0" * 64,
                publication_date=publication_date,
            )
        )
        await db.flush()
        for number, text_ in enumerate(pages, start=1):
            db.add(page_row(document_id=id_, number=number, text=text_))
        await db.commit()
        await chunk(db, id_, configurations=FULL_TEXT)
        await embed(db, embedder, id_)
        return id_

    return make
