"""
Postgres access: one async engine per app, and a session per request.

The engine is opened by the app's lifespan (see ``app.main``) and owns the
connection pool. Routes and other dependencies get a session through
``SessionDep``; nothing else should reach for ``app.state``.

Imports only from ``app.core.settings``.
"""

from collections.abc import AsyncGenerator
from typing import Annotated, cast

from fastapi import Depends, Request
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, async_sessionmaker, create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.settings import Settings

# How long to wait for the server to accept a connection. The driver's default
# is to wait for as long as the operating system does, which makes "Postgres
# isn't running" slow to notice.
CONNECT_TIMEOUT_SECONDS = 5

type SessionFactory = async_sessionmaker[AsyncSession]


def create_engine(settings: Settings) -> AsyncEngine:
    """
    Build the engine. Creating it does not connect; the first query does.

    One engine is shared by the whole app: it owns the connection pool.
    """
    return create_async_engine(
        settings.database_url.get_secret_value(),
        # A connection the server closed while it sat in the pool (a restart,
        # an idle timeout) is replaced instead of failing a request.
        pool_pre_ping=True,
        connect_args={"connect_timeout": CONNECT_TIMEOUT_SECONDS},
        # An error from the database is logged with its statement but
        # without the values bound to it. A question is one of those values,
        # and what people ask must not collect in the error log.
        hide_parameters=True,
    )


def create_session_factory(engine: AsyncEngine) -> SessionFactory:
    # `expire_on_commit=False`: an object read before a commit can still be
    # returned after it. Reloading it would be a query outside `await`, which
    # the async session cannot do.
    return async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)


async def check_connection(engine: AsyncEngine) -> None:
    """Run one query, so that an unreachable database fails here and now."""
    async with engine.connect() as connection:
        await connection.execute(text("SELECT 1"))


async def get_session(request: Request) -> AsyncGenerator[AsyncSession]:
    """
    A session for this request, from the factory the app's lifespan made.

    Nothing is committed for the caller: whoever writes, commits. A session
    closed without a commit rolls back.
    """
    # `app.state` is untyped; the lifespan is the only thing that sets this.
    sessions = cast(SessionFactory, request.app.state.sessions)
    async with sessions() as session:
        yield session


SessionDep = Annotated[AsyncSession, Depends(get_session)]
