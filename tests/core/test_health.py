"""The health check. Over HTTP, against the real database."""

from collections.abc import AsyncGenerator

import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import create_async_engine
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.database import create_session_factory, get_session
from tests.helpers import HEALTH, UNREACHABLE_DATABASE_URL

pytestmark = pytest.mark.anyio


async def test_health_answers_ok_when_the_database_is_reachable(client: AsyncClient) -> None:
    response = await client.get(HEALTH)

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


async def test_health_is_503_and_logs_why_when_the_database_is_down(
    app: FastAPI, client: AsyncClient, caplog: pytest.LogCaptureFixture
) -> None:
    unreachable = create_async_engine(UNREACHABLE_DATABASE_URL)
    sessions = create_session_factory(unreachable)

    async def session_to_nowhere() -> AsyncGenerator[AsyncSession]:
        async with sessions() as session:
            yield session

    app.dependency_overrides[get_session] = session_to_nowhere

    response = await client.get(HEALTH)

    assert response.status_code == 503
    assert response.json() == {"detail": "Database unavailable"}
    assert "Health check could not query the database" in caplog.text
    await unreachable.dispose()
