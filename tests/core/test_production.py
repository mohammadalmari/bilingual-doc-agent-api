"""
What only exists outside debug: the app is built in production mode. Over
HTTP, plus the settings that refuse to load.
"""

from collections.abc import AsyncGenerator
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from app.core.settings import Settings
from tests.helpers import HEALTH

pytestmark = pytest.mark.anyio

HOST = "docs.example.com"
SITE = f"https://{HOST}"


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    return {"debug": False, "allowed_hosts": [HOST]}


@pytest.fixture
async def client(app: FastAPI) -> AsyncGenerator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url=SITE) as client:
        yield client


# --- the production app ---


async def test_the_schema_is_not_served_in_production(client: AsyncClient) -> None:
    response = await client.get("/openapi.json")

    assert response.status_code == 404


async def test_a_request_for_another_host_is_rejected(client: AsyncClient) -> None:
    response = await client.get(HEALTH, headers={"Host": "attacker.example.net"})

    assert response.status_code == 400


async def test_plain_http_is_redirected_to_https(app: FastAPI) -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url=f"http://{HOST}") as client:
        response = await client.get(HEALTH)

    assert response.is_redirect
    assert response.headers["location"] == f"{SITE}{HEALTH}"


async def test_responses_tell_the_browser_to_stay_on_https(client: AsyncClient) -> None:
    response = await client.get(HEALTH)

    assert response.status_code == 200
    assert "max-age=" in response.headers["strict-transport-security"]


# --- settings that refuse to load ---


@pytest.mark.parametrize(
    "values",
    [
        {},  # no hosts at all
        {"allowed_hosts": ["*"]},  # any host
        {"allowed_hosts": [HOST], "cors_allowed_origins": ["*"]},  # any origin
        {"allowed_hosts": [HOST], "cors_allowed_origins": ["docs.example.com"]},  # no scheme
    ],
)
def test_production_settings_that_would_open_the_app_up_are_refused(
    values: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, debug=False, **values)
