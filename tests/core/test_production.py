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

# Production settings that load. Each refused case below changes one thing,
# so that it is refused for that thing and not for another.
ACCEPTED: dict[str, Any] = {
    "allowed_hosts": [HOST],
    "ANTHROPIC_API_KEY": "not-a-key",
    "API_SERVICE_TOKEN": "not-a-token",
}


def test_production_settings_with_hosts_and_a_key_load() -> None:
    settings = Settings(_env_file=None, debug=False, **ACCEPTED)

    assert settings.allowed_hosts == [HOST]


@pytest.mark.parametrize(
    "changed",
    [
        {"allowed_hosts": []},  # no hosts at all
        {"allowed_hosts": ["*"]},  # any host
        {"cors_allowed_origins": ["*"]},  # any origin
        {"cors_allowed_origins": ["docs.example.com"]},  # no scheme
        {"ANTHROPIC_API_KEY": None},  # the hosted chat model with no key to call it
        {"API_SERVICE_TOKEN": None},  # no way to tell the web app from anyone else
        {"API_SERVICE_TOKEN": "dev-only-service-token"},  # a token anyone can read
        {"API_SERVICE_TOKEN": " "},  # blank: `Bearer ` alone would pass
    ],
)
def test_production_settings_that_would_open_the_app_up_or_cannot_answer_are_refused(
    changed: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, debug=False, **(ACCEPTED | changed))


def test_debug_settings_load_without_a_chat_model_key() -> None:
    """A developer can start the app and work on everything but answering."""
    settings = Settings(_env_file=None, debug=True, ANTHROPIC_API_KEY=None)

    assert settings.anthropic_api_key is None
