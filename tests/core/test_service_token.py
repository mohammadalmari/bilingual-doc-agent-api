"""
The service credential: every endpoint but the health check answers only a
request that carries it, as the web app sends it. Over HTTP, against the
shared app; and the settings that hold it.
"""

import re
import uuid

import pytest
from fastapi import FastAPI
from httpx import AsyncClient

from app.core.settings import Settings
from tests.helpers import CONVERSATIONS, HEALTH, SERVICE_TOKEN, bearer

pytestmark = pytest.mark.anyio

# The web app's development default, written out: the two must match.
WEB_APP_DEVELOPMENT_TOKEN = "dev-only-service-token"


def _routes_but_health(app: FastAPI) -> list[tuple[str, str]]:
    """Each method and path the app serves, from its schema, the health check left out."""
    found: list[tuple[str, str]] = []
    for path, operations in app.openapi()["paths"].items():
        if path == HEALTH:
            continue
        # A value every path parameter accepts, so a refusal is not a 422.
        concrete = re.sub(r"\{[^}]+\}", str(uuid.uuid4()), path)
        found.extend((method.upper(), concrete) for method in sorted(operations))
    return found


# --- every route ---


async def test_every_route_but_the_health_check_refuses_a_request_without_the_credential(
    app: FastAPI, stranger: AsyncClient
) -> None:
    routes = _routes_but_health(app)

    refused = {
        (method, path): (await stranger.request(method, path, json={})).status_code
        for method, path in routes
    }

    # Questions, documents and conversations at least: a route that went
    # missing must not make this pass.
    assert len(routes) >= 6
    assert refused == dict.fromkeys(routes, 401)


async def test_the_health_check_answers_without_the_credential(stranger: AsyncClient) -> None:
    response = await stranger.get(HEALTH)

    assert response.status_code == 200


async def test_a_request_with_the_credential_is_answered(stranger: AsyncClient) -> None:
    response = await stranger.get(CONVERSATIONS, headers=bearer(SERVICE_TOKEN))

    assert response.status_code == 200
    assert response.json() == []


async def test_a_request_with_a_wrong_credential_is_refused(stranger: AsyncClient) -> None:
    response = await stranger.get(CONVERSATIONS, headers=bearer("a-guessed-token"))

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"


# --- the setting ---


def test_in_debug_the_credential_defaults_to_the_web_apps_development_one() -> None:
    settings = Settings(_env_file=None, debug=True)

    assert settings.service_token.get_secret_value() == WEB_APP_DEVELOPMENT_TOKEN


def test_the_credential_is_read_from_the_variable_the_web_app_reads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("API_SERVICE_TOKEN", "a-token-of-its-own")

    settings = Settings(_env_file=None, debug=True)

    assert settings.service_token.get_secret_value() == "a-token-of-its-own"


def test_the_credential_is_kept_out_of_the_settings_repr() -> None:
    settings = Settings(_env_file=None, debug=True, API_SERVICE_TOKEN="a-token-of-its-own")

    assert "a-token-of-its-own" not in repr(settings)
