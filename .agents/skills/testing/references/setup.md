# Test setup

What to create when the repo has no tests yet. Once it exists, the files
themselves are the reference and this page is only for rebuilding them.

## Dependencies

```bash
uv add --dev pytest pytest-cov pytest-randomly pytest-xdist asgi-lifespan
```

`httpx` and `anyio` come with `fastapi[standard]`. `asgi-lifespan` is there
because httpx does not run an app's startup and shutdown.

## pytest.toml

```toml
[pytest]
testpaths = ["tests"]
addopts = ["-ra", "--strict-markers", "--strict-config"]
```

Kept in its own file, like `ruff.toml` and `ty.toml`, not in
`pyproject.toml`. The strict flags turn a mistyped marker or option into an
error.

## .coveragerc

```ini
# Read by `uv run pytest --cov`, which CI runs.

[run]
source = app
# A branch no test takes (the `else` of a refusal, say) is as untested as a
# line no test reaches.
branch = true

[report]
# CI fails below this. Set it a few points under the measured total, and
# lower it only with a reason in the commit message.
fail_under = 90
show_missing = true
skip_covered = true
```

## tests/conftest.py

The part below runs against the app as it is today. The database fixtures
are described after it, since they depend on how the app opens its
connection.

```python
"""
Shared fixtures.

Building an app costs time, so tests share one. A module that needs a
different one (production mode, say) overrides the module-scoped
``settings_overrides`` fixture and gets its own.

Async tests opt in with ``pytestmark = pytest.mark.anyio`` at the top of the
module.
"""

import os
from collections.abc import AsyncGenerator
from pathlib import Path
from typing import Any

import pytest
from asgi_lifespan import LifespanManager
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

# The tests pin every setting they depend on, so nothing may leak in from the
# shell: drop all FASTAPI_* variables for this process. Then turn debug on,
# because importing app.main builds the module-level app from the environment
# (the tests never use that app), and outside debug it refuses to start
# without FASTAPI_ALLOWED_HOSTS.
for _name in [name for name in os.environ if name.startswith("FASTAPI_")]:
    del os.environ[_name]
os.environ["FASTAPI_DEBUG"] = "true"

from app.core.settings import Settings, get_settings  # noqa: E402
from app.main import create_app  # noqa: E402

# asgi-lifespan gives startup 5 seconds by default, which a busy database
# server can exceed; a slow start should be slow, not an error.
STARTUP_TIMEOUT = 30


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


# --- settings ---------------------------------------------------------------


def _build_settings(scratch: Path, overrides: dict[str, Any]) -> Settings:
    values: dict[str, Any] = {
        "debug": True,
        # Pinned, so that the defaults changing can't change what the tests
        # assert on.
        "cors_allowed_origins": [],
        "cors_allow_credentials": False,
        # Production-mode apps write log files; keep them out of the project.
        "log_dir": scratch / "logs",
        **overrides,
    }
    # `_env_file=None`: ignore the developer's .env so runs are repeatable.
    return Settings(_env_file=None, **values)


@pytest.fixture(scope="session")
def default_settings(tmp_path_factory: pytest.TempPathFactory) -> Settings:
    return _build_settings(tmp_path_factory.mktemp("scratch"), {})


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    """Override in a test module (keep it module-scoped) for other settings."""
    return {}


@pytest.fixture(scope="module")
def settings(
    default_settings: Settings,
    settings_overrides: dict[str, Any],
    tmp_path_factory: pytest.TempPathFactory,
) -> Settings:
    if not settings_overrides:
        return default_settings
    return _build_settings(tmp_path_factory.mktemp("scratch"), settings_overrides)


# --- app --------------------------------------------------------------------


def _use_settings(app: FastAPI, settings: Settings) -> None:
    # Routes read settings through SettingsDep, which would otherwise load
    # them from the environment and ignore what this app was built with.
    app.dependency_overrides[get_settings] = lambda: settings


@pytest.fixture(scope="session")
async def _default_app(default_settings: Settings) -> AsyncGenerator[FastAPI]:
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
    # This module overrides the settings, so it gets an app of its own.
    app = create_app(settings)
    _use_settings(app, settings)
    async with LifespanManager(app, startup_timeout=STARTUP_TIMEOUT):
        yield app


@pytest.fixture
async def app(_module_app: FastAPI, settings: Settings) -> AsyncGenerator[FastAPI]:
    yield _module_app
    # Undo what a test may have left behind in the shared app.
    _module_app.dependency_overrides.clear()
    _use_settings(_module_app, settings)


@pytest.fixture
async def client(app: FastAPI) -> AsyncGenerator[AsyncClient]:
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://localhost") as client:
        yield client
```

A test over HTTP then reads:

```python
"""The health check. Over HTTP."""

import pytest
from httpx import AsyncClient

pytestmark = pytest.mark.anyio


async def test_health_answers_ok(client: AsyncClient) -> None:
    response = await client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}
```

And a module that needs a production-mode app:

```python
"""What only exists outside debug: the app is built in production mode."""

from collections.abc import AsyncGenerator
from typing import Any

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

pytestmark = pytest.mark.anyio

SITE = "https://docs.example.com"


@pytest.fixture(scope="module")
def settings_overrides() -> dict[str, Any]:
    return {"debug": False, "allowed_hosts": ["docs.example.com"]}


@pytest.fixture
async def client(app: FastAPI) -> AsyncGenerator[AsyncClient]:
    async with AsyncClient(transport=ASGITransport(app=app), base_url=SITE) as client:
        yield client


async def test_the_schema_is_not_served_in_production(client: AsyncClient) -> None:
    response = await client.get("/openapi.json")

    assert response.status_code == 404
```

## The database fixtures

Add these when the app has a database layer. What they must do:

- **`database_url`** (session): `TEST_DATABASE_URL` if set, else
  `DATABASE_URL`, read from the environment or `.env` by a small
  `BaseSettings` class of the test suite's own. Nothing else is read from
  `.env`.
- **`database_name`** (session): `test_<random hex>`. With pytest-xdist each
  worker is its own session, so each gets its own database.
- **Create and drop once per run**, not per test: create the database and
  the `vector` extension before the shared app starts, drop the database
  when the session ends.
- **Empty the tables after every test**, in the `app` fixture's teardown,
  keeping the tables and their indexes. Reference data that is the same for
  every test may stay; say so in a comment where it is skipped.
- **`db`**: the app's own connection or session factory, taken from the app
  the test is using, so that a test checks the database the request wrote
  to.

Then the factory fixtures (`make_document` and so on) and the fake chat
model, each in `tests/conftest.py` when more than one feature uses it, and
in the feature's own `conftest.py` otherwise.

## CI

Add a step after the type check, with the database the tests need started
before it:

```yaml
      # --cov reads .coveragerc, which sets the minimum: the step fails if
      # the tests pass but reach less of app/ than that.
      - name: Tests
        run: uv run pytest --cov
```

The pre-commit hook does not run the tests: they take longer and need a
database.

## When the setup lands

Add `uv run pytest` to the commands in `AGENTS.md` and `README.md`, and write
`docs/concepts/testing.md` (see the `documentation` skill) for what was
built and why: the measured cost of building an app, how tables are emptied,
what the coverage total was when the minimum was set.
