"""
Paths, environment loading, and the core deployment switches.

Every other settings module builds on ``EnvironmentSettings`` and imports its
helpers from here, so this module must stay import-free of its siblings.

Every setting that differs between machines is read from the process
environment, falling back to ``.env`` in the ``api/`` directory. App-owned
variables are namespaced ``FASTAPI_*`` so they don't collide with anything else
in the shell; the database ones are ``DATABASE_*`` (``DATABASE_URL`` is the
name tooling and hosting providers already look for).

FastAPI and its CLI read a few ``FASTAPI_*`` variables of their own
(``FASTAPI_ENV``, ``FASTAPI_PUBLIC_URL``, ``FASTAPI_OTEL_AUTO_CONFIGURE``);
don't reuse those names for settings fields.

The *safe* value is always the default (DEBUG off, no hosts), so a missing
variable degrades toward production behaviour, or stops the process, rather
than silently exposing a dev configuration.
"""

from pathlib import Path
from typing import Annotated

from pydantic import BeforeValidator, Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# The api/ directory: app/core/settings/environment.py -> three levels up.
ROOT_DIR = Path(__file__).resolve().parent.parent.parent.parent

_DEV_HOSTS = ("localhost", "127.0.0.1")


def _split_commas(value: object) -> object:
    """Turn ``"a, b,c"`` from the environment into ``["a", "b", "c"]``."""
    if isinstance(value, str):
        return [item.strip() for item in value.split(",") if item.strip()]
    return value


# A list read from a comma-separated env var, e.g. FASTAPI_ALLOWED_HOSTS=a.com,b.com
# (``NoDecode`` stops pydantic-settings from expecting JSON).
CommaSeparated = Annotated[list[str], NoDecode, BeforeValidator(_split_commas)]


def is_debug(info: ValidationInfo) -> bool:
    """Read the already-validated DEBUG flag from inside a field validator."""
    return bool(info.data.get("debug", False))


class EnvironmentSettings(BaseSettings):
    """DEBUG and ALLOWED_HOSTS: the switches everything else keys off."""

    model_config = SettingsConfigDict(
        env_prefix="FASTAPI_",
        # Real environment variables win over .env, so containers and CI can
        # inject config without the file being in the way.
        env_file=ROOT_DIR / ".env",
        env_file_encoding="utf-8",
        # `FASTAPI_ALLOWED_HOSTS=` in .env means "unset", not "empty string".
        env_ignore_empty=True,
        # Tolerate variables in .env that belong to other tools.
        extra="ignore",
        frozen=True,
    )

    # SECURITY WARNING: don't run with debug turned on in production!
    # true = development (interactive docs, permissive CORS, localhost hosts).
    # Unset/false = production hardening.
    debug: bool = False

    # Host headers the app will answer to; anything else gets a 400.
    allowed_hosts: CommaSeparated = Field(default_factory=list, validate_default=True)

    @field_validator("allowed_hosts")
    @classmethod
    def _require_allowed_hosts(cls, value: list[str], info: ValidationInfo) -> list[str]:
        if is_debug(info):
            return [*value, *(host for host in _DEV_HOSTS if host not in value)]
        if not value:
            raise ValueError("FASTAPI_ALLOWED_HOSTS is required when FASTAPI_DEBUG is not true")
        if "*" in value:
            raise ValueError("FASTAPI_ALLOWED_HOSTS must not contain '*' outside DEBUG")
        return value
