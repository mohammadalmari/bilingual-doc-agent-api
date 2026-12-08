"""
Everything protecting the app.

Transport security, request limits, CORS, and response headers. Baseline
hardening applies everywhere; anything that requires HTTPS or would get in the
way of local development is gated behind ``not DEBUG``.

This module only holds the *values*. They are enforced by
``app.core.security`` (middleware).
"""

from pydantic import Field, SecretStr, ValidationInfo, field_validator

from .environment import CommaSeparated, EnvironmentSettings, is_debug

# ---------------------------------------------------------------------------
# The service credential
# ---------------------------------------------------------------------------

# The web app's development default too, so the two run together with no
# setup. Known to anyone who reads either repo, so never accepted outside
# DEBUG.
DEV_SERVICE_TOKEN = "dev-only-service-token"  # noqa: S105  public on purpose, see above

# ---------------------------------------------------------------------------
# Request size limits
# ---------------------------------------------------------------------------

# Default cap on a whole request body; FastAPI answers 413 beyond it. Routes
# that accept document uploads raise it for themselves with their own
# `max_body_size`.
MAX_BODY_SIZE = 1 * 1024 * 1024  # 1 MiB

# ---------------------------------------------------------------------------
# Headers (safe in every environment)
# ---------------------------------------------------------------------------

X_FRAME_OPTIONS = "DENY"
REFERRER_POLICY = "same-origin"
CROSS_ORIGIN_OPENER_POLICY = "same-origin"

# The API only returns JSON, event streams and files, so nothing may load or
# run from it.
CONTENT_SECURITY_POLICY = "default-src 'none'; frame-ancestors 'none'"

# The interactive docs (DEBUG only) need the Swagger UI / ReDoc assets.
DOCS_CONTENT_SECURITY_POLICY = "; ".join(
    [
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net",
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net https://fonts.googleapis.com",
        "font-src 'self' data: https://fonts.gstatic.com",
        "img-src 'self' data: https://fastapi.tiangolo.com https://cdn.redoc.ly",
        "worker-src 'self' blob:",
        "frame-ancestors 'none'",
    ]
)

# ---------------------------------------------------------------------------
# HTTPS-only hardening (production)
# ---------------------------------------------------------------------------

HSTS_SECONDS = 31536000  # 1 year
STRICT_TRANSPORT_SECURITY = f"max-age={HSTS_SECONDS}; includeSubDomains; preload"

# ---------------------------------------------------------------------------
# CORS
# ---------------------------------------------------------------------------

CORS_ALLOW_METHODS = ["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"]
CORS_ALLOW_HEADERS = ["Authorization", "Content-Type"]


class SecuritySettings(EnvironmentSettings):
    """Security values that come from the environment or depend on DEBUG."""

    # In DEBUG any origin may call the API; in production only this explicit
    # allow-list is honoured, e.g. the Next.js UI:
    #   FASTAPI_CORS_ALLOWED_ORIGINS=https://docs.example.gov.sa
    cors_allowed_origins: CommaSeparated = Field(default_factory=list)

    # Cookies / Authorization headers on cross-origin requests are opt-in.
    cors_allow_credentials: bool = False

    @field_validator("cors_allowed_origins")
    @classmethod
    def _check_origins(cls, value: list[str], info: ValidationInfo) -> list[str]:
        origins = [origin.rstrip("/") for origin in value]
        for origin in origins:
            if origin == "*":
                if is_debug(info):
                    continue
                raise ValueError("FASTAPI_CORS_ALLOWED_ORIGINS must not contain '*' outside DEBUG")
            if not origin.startswith(("http://", "https://")):
                raise ValueError(f"CORS origin {origin!r} must include the scheme, e.g. https://")
        return origins

    # What the web app sends with every request it forwards, as
    # `Authorization: Bearer <token>`; every route but /health refuses a
    # request without it. API_SERVICE_TOKEN rather than FASTAPI_*: the name
    # the web app reads, so one value in .env serves both.
    service_token: SecretStr = Field(
        default=None, validation_alias="API_SERVICE_TOKEN", validate_default=True
    )

    @field_validator("service_token", mode="before")
    @classmethod
    def _require_service_token_in_production(cls, value: object, info: ValidationInfo) -> object:
        if value is None and is_debug(info):
            return DEV_SERVICE_TOKEN
        if value is None:
            raise ValueError("API_SERVICE_TOKEN is required when FASTAPI_DEBUG is not true")
        token = value.get_secret_value() if isinstance(value, SecretStr) else value
        # An empty token would let in any request that sends `Bearer ` alone.
        if isinstance(token, str) and not token.strip():
            raise ValueError("API_SERVICE_TOKEN must not be blank")
        if token == DEV_SERVICE_TOKEN and not is_debug(info):
            raise ValueError(
                "API_SERVICE_TOKEN must not be the development default when "
                "FASTAPI_DEBUG is not true"
            )
        return value

    @property
    def cors_allow_all_origins(self) -> bool:
        return self.debug

    @property
    def https_only(self) -> bool:
        """Redirect HTTP to HTTPS and send HSTS."""
        return not self.debug

    @property
    def docs_enabled(self) -> bool:
        """Interactive docs and the OpenAPI schema are a development tool."""
        return self.debug
