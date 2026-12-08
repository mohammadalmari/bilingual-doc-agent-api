"""
Tracing: whether each question is sent to a self-hosted Langfuse, and where.

Off by default. Off, nothing of Langfuse is imported and nothing is sent;
the app runs as it does without it.
"""

from pydantic import Field, SecretStr, ValidationInfo, field_validator

from .environment import EnvironmentSettings


class TracingSettings(EnvironmentSettings):
    """The switch, and the Langfuse instance and project the traces go to."""

    # true: every question is a trace in Langfuse, with its retrieval,
    # re-ranking, model calls and tool steps, cost, latency and tokens.
    tracing: bool = False

    # The project's keys and the instance's address, under the names
    # Langfuse's own tooling reads. Only read when tracing is on.
    langfuse_public_key: str | None = Field(default=None, validation_alias="LANGFUSE_PUBLIC_KEY")
    langfuse_secret_key: SecretStr | None = Field(
        default=None, validation_alias="LANGFUSE_SECRET_KEY", validate_default=True
    )
    # The self-hosted instance, never Langfuse's cloud by default: what a
    # trace holds is the question and the passages it was answered from.
    langfuse_base_url: str = Field(
        default="http://localhost:3000", validation_alias="LANGFUSE_BASE_URL"
    )

    @field_validator("langfuse_secret_key")
    @classmethod
    def _require_keys_when_tracing(
        cls, value: SecretStr | None, info: ValidationInfo
    ) -> SecretStr | None:
        # Turned on without a project to send to, every trace would be
        # dropped at the door: the operator meant it to work.
        if info.data.get("tracing") and (value is None or not info.data.get("langfuse_public_key")):
            raise ValueError(
                "LANGFUSE_PUBLIC_KEY and LANGFUSE_SECRET_KEY are required "
                "when FASTAPI_TRACING is true"
            )
        return value

    @field_validator("langfuse_base_url")
    @classmethod
    def _check_base_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError(f"LANGFUSE_BASE_URL {value!r} must include the scheme, e.g. http://")
        return value.rstrip("/")
