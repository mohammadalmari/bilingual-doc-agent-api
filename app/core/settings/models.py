"""
The models the app calls: the embedding model, the re-ranker and the chat
model.

The embedding model and the re-ranker always run in this process. The chat
model sits behind
one interface (``app.answering.chat_model``) and is picked by provider and
name, so switching between the hosted and a local model is configuration.
"""

from typing import Literal

from pydantic import Field, SecretStr, ValidationInfo, field_validator

from .environment import EnvironmentSettings, is_debug

# One entry per provider `app.answering.chat_model` can build.
type ChatModelProvider = Literal["anthropic"]


class ModelsSettings(EnvironmentSettings):
    """Which models, and the credential the hosted one needs."""

    # A Hugging Face model id. Embeddings are stored under this name, so a
    # change means running the embed stage again, not re-extracting (ADR 4).
    # The vector column is 1024-dimensional: a model of another size needs a
    # schema change.
    embedding_model: str = "BAAI/bge-m3"

    # A Hugging Face id of a cross-encoder. Nothing is stored under it, so a
    # change needs only the new model's weights on disk.
    reranker_model: str = "BAAI/bge-reranker-v2-m3"

    chat_model_provider: ChatModelProvider = "anthropic"

    # The model's name as its provider spells it.
    chat_model: str = "claude-opus-5-5"

    # ANTHROPIC_API_KEY rather than FASTAPI_*: the name the provider's own
    # tooling reads. Kept out of reprs and logs.
    anthropic_api_key: SecretStr | None = Field(
        default=None, validation_alias="ANTHROPIC_API_KEY", validate_default=True
    )

    @field_validator("anthropic_api_key")
    @classmethod
    def _require_key_in_production(
        cls, value: SecretStr | None, info: ValidationInfo
    ) -> SecretStr | None:
        # In DEBUG the app starts without it, so that everything but
        # questions can be worked on; a question then ends in an `error`
        # event. In production a process that cannot answer must not start.
        needed = info.data.get("chat_model_provider") == "anthropic"
        if value is None and needed and not is_debug(info):
            raise ValueError(
                "ANTHROPIC_API_KEY is required when FASTAPI_CHAT_MODEL_PROVIDER is "
                "anthropic and FASTAPI_DEBUG is not true"
            )
        return value
