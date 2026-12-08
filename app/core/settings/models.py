"""
The models the app calls: the embedding model, the re-ranker and the chat
model.

The embedding model and the re-ranker always run in this process. The chat
model sits behind
one interface (``app.answering.chat_model``) and is picked by provider and
name, so switching between the hosted and a local model is configuration.
"""

import math
from typing import Literal

from pydantic import Field, SecretStr, ValidationInfo, field_validator

from .environment import EnvironmentSettings, is_debug

# One entry per provider `app.answering.chat_model` can build.
type ChatModelProvider = Literal["anthropic", "ollama"]

# How the agent picks its tools: `tools`, the model chooses freely and may
# call several; `router`, the model only classifies the question and one
# fixed path runs.
type AgentMode = Literal["tools", "router"]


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

    # The score a passage must reach for a question to be answered at all,
    # by re-ranker model: each model scores on its own scale. With no
    # passage at or above it the question is refused without calling the
    # chat model. Read from JSON, and replaces the whole map when set.
    #
    # Not tuned yet: 0.005 sits between what ticket 04 measured on the
    # fixture for a bare-term question on its right page (0.0099) and the
    # best passage for a question the report cannot answer (0.0004).
    reranker_thresholds: dict[str, float] = Field(
        default_factory=lambda: {"BAAI/bge-reranker-v2-m3": 0.005}, validate_default=True
    )

    # The score a passage must reach for a summary's document to be the one
    # the person named, by re-ranker model. With no passage at or above it
    # the summary is refused without calling the chat model. Read from JSON,
    # and replaces the whole map when set.
    #
    # Higher than a question's: a document's own name scores 0.71 to 1.00
    # against its passages, and a name that matches no document (the annual
    # report of a company not in the corpus) 0.001 to 0.006, which a
    # question's threshold lets through. Measured on 11 names against the
    # corpus (2026-12-08), not on the tuning set.
    document_name_thresholds: dict[str, float] = Field(
        default_factory=lambda: {"BAAI/bge-reranker-v2-m3": 0.5}, validate_default=True
    )

    @field_validator("reranker_thresholds", "document_name_thresholds")
    @classmethod
    def _require_threshold_for_reranker(
        cls, value: dict[str, float], info: ValidationInfo
    ) -> dict[str, float]:
        # A process that cannot tell an answerable question from one that is
        # not must not start, in debug as much as in production: a missing
        # threshold would otherwise be a guess at every question.
        variable = f"FASTAPI_{(info.field_name or '').upper()}"
        model = info.data.get("reranker_model")
        if model is not None and model not in value:
            raise ValueError(f"{variable} has no threshold for {model}")
        for name, threshold in value.items():
            if not math.isfinite(threshold):
                raise ValueError(f"The threshold in {variable} for {name} must be a finite number")
        return value

    @property
    def reranker_threshold(self) -> float:
        """The threshold of the re-ranker in use."""
        return self.reranker_thresholds[self.reranker_model]

    @property
    def document_name_threshold(self) -> float:
        """The threshold for a summary's document name, of the re-ranker in use."""
        return self.document_name_thresholds[self.reranker_model]

    # anthropic: Claude, hosted. ollama: a local model on an Ollama server.
    # With the model's name, the only settings that change between the two.
    chat_model_provider: ChatModelProvider = "anthropic"

    # The model's name as its provider spells it: an Ollama tag for ollama.
    chat_model: str = "claude-opus-5-5"

    # tools: the model chooses which tools to call, and how often. router:
    # a fixed path, for a model whose tool calling is unreliable; the model
    # only says whether the question is one for a table. Unset, it follows
    # the provider: tools for the hosted model, router for a local one,
    # which answered better with it in the evals (docs/features/agent.md).
    agent_mode: AgentMode = Field(default=None, validate_default=True)

    @field_validator("agent_mode", mode="before")
    @classmethod
    def _agent_mode_for_provider(cls, value: object, info: ValidationInfo) -> object:
        if value is None:
            local = info.data.get("chat_model_provider") == "ollama"
            return "router" if local else "tools"
        return value

    # Where the Ollama server listens. Read only when the provider is ollama.
    # A property of the machine, not of the mode: it stays set when the
    # provider is switched back.
    ollama_base_url: str = "http://localhost:11434"

    @field_validator("ollama_base_url")
    @classmethod
    def _check_ollama_base_url(cls, value: str) -> str:
        if not value.startswith(("http://", "https://")):
            raise ValueError(
                f"FASTAPI_OLLAMA_BASE_URL {value!r} must include the scheme, e.g. http://"
            )
        return value.rstrip("/")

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
