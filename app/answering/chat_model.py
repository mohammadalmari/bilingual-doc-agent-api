"""
The chat model: one interface, LangChain's `BaseChatModel`, whatever is
behind it.

Nothing else in the app names a provider. Which model answers is two
settings, the provider and the model's name; a new provider is one more case
in `build_chat_model`.
"""

from typing import Annotated, cast

from fastapi import Depends, Request
from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from pydantic import SecretStr

from app.core.settings import Settings

# The ceiling on what one answer may cost in output, thinking included. An
# answer is a few sentences; a response that hits this is cut off, and a
# cut-off answer is reported as an error, not shown.
MAX_OUTPUT_TOKENS = 16_000

# Seconds to wait on the provider before giving up.
REQUEST_TIMEOUT_SECONDS = 120


def build_chat_model(settings: Settings) -> BaseChatModel:
    """The chat model the settings name. Building it calls nothing."""
    match settings.chat_model_provider:
        case "anthropic":
            # No sampling settings: the current Claude models reject them.
            return ChatAnthropic(
                model=settings.chat_model,
                # Without a key (allowed in DEBUG only) a question fails when
                # it is asked, with the provider's authentication error.
                api_key=settings.anthropic_api_key or SecretStr(""),
                max_tokens=MAX_OUTPUT_TOKENS,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )


def get_chat_model(request: Request) -> BaseChatModel:
    """The app's one chat model, made by the lifespan in ``app.main``."""
    # `app.state` is untyped; the lifespan is the only thing that sets this.
    return cast(BaseChatModel, request.app.state.chat_model)


ChatModelDep = Annotated[BaseChatModel, Depends(get_chat_model)]
