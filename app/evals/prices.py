"""
What a question costs: its token counts priced from ``evals/prices.toml``.

The harness counts tokens itself, from the answering function's `final`
event, and prices them from this table. Nothing is read from a tracing tool
(ADR 6).
"""

import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.settings.environment import ROOT_DIR

PRICES = ROOT_DIR / "evals" / "prices.toml"

PER = 1_000_000


class PriceError(Exception):
    """The price table is missing, wrong, or has no price for the model."""


class Price(BaseModel):
    """US dollars per million tokens."""

    model_config = ConfigDict(extra="forbid")

    input: float = Field(ge=0)
    output: float = Field(ge=0)

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.input + output_tokens * self.output) / PER


class PriceTable(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: dict[str, Price]


def load_price(model: str, path: Path = PRICES) -> Price:
    """
    The price of a chat model. A model with no price is an error before the
    run starts, not a run with no cost in it.
    """
    try:
        table = PriceTable.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError as error:
        raise PriceError(f"There is no price table at {path}") from error
    except (tomllib.TOMLDecodeError, ValidationError) as error:
        raise PriceError(f"{path} is not a valid price table:\n{error}") from error
    if model not in table.models:
        raise PriceError(f"{path} has no price for the chat model {model}; add one")
    return table.models[model]
