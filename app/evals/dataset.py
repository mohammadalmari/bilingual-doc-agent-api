"""
The eval dataset: the hand-written eval items, in ``evals/dataset.toml``.

Each item is a question with its expected answer, its expected sources, the
language it is asked in and its type. An expected source names a document by
its manifest id and a place in it: a physical page, or a sheet. Some facts
are in two documents, such as the Arabic and English editions of one
report, and an answer that cites either has cited the source. So each
expected source is a list of places, any one of which counts.

A refusal item expects the corpus not to answer it, and has no expected
sources.

A two-turn item is a follow-up: `previous` is the question asked before it
in the same conversation, and `question` only makes sense after it ("And in
2022?"). The harness asks `previous` first and then the follow-up with that
turn as its conversation; only the follow-up's answer is scored.
"""

import hashlib
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.answering.refusal import Language, question_language
from app.core.settings.environment import ROOT_DIR
from app.ingestion.manifest import Manifest

DATASET = ROOT_DIR / "evals" / "dataset.toml"

# `number`: the answer is a figure, from a table or from text. Spreadsheet
# and PDF tables are not queried yet; the type is there for when they are.
type ItemType = Literal["fact", "number", "refusal"]


class DatasetError(Exception):
    """The dataset file is missing or not what an eval run can use."""


class PageSource(BaseModel):
    """A page of a PDF document, numbered from 1 by its position in the file."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document: str
    page: int = Field(ge=1)


class SheetSource(BaseModel):
    """A sheet of a spreadsheet document, by name."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document: str
    sheet: str = Field(min_length=1)


type Place = PageSource | SheetSource

# One expected source: the places any of which an answer may cite for it.
type ExpectedSource = Annotated[list[Place], Field(min_length=1)]


class EvalItem(BaseModel):
    """One hand-written question and what a good answer to it looks like."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    # Stable: per-question scores are compared between runs by this.
    id: str = Field(pattern=r"^[a-z0-9][a-z0-9-]*$")
    question: str = Field(min_length=1)
    expected_answer: str = Field(min_length=1)
    expected_sources: list[ExpectedSource]
    # The language the question is asked in, which the answer must be in.
    language: Language
    type: ItemType
    # Asked in one language about a document written in the other.
    cross_language: bool = False
    # For a follow-up: the question asked before it in the conversation.
    previous: str | None = Field(default=None, min_length=1)

    @property
    def follow_up(self) -> bool:
        return self.previous is not None

    @property
    def refusal(self) -> bool:
        return self.type == "refusal"

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.refusal and self.expected_sources:
            raise ValueError("a refusal item has no expected sources")
        if not self.refusal and not self.expected_sources:
            raise ValueError("an item that is not a refusal needs expected sources")
        if self.refusal and self.cross_language:
            raise ValueError("a refusal item has no document, so it cannot be cross-language")
        # The refusal's own wording is chosen by the same reading of the
        # question, so a mislabelled item would be scored against the wrong
        # language.
        read_as = question_language(self.question)
        if read_as != self.language:
            raise ValueError(f"the question reads as {read_as!r}, not {self.language!r}")
        return self


class Dataset(BaseModel):
    """The whole file: `[[item]]` tables, in order."""

    model_config = ConfigDict(extra="forbid")

    item: list[EvalItem] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_ids(self) -> Self:
        seen: set[str] = set()
        for item in self.item:
            if item.id in seen:
                raise ValueError(f"the item id {item.id!r} is used twice")
            seen.add(item.id)
        return self

    def select(self, ids: Sequence[str]) -> list[EvalItem]:
        """The items with these ids, in the file's order; all of them for none."""
        if not ids:
            return list(self.item)
        unknown = sorted(set(ids) - {item.id for item in self.item})
        if unknown:
            raise DatasetError(f"no eval item has the id {', '.join(unknown)}")
        return [item for item in self.item if item.id in ids]


def load_dataset(manifest: Manifest, path: Path = DATASET) -> Dataset:
    """
    Read and check the dataset. Every expected source must name a document
    of the manifest: an id that is not there is a typo, and would score as
    a source no answer can cite.
    """
    try:
        dataset = Dataset.model_validate(tomllib.loads(path.read_text(encoding="utf-8")))
    except FileNotFoundError as error:
        raise DatasetError(f"There is no eval dataset at {path}") from error
    except (tomllib.TOMLDecodeError, ValidationError) as error:
        raise DatasetError(f"{path} is not a valid eval dataset:\n{error}") from error
    known = {document.id for document in manifest.document}
    for item in dataset.item:
        for source in item.expected_sources:
            for place in source:
                if place.document not in known:
                    raise DatasetError(
                        f"Eval item {item.id} expects the document {place.document!r}, "
                        "which is not in the sources manifest"
                    )
    return dataset


def dataset_checksum(path: Path = DATASET) -> str:
    """The file's SHA-256, so that a run says which dataset it scored."""
    return hashlib.sha256(path.read_bytes()).hexdigest()
