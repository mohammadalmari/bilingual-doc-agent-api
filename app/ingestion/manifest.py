"""
The sources manifest: the hand-maintained list of every document the corpus
may hold, in `sources/manifest.toml`, and the sources list generated from it.

The manifest is the one place a document's id, titles, origin, checksum,
publisher, publication date and licence are written. The sources list
(`sources/SOURCES.md`) is made from it by `python -m app.ingestion sources`
and never edited by hand, so the two cannot disagree. Ingestion takes what
it stores about a document from here, the date included: dates are never
read from the documents themselves.
"""

import tomllib
from collections.abc import Sequence
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.core.settings.environment import ROOT_DIR

MANIFEST = ROOT_DIR / "sources" / "manifest.toml"
SOURCES_LIST_NAME = "SOURCES.md"

# No document of a government-style corpus is older; the Hijri years now in
# use (13xx-14xx) all are.
EARLIEST_YEAR = 1900

# A document id: lower-case words and digits joined by hyphens.
DOCUMENT_ID_PATTERN = r"^[a-z0-9]+(-[a-z0-9]+)*$"
DOCUMENT_ID_MAX_LENGTH = 100

type DocumentKind = Literal["pdf", "spreadsheet"]

# What a downloaded document is named after, by kind.
EXTENSIONS: dict[DocumentKind, str] = {"pdf": ".pdf", "spreadsheet": ".xlsx"}


def _https(value: str) -> str:
    if not value.startswith("https://") or any(character.isspace() for character in value):
        raise ValueError("must be an https:// address")
    return value


type HttpsAddress = Annotated[str, AfterValidator(_https)]
type Text = Annotated[str, Field(min_length=1)]


class ManifestError(Exception):
    """The manifest cannot be read, or says something that cannot be right."""


class ManifestDocument(BaseModel):
    """One document as the manifest lists it."""

    # A misspelt field is an error, not a field quietly left out.
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    # Stable for good: citations and eval items point at it. Lower-case
    # words and digits joined by hyphens, which also makes it safe as a
    # file name.
    id: Annotated[str, Field(pattern=DOCUMENT_ID_PATTERN, max_length=DOCUMENT_ID_MAX_LENGTH)]
    kind: DocumentKind
    title_en: Text
    title_ar: Text
    publisher: Text
    # Gregorian, as the publisher dates it. A TOML date: 2024-04-30.
    publication_date: date
    origin_url: HttpsAddress
    # SHA-256 of the file, lower-case hex.
    sha256: Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
    licence: Text
    licence_url: HttpsAddress

    @field_validator("sha256", mode="before")
    @classmethod
    def _lower_case(cls, value: object) -> object:
        return value.lower() if isinstance(value, str) else value

    @field_validator("publication_date")
    @classmethod
    def _gregorian(cls, value: date) -> date:
        # A Hijri date written as if it were Gregorian (1445-08-20) is still
        # a valid date; its year gives it away.
        if value.year < EARLIEST_YEAR:
            raise ValueError(f"must be Gregorian; {value.year} reads as a Hijri year")
        return value

    @property
    def file_name(self) -> str:
        """What the downloaded file is called, here and on the mirror."""
        return self.id + EXTENSIONS[self.kind]


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    document: list[ManifestDocument]

    @field_validator("document")
    @classmethod
    def _ids_once(cls, documents: list[ManifestDocument]) -> list[ManifestDocument]:
        seen: set[str] = set()
        for document in documents:
            if document.id in seen:
                raise ValueError(f"the id {document.id} is listed twice")
            seen.add(document.id)
        return documents

    def select(self, document_id: str | None) -> list[ManifestDocument]:
        """Every document, or the one with this id."""
        if document_id is None:
            return list(self.document)
        chosen = [document for document in self.document if document.id == document_id]
        if not chosen:
            raise ManifestError(f"The manifest lists no document {document_id}")
        return chosen


def load_manifest(path: Path = MANIFEST) -> Manifest:
    """Read and check the manifest. Raises `ManifestError` saying what is wrong."""
    try:
        with path.open("rb") as file:
            raw = tomllib.load(file)
    except OSError as error:
        raise ManifestError(f"Cannot read the manifest {path}: {error}") from error
    except tomllib.TOMLDecodeError as error:
        raise ManifestError(f"{path} is not valid TOML: {error}") from error
    try:
        return Manifest.model_validate(raw)
    except ValidationError as error:
        raise ManifestError(f"{path} is not a valid manifest:\n{error}") from error


def _cell(text: str) -> str:
    """Text that stays inside one Markdown table cell."""
    return " ".join(text.split()).replace("|", "\\|")


def _sources_rows(documents: Sequence[ManifestDocument]) -> list[str]:
    rows = [
        "| Id | Title | Kind | Publisher | Published | Licence | SHA-256 |",
        "| -- | ----- | ---- | --------- | --------- | ------- | ------- |",
    ]
    for document in sorted(documents, key=lambda document: document.id):
        title = f"[{_cell(document.title_en)}]({document.origin_url})<br>{_cell(document.title_ar)}"
        licence = f"[{_cell(document.licence)}]({document.licence_url})"
        rows.append(
            f"| `{document.id}` | {title} | {document.kind} | {_cell(document.publisher)} "
            f"| {document.publication_date.isoformat()} | {licence} "
            f"| `{document.sha256[:12]}` |"
        )
    return rows


def render_sources_list(manifest: Manifest) -> str:
    """The sources list, as Markdown, from the manifest alone."""
    lines = [
        "<!--",
        "  Generated from manifest.toml by `uv run python -m app.ingestion sources`.",
        "  Do not edit by hand: edit the manifest and run that command.",
        "-->",
        "",
        "# Sources",
        "",
        f"The {len(manifest.document)} documents the corpus is built from, with where",
        "each was published and the licence it is used under. A document is",
        "answerable only if it also passes its extraction grade. The full",
        "checksum of each file is in the manifest.",
        "",
        *_sources_rows(manifest.document),
    ]
    return "\n".join(lines) + "\n"
