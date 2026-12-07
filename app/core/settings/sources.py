"""
Where the files of the sources manifest are kept on this machine, and the
mirror the download step may fetch them from besides their origin.

The ingestion command reads both. The app reads only the folder, to serve a
document's original file; it never downloads.
"""

from pathlib import Path

from pydantic import field_validator

from .environment import ROOT_DIR, EnvironmentSettings


class SourcesSettings(EnvironmentSettings):
    """The downloaded documents' folder and the mirror."""

    # Where `download` puts each document, as `<id>.pdf` or `<id>.xlsx`,
    # where `grade` and `ingest` read them, and where the app serves them
    # from. Ignored by version control: the
    # documents are never committed.
    sources_dir: Path = ROOT_DIR / "data" / "raw"

    # A copy of the documents, laid out as `sources_dir` is, for when an
    # origin address stops working: an https:// address or a folder on this
    # machine. Tried before the origin; what it gives is held to the same
    # checksum.
    sources_mirror: str | None = None

    @field_validator("sources_mirror")
    @classmethod
    def _check_mirror(cls, value: str | None) -> str | None:
        if value is None or value.startswith("https://") or "://" not in value:
            return value
        # Any other scheme, plain HTTP above all, is a mistake: a copy sent
        # unencrypted can be swapped in transit, and nothing but the checksum
        # would notice.
        raise ValueError(
            "FASTAPI_SOURCES_MIRROR must be an https:// address or a folder on this machine"
        )
