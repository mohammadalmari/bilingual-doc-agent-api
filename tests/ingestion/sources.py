"""Helpers for the tests of the sources manifest: writing one, and serving its files."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import httpx

# A document as the manifest lists it, with every field set. Tests change
# what they need with `{**DOCUMENT, ...}`.
DOCUMENT: dict[str, object] = {
    "id": "water-report-2023",
    "kind": "pdf",
    "title_en": "Water Authority Annual Report 2023",
    "title_ar": "التقرير السنوي لهيئة المياه ٢٠٢٣",
    "publisher": "Example Water Authority",
    "publication_date": date(2024, 3, 1),
    "origin_url": "https://water.example.org/reports/2023.pdf",
    "sha256": "0" * 64,
    "licence": "CC BY 4.0",
    "licence_url": "https://creativecommons.org/licenses/by/4.0/",
}


def _toml_value(value: object) -> str:
    if isinstance(value, date):
        return value.isoformat()
    # A JSON string is a TOML basic string.
    return json.dumps(value)


def manifest_text(documents: list[Mapping[str, object]]) -> str:
    """The manifest listing these documents, as TOML."""
    blocks = [
        "[[document]]\n"
        + "".join(f"{key} = {_toml_value(value)}\n" for key, value in document.items())
        for document in documents
    ]
    return "\n".join(blocks)


def write_manifest(folder: Path, documents: list[Mapping[str, object]]) -> Path:
    path = folder / "manifest.toml"
    path.write_text(manifest_text(documents), encoding="utf-8")
    return path


def listed(document_id: str, file: Path, **changes: object) -> dict[str, object]:
    """A document whose origin serves `file` and whose checksum is that file's."""
    return {
        **DOCUMENT,
        "id": document_id,
        "origin_url": f"https://origin.example.org/{document_id}{file.suffix}",
        "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
        **changes,
    }


@dataclass
class FakeWeb:
    """
    Stands in for the internet: serves files by address, says 404 for any
    other, and keeps every address asked for.
    """

    files: dict[str, bytes] = field(default_factory=dict)
    redirects: dict[str, str] = field(default_factory=dict)
    requested: list[str] = field(default_factory=list)

    def serve(self, url: str, content: bytes) -> None:
        self.files[url] = content

    def redirect(self, url: str, location: str) -> None:
        self.redirects[url] = location

    def handle(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.requested.append(url)
        if url in self.redirects:
            return httpx.Response(302, headers={"Location": self.redirects[url]})
        if url in self.files:
            return httpx.Response(200, content=self.files[url])
        return httpx.Response(404)

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)
