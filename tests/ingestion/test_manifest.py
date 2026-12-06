"""
Unit tests for the sources manifest: what it must record, what it refuses,
and the sources list made from it. No app, no database.
"""

from datetime import date
from pathlib import Path

import pytest

from app.ingestion.manifest import ManifestError, load_manifest, render_sources_list
from tests.ingestion.sources import DOCUMENT, write_manifest

# The committed manifest and the sources list made from it. Written out, not
# imported: if either moved by accident, the tests should notice.
ROOT = Path(__file__).resolve().parent.parent.parent
MANIFEST = ROOT / "sources" / "manifest.toml"
SOURCES_LIST = ROOT / "sources" / "SOURCES.md"


def test_a_manifest_records_each_documents_id_titles_origin_checksum_publisher_date_and_licence(
    tmp_path: Path,
) -> None:
    path = write_manifest(tmp_path, [DOCUMENT])

    [document] = load_manifest(path).document

    assert document.id == "water-report-2023"
    assert document.title_en == "Water Authority Annual Report 2023"
    assert document.title_ar == "التقرير السنوي لهيئة المياه ٢٠٢٣"
    assert document.origin_url == "https://water.example.org/reports/2023.pdf"
    assert document.sha256 == "0" * 64
    assert document.publisher == "Example Water Authority"
    assert document.publication_date == date(2024, 3, 1)
    assert document.licence == "CC BY 4.0"
    assert document.file_name == "water-report-2023.pdf"


def test_a_spreadsheet_is_kept_under_its_id_as_a_workbook(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, [{**DOCUMENT, "kind": "spreadsheet"}])

    assert load_manifest(path).document[0].file_name == "water-report-2023.xlsx"


def _without(key: str) -> dict[str, object]:
    return {name: value for name, value in DOCUMENT.items() if name != key}


@pytest.mark.parametrize(
    "document",
    [
        _without("title_ar"),
        _without("title_en"),
        _without("origin_url"),
        _without("sha256"),
        _without("publisher"),
        _without("publication_date"),
        _without("licence"),
        _without("licence_url"),
        {**DOCUMENT, "title_ar": "  "},
        {**DOCUMENT, "id": "../../etc/passwd"},  # the id names a file
        {**DOCUMENT, "id": "Water Report"},
        {**DOCUMENT, "kind": "docx"},
        {**DOCUMENT, "origin_url": "http://water.example.org/2023.pdf"},  # not encrypted
        {**DOCUMENT, "origin_url": "file:///etc/passwd"},
        {**DOCUMENT, "sha256": "abc123"},
        {**DOCUMENT, "publication_date": "March 2024"},
        {**DOCUMENT, "publication_date": "1445-08-20"},  # Hijri, read as an impossible date
        {**DOCUMENT, "licnce": "CC BY 4.0"},  # misspelt, so the licence is missing
    ],
)
def test_a_document_missing_a_field_or_with_one_that_cannot_be_right_is_refused(
    tmp_path: Path, document: dict[str, object]
) -> None:
    path = write_manifest(tmp_path, [document])

    with pytest.raises(ManifestError, match="not a valid manifest"):
        load_manifest(path)


def test_two_documents_with_one_id_are_refused(tmp_path: Path) -> None:
    path = write_manifest(tmp_path, [DOCUMENT, {**DOCUMENT, "title_en": "Another"}])

    with pytest.raises(ManifestError, match="listed twice"):
        load_manifest(path)


@pytest.mark.parametrize(
    "text",
    [
        "[[document]\nid = 'x'",  # not TOML
        "title = 'no documents table'",
    ],
)
def test_a_file_that_is_not_a_manifest_is_refused_with_what_is_wrong(
    tmp_path: Path, text: str
) -> None:
    path = tmp_path / "manifest.toml"
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ManifestError, match=str(path)):
        load_manifest(path)


def test_a_missing_manifest_is_refused_with_its_path(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="Cannot read the manifest"):
        load_manifest(tmp_path / "nowhere.toml")


def test_the_sources_list_names_each_document_in_both_languages_with_its_licence(
    tmp_path: Path,
) -> None:
    second = {**DOCUMENT, "id": "budget-2022", "title_en": "Budget | 2022", "licence": "OGL"}
    manifest = load_manifest(write_manifest(tmp_path, [DOCUMENT, second]))

    rendered = render_sources_list(manifest)

    rows = [line for line in rendered.splitlines() if line.startswith("| `")]
    assert len(rows) == 2
    # In id order, whatever the manifest's order.
    assert rows[0].startswith("| `budget-2022`")
    assert "Budget \\| 2022" in rows[0]  # a pipe in a title stays in its cell
    assert "التقرير السنوي لهيئة المياه ٢٠٢٣" in rows[1]
    assert "[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)" in rows[1]
    assert "2024-03-01" in rows[1]
    assert "Do not edit by hand" in rendered


# --- the committed manifest -------------------------------------------------


def test_the_committed_manifest_is_valid() -> None:
    manifest = load_manifest(MANIFEST)

    assert manifest.document


def test_the_committed_sources_list_is_the_one_the_manifest_generates() -> None:
    """Fails when the list was edited by hand, or the manifest changed without it."""
    expected = render_sources_list(load_manifest(MANIFEST))

    assert SOURCES_LIST.read_text(encoding="utf-8") == expected
