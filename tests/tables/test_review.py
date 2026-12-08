"""
The PDF table review: `python -m app.ingestion review-tables`, run with the
arguments a person would type, over a manifest of fixture documents. It
reads the downloaded files and writes one page; nothing is stored.
"""

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from app.core.settings import Settings
from app.ingestion.__main__ import REVIEW_PAGE, main
from tests.helpers import ENGLISH_REPORT_PDF, SPREADSHEET, TABLES_REPORT_PDF, HashingEmbedder
from tests.ingestion.sources import listed, write_manifest

TABLES = listed("treatment-report-2023", TABLES_REPORT_PDF)
# A PDF with no table, and a spreadsheet, whose tables are not PDF tables.
NO_TABLES = listed("water-report-2023", ENGLISH_REPORT_PDF)
WORKBOOK = listed("regional-figures-2023", SPREADSHEET, kind="spreadsheet")


def _review(tmp_path: Path, settings: Settings, *arguments: str) -> str:
    """Download the fixtures as `download` would, run the command, and read the page."""
    folder = tmp_path / "raw"
    folder.mkdir()
    shutil.copy(TABLES_REPORT_PDF, folder / "treatment-report-2023.pdf")
    shutil.copy(ENGLISH_REPORT_PDF, folder / "water-report-2023.pdf")
    shutil.copy(SPREADSHEET, folder / "regional-figures-2023.xlsx")
    manifest = write_manifest(tmp_path, [NO_TABLES, TABLES, WORKBOOK])
    out = tmp_path / "review.html"
    main(
        ["review-tables", "--out", str(out), "--manifest", str(manifest), *arguments],
        settings=settings.model_copy(update={"sources_dir": folder}),
        embedder=HashingEmbedder(),
    )
    return out.read_text(encoding="utf-8")


def test_the_review_shows_each_pdf_table_s_picture_beside_what_would_be_stored(
    tmp_path: Path, settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    page = _review(tmp_path, settings)

    assert "(2 tables)" in capsys.readouterr().out
    sections = re.findall(r"<section.*?</section>", page, re.DOTALL)
    assert len(sections) == 2
    english, arabic = sections
    assert "treatment-report-2023, page 3 (printed 2), table 1 of the page" in english
    assert 'src="data:image/png;base64,' in english
    # The stored table: headers, sanitised names and types, typed values.
    assert "Capacity (m3 per day)" in english
    assert "capacity_m3_per_day · numeric" in english
    assert "71200" in english
    assert "column order" not in english
    # The Arabic one reads letter for letter, and asks for its column order checked.
    assert "page 4 (printed 3)" in arabic
    assert "المحطة" in arabic
    assert "column order" in arabic
    # Named in the order they are stored: the page's left column first.
    assert arabic.index("الطاقة اليومية") < arabic.index("المحطة")


def test_the_review_takes_at_most_the_tables_it_is_told_to(
    tmp_path: Path, settings: Settings
) -> None:
    page = _review(tmp_path, settings, "--per-document", "1")

    assert len(re.findall(r"<section", page)) == 1


def test_a_spreadsheet_not_downloaded_does_not_stop_the_review(
    tmp_path: Path, settings: Settings
) -> None:
    folder = tmp_path / "raw"
    folder.mkdir()
    shutil.copy(TABLES_REPORT_PDF, folder / "treatment-report-2023.pdf")
    manifest = write_manifest(tmp_path, [TABLES, WORKBOOK])
    out = tmp_path / "review.html"

    main(
        ["review-tables", "--out", str(out), "--manifest", str(manifest)],
        settings=settings.model_copy(update={"sources_dir": folder}),
        embedder=HashingEmbedder(),
    )

    assert len(re.findall(r"<section", out.read_text(encoding="utf-8"))) == 2


def test_a_document_that_is_not_downloaded_ends_the_review_with_why(
    tmp_path: Path, settings: Settings, capsys: pytest.CaptureFixture[str]
) -> None:
    manifest = write_manifest(tmp_path, [TABLES])

    with pytest.raises(SystemExit) as ended:
        main(
            ["review-tables", "--out", str(tmp_path / "review.html"), "--manifest", str(manifest)],
            settings=settings.model_copy(update={"sources_dir": tmp_path / "raw"}),
            embedder=HashingEmbedder(),
        )

    assert ended.value.code == 1
    assert "treatment-report-2023: not downloaded" in capsys.readouterr().err
    assert not (tmp_path / "review.html").exists()


def test_the_review_page_is_ignored_by_version_control() -> None:
    """It holds pictures of the corpus's pages, which are never committed."""
    root = Path(__file__).resolve().parent.parent.parent
    git = shutil.which("git")
    assert git is not None
    # The arguments are fixed, not input.
    ignored = subprocess.run(  # noqa: S603
        [git, "check-ignore", "--quiet", str(REVIEW_PAGE)], cwd=root, check=False
    )

    assert ignored.returncode == 0
