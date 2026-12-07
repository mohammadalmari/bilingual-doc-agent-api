"""
The documents of the sources manifest through the ingestion command:
`download`, `grade`, `ingest` and `sources`, run with the arguments a person
would type, against the real database.

The internet is a stand-in that serves the fixture files by address, and
the embedding model is a stand-in. The command starts its own event loop,
as it does from a shell, so the tests call it from a worker thread.
"""

import shutil
import subprocess
from collections.abc import Mapping
from datetime import date
from pathlib import Path

import pytest
from asyncer import asyncify
from fastapi import FastAPI
from openpyxl import Workbook
from sqlmodel import col, func, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.settings import Settings
from app.ingestion.__main__ import main
from app.ingestion.models import Chunk, Document, Embedding, ExtractedTable, Page
from app.retrieval.service import DateRange, retrieve
from tests.helpers import (
    ARABIC_REPORT_PDF,
    BROKEN_REPORT_PDF,
    ENGLISH_REPORT_PDF,
    FULL_TEXT,
    SPREADSHEET,
    HashingEmbedder,
    OrderKeepingReranker,
)
from tests.ingestion.sources import FakeWeb, listed, write_manifest

pytestmark = pytest.mark.anyio

ENGLISH = listed("water-report-2023", ENGLISH_REPORT_PDF, publication_date=date(2024, 3, 1))
ARABIC = listed(
    "transport-report-2021",
    ARABIC_REPORT_PDF,
    title_en="Transport Authority Annual Report 2021",
    title_ar="هيئة النقل المثالية: التقرير السنوي لعام 2021",
    publication_date=date(2022, 5, 15),
)
BROKEN = listed("port-report-2021", BROKEN_REPORT_PDF)
FILES = {
    "water-report-2023": ENGLISH_REPORT_PDF,
    "transport-report-2021": ARABIC_REPORT_PDF,
    "port-report-2021": BROKEN_REPORT_PDF,
}


@pytest.fixture
def web() -> FakeWeb:
    """The internet, serving each fixture document at its origin address."""
    web = FakeWeb()
    for document in (ENGLISH, ARABIC, BROKEN):
        web.serve(str(document["origin_url"]), FILES[str(document["id"])].read_bytes())
    return web


@pytest.fixture
def sources_settings(settings: Settings, tmp_path: Path, app: FastAPI) -> Settings:
    """
    The test settings, with downloaded documents kept in a folder of the
    test's own. Through `app`, so that what a test ingests is emptied after
    it, whether or not it reads the database itself.
    """
    return settings.model_copy(update={"sources_dir": tmp_path / "raw"})


class Command:
    """Runs `python -m app.ingestion` against one manifest, as a person would."""

    def __init__(self, manifest: Path, settings: Settings, web: FakeWeb) -> None:
        self.manifest = manifest
        self.settings = settings
        self.web = web
        self.embedder = HashingEmbedder()

    async def __call__(self, *arguments: str, settings: Settings | None = None) -> None:
        argv = [*arguments, "--manifest", str(self.manifest)]
        await asyncify(main)(
            argv,
            settings=settings or self.settings,
            embedder=self.embedder,
            transport=self.web.transport,
        )


def _command(
    tmp_path: Path, settings: Settings, web: FakeWeb, documents: list[Mapping[str, object]]
) -> Command:
    return Command(write_manifest(tmp_path, documents), settings, web)


async def _count(
    db: AsyncSession, table: type[Document | Page | Chunk | Embedding | ExtractedTable]
) -> int:
    return (await db.exec(select(func.count()).select_from(table))).one()


# --- download ---------------------------------------------------------------


async def test_download_fetches_each_document_from_its_origin_and_keeps_it_under_its_id(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH, ARABIC])

    await run("download")

    folder = sources_settings.sources_dir
    assert sorted(path.name for path in folder.iterdir()) == [
        "transport-report-2021.pdf",
        "water-report-2023.pdf",
    ]
    assert (folder / "water-report-2023.pdf").read_bytes() == ENGLISH_REPORT_PDF.read_bytes()
    assert capsys.readouterr().out.splitlines() == [
        "water-report-2023: downloaded from its origin",
        "transport-report-2021: downloaded from its origin",
    ]


async def test_a_document_whose_checksum_does_not_match_fails_the_download_loudly_and_is_not_kept(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The publisher replaced the file after the manifest was written.
    web.serve(str(ENGLISH["origin_url"]), b"%PDF-1.7 a different file")
    run = _command(tmp_path, sources_settings, web, [ENGLISH, ARABIC])

    with pytest.raises(SystemExit) as exit_:
        await run("download")

    assert exit_.value.code == 1
    error = capsys.readouterr().err
    assert "water-report-2023: CHECKSUM MISMATCH" in error
    assert str(ENGLISH["sha256"]) in error
    # Nothing of the wrong file is left, not even half written; the other
    # document was still fetched.
    assert [path.name for path in sources_settings.sources_dir.iterdir()] == [
        "transport-report-2021.pdf"
    ]


async def test_a_document_already_downloaded_is_not_fetched_again(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH])
    await run("download")
    web.requested.clear()

    await run("download")

    assert web.requested == []
    assert capsys.readouterr().out.splitlines()[-1] == "water-report-2023: already downloaded"


async def test_a_downloaded_file_that_changed_on_disk_is_fetched_again(
    tmp_path: Path, sources_settings: Settings, web: FakeWeb
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH])
    await run("download")
    target = sources_settings.sources_dir / "water-report-2023.pdf"
    target.write_bytes(b"truncated")

    await run("download")

    assert target.read_bytes() == ENGLISH_REPORT_PDF.read_bytes()


async def test_a_document_its_origin_no_longer_serves_fails_the_download(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gone = {**ENGLISH, "origin_url": "https://origin.example.org/moved.pdf"}
    run = _command(tmp_path, sources_settings, web, [gone])

    with pytest.raises(SystemExit) as exit_:
        await run("download")

    assert exit_.value.code == 1
    assert "water-report-2023: could not be downloaded" in capsys.readouterr().err
    assert list(sources_settings.sources_dir.iterdir()) == []


async def test_a_file_larger_than_any_document_is_refused(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The cap is lowered to below the fixture's size rather than serving 200 MB."""
    monkeypatch.setattr("app.ingestion.download.MAX_DOWNLOAD_BYTES", 1000)
    run = _command(tmp_path, sources_settings, web, [ENGLISH])

    with pytest.raises(SystemExit):
        await run("download")

    assert "larger than" in capsys.readouterr().err
    assert list(sources_settings.sources_dir.iterdir()) == []


async def test_an_origin_may_redirect_to_another_https_address(
    tmp_path: Path, sources_settings: Settings, web: FakeWeb
) -> None:
    content = web.files.pop(str(ENGLISH["origin_url"]))
    web.serve("https://cdn.example.org/water.pdf", content)
    web.redirect(str(ENGLISH["origin_url"]), "https://cdn.example.org/water.pdf")
    run = _command(tmp_path, sources_settings, web, [ENGLISH])

    await run("download")

    assert (sources_settings.sources_dir / "water-report-2023.pdf").is_file()


@pytest.mark.parametrize(
    "location",
    [
        "http://cdn.example.org/water.pdf",  # unencrypted
        "https://127.0.0.1/water.pdf",  # this machine
        "https://169.254.169.254/latest/meta-data/",  # a cloud metadata service
        "https://10.0.0.5/water.pdf",  # the private network
        "https://localhost/water.pdf",
        "https://2130706433/water.pdf",  # 127.0.0.1 written as one number
        "https://0x7f000001/water.pdf",  # and in hex
        "https://127.1/water.pdf",  # and shortened
    ],
)
async def test_a_redirect_off_https_or_into_this_network_is_refused_before_it_is_followed(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
    location: str,
) -> None:
    web.redirect(str(ENGLISH["origin_url"]), location)
    web.serve(location, ENGLISH_REPORT_PDF.read_bytes())
    run = _command(tmp_path, sources_settings, web, [ENGLISH])

    with pytest.raises(SystemExit):
        await run("download")

    assert "water-report-2023: could not be downloaded" in capsys.readouterr().err
    assert location not in web.requested


async def test_a_download_that_trickles_past_its_time_limit_is_abandoned(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every read is in time; the whole is not. The clock moves ten minutes a read."""
    minutes = iter(range(0, 1_000_000, 600))
    monkeypatch.setattr("app.ingestion.download.monotonic", lambda: float(next(minutes)))
    monkeypatch.setattr("app.ingestion.download._CHUNK_BYTES", 1024)
    run = _command(tmp_path, sources_settings, web, [ENGLISH])

    with pytest.raises(SystemExit):
        await run("download")

    assert "took longer than" in capsys.readouterr().err
    assert list(sources_settings.sources_dir.iterdir()) == []


async def test_download_reads_from_a_mirror_folder_before_the_origin(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    shutil.copy(ENGLISH_REPORT_PDF, mirror / "water-report-2023.pdf")
    run = _command(tmp_path, sources_settings, web, [ENGLISH])

    await run(
        "download", settings=sources_settings.model_copy(update={"sources_mirror": str(mirror)})
    )

    assert web.requested == []
    assert capsys.readouterr().out.splitlines() == ["water-report-2023: downloaded from the mirror"]
    assert (sources_settings.sources_dir / "water-report-2023.pdf").is_file()


async def test_download_reads_from_a_mirror_address_and_falls_back_to_the_origin(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The mirror has one document; the origin no longer serves it, and serves the other."""
    web.serve(
        "https://mirror.example.org/corpus/water-report-2023.pdf",
        web.files.pop(str(ENGLISH["origin_url"])),
    )
    mirrored = sources_settings.model_copy(
        update={"sources_mirror": "https://mirror.example.org/corpus/"}
    )
    run = _command(tmp_path, mirrored, web, [ENGLISH, ARABIC])

    await run("download")

    assert capsys.readouterr().out.splitlines() == [
        "water-report-2023: downloaded from the mirror",
        "transport-report-2021: downloaded from its origin",
    ]


async def test_a_mirror_copy_that_does_not_match_fails_loudly_rather_than_falling_back(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mirror = tmp_path / "mirror"
    mirror.mkdir()
    (mirror / "water-report-2023.pdf").write_bytes(b"%PDF-1.7 stale copy")
    run = _command(tmp_path, sources_settings, web, [ENGLISH])

    with pytest.raises(SystemExit):
        await run(
            "download", settings=sources_settings.model_copy(update={"sources_mirror": str(mirror)})
        )

    assert "CHECKSUM MISMATCH: the file from the mirror" in capsys.readouterr().err
    assert web.requested == []


def test_downloaded_documents_are_ignored_by_version_control(settings: Settings) -> None:
    root = Path(__file__).resolve().parent.parent.parent
    default_folder = Settings.model_fields["sources_dir"].default
    assert isinstance(default_folder, Path)

    git = shutil.which("git")
    assert git is not None
    # The arguments are fixed, not input.
    ignored = subprocess.run(  # noqa: S603
        [git, "check-ignore", "--quiet", str(default_folder / "some-report.pdf")],
        cwd=root,
        check=False,
    )

    assert ignored.returncode == 0


# --- grade ------------------------------------------------------------------


async def test_the_grader_report_lists_each_document_with_its_failing_pages_and_stores_nothing(
    db: AsyncSession,
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH, BROKEN, ARABIC])
    await run("download")
    capsys.readouterr()

    await run("grade")

    english, broken, arabic, total = capsys.readouterr().out.splitlines()
    assert english == "water-report-2023: pass (5 pages)"
    assert arabic.startswith("transport-report-2021: pass (")
    assert broken.startswith("port-report-2021: FAIL (4 pages): ")
    for reason in ("page 2 is unexpected script", "page 3 is reversed", "page 4 is scanned"):
        assert reason in broken
    assert "page 1" not in broken
    assert total == "2 of 3 pass"
    assert await _count(db, Document) == 0


async def test_the_grader_report_says_which_documents_are_not_downloaded_or_changed(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH, ARABIC])
    await run("download", "--document", "water-report-2023")
    (sources_settings.sources_dir / "water-report-2023.pdf").write_bytes(b"edited")
    capsys.readouterr()

    await run("grade")

    english, arabic, total = capsys.readouterr().out.splitlines()
    assert "is not the file the manifest lists" in english
    assert arabic == "transport-report-2021: not downloaded; run `download` first"
    assert total == "0 of 2 pass"


async def test_a_pdf_that_cannot_be_read_fails_the_grader_and_the_others_are_still_reported(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    truncated = tmp_path / "truncated.pdf"
    truncated.write_bytes(ENGLISH_REPORT_PDF.read_bytes()[:500])
    unreadable = listed("cut-off-report", truncated)
    web.serve(str(unreadable["origin_url"]), truncated.read_bytes())
    run = _command(tmp_path, sources_settings, web, [unreadable, ENGLISH])
    await run("download")
    capsys.readouterr()

    await run("grade")

    cut_off, english, total = capsys.readouterr().out.splitlines()
    assert cut_off.startswith("cut-off-report: FAIL (not a readable PDF)")
    assert english == "water-report-2023: pass (5 pages)"
    assert total == "1 of 2 pass"


async def test_a_workbook_passes_the_grader_and_a_file_that_is_not_one_fails(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    workbook = Workbook()
    workbook.active.append(["Year", "Visitors"])
    workbook.create_sheet("Notes")
    good = tmp_path / "good.xlsx"
    workbook.save(good)
    bad = tmp_path / "bad.xlsx"
    bad.write_bytes(b"not a zip file")
    sheets = listed("visitors-2023", good, kind="spreadsheet")
    broken = listed("visitors-2022", bad, kind="spreadsheet")
    web.serve(str(sheets["origin_url"]), good.read_bytes())
    web.serve(str(broken["origin_url"]), bad.read_bytes())
    run = _command(tmp_path, sources_settings, web, [sheets, broken])
    await run("download")
    capsys.readouterr()

    await run("grade")

    passing, failing, total = capsys.readouterr().out.splitlines()
    assert passing == "visitors-2023: pass (2 sheets)"
    assert failing.startswith("visitors-2022: FAIL (not a workbook)")
    assert total == "1 of 2 pass"


async def test_a_document_id_the_manifest_does_not_list_ends_the_command_with_why(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH])

    with pytest.raises(SystemExit) as exit_:
        await run("grade", "--document", "no-such-report")

    assert exit_.value.code == 1
    assert "The manifest lists no document no-such-report" in capsys.readouterr().err


async def test_an_invalid_manifest_ends_the_command_with_what_is_wrong(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [{**ENGLISH, "licence": ""}])

    with pytest.raises(SystemExit) as exit_:
        await run("download")

    assert exit_.value.code == 1
    assert "licence" in capsys.readouterr().err
    assert web.requested == []


# --- ingest -----------------------------------------------------------------


async def test_ingest_stores_each_document_under_its_manifest_id_with_what_the_manifest_says(
    db: AsyncSession,
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH, ARABIC])
    await run("download")
    capsys.readouterr()

    await run("ingest")

    english = await db.get_one(Document, "water-report-2023")
    assert english.kind == "pdf"
    assert english.title_en == ENGLISH["title_en"]
    assert english.title_ar == ENGLISH["title_ar"]
    assert english.publisher == ENGLISH["publisher"]
    assert english.publication_date == date(2024, 3, 1)
    assert english.origin_url == ENGLISH["origin_url"]
    assert english.checksum == ENGLISH["sha256"]
    arabic = await db.get_one(Document, "transport-report-2021")
    assert arabic.publication_date == date(2022, 5, 15)
    chunks = await _count(db, Chunk)
    assert chunks > 0
    assert await _count(db, Embedding) == chunks
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "water-report-2023: 5 pages"
    assert out[-1] == f"{chunks} embeddings"


async def test_a_document_that_fails_its_grade_is_ingested_but_kept_out_of_the_corpus(
    db: AsyncSession,
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [BROKEN])
    await run("download")
    capsys.readouterr()

    await run("ingest")

    assert await _count(db, Page) == 4
    assert await _count(db, Chunk) == 0
    assert "port-report-2021: 4 pages, excluded from the corpus" in capsys.readouterr().out


async def _chunks_of(db: AsyncSession, document_id: str) -> list[int]:
    statement = (
        select(Chunk.id)
        .join(Page, col(Page.id) == col(Chunk.page_id))
        .where(Page.document_id == document_id)
        .order_by(col(Chunk.id))
    )
    return [id_ for id_ in (await db.exec(statement)).all() if id_ is not None]


async def test_re_ingesting_one_document_replaces_its_pages_and_chunks_and_leaves_the_others(
    db: AsyncSession, tmp_path: Path, sources_settings: Settings, web: FakeWeb
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH, ARABIC])
    await run("download")
    await run("ingest")
    english_before = await _chunks_of(db, "water-report-2023")
    arabic_before = await _chunks_of(db, "transport-report-2021")
    arabic_embeddings = await _count(db, Embedding) - len(english_before)
    pages = await _count(db, Page)

    # The manifest's title for it changed; the document is ingested again.
    renamed = {**ENGLISH, "title_en": "Water Authority Annual Report 2023 (revised)"}
    run = _command(tmp_path, sources_settings, web, [renamed, ARABIC])
    await run("ingest", "--document", "water-report-2023")

    db.expire_all()
    english = await db.get_one(Document, "water-report-2023")
    assert english.title_en == "Water Authority Annual Report 2023 (revised)"
    english_after = await _chunks_of(db, "water-report-2023")
    # Same pages, new rows: none of the old chunks is left, as many new ones.
    assert len(english_after) == len(english_before)
    assert not set(english_after) & set(english_before)
    assert await _count(db, Page) == pages
    assert await _chunks_of(db, "transport-report-2021") == arabic_before
    assert await _count(db, Embedding) == len(english_after) + arabic_embeddings
    assert await _count(db, Document) == 2


async def test_ingest_refuses_a_file_that_changed_since_it_was_downloaded_and_stores_nothing(
    db: AsyncSession,
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH, ARABIC])
    await run("download")
    shutil.copy(BROKEN_REPORT_PDF, sources_settings.sources_dir / "transport-report-2021.pdf")

    with pytest.raises(SystemExit) as exit_:
        await run("ingest")

    assert exit_.value.code == 1
    assert "transport-report-2021" in capsys.readouterr().err
    assert await _count(db, Document) == 0


async def test_a_spreadsheet_s_tables_are_extracted_chunked_and_embedded_with_its_details(
    db: AsyncSession,
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sheet = listed(
        "visitors-2023", SPREADSHEET, kind="spreadsheet", publication_date=date(2024, 1, 31)
    )
    web.serve(str(sheet["origin_url"]), SPREADSHEET.read_bytes())
    run = _command(tmp_path, sources_settings, web, [sheet])
    await run("download")
    capsys.readouterr()

    await run("ingest")

    document = await db.get_one(Document, "visitors-2023")
    assert document.kind == "spreadsheet"
    assert document.title_ar == sheet["title_ar"]
    assert document.publication_date == date(2024, 1, 31)
    assert await _count(db, Page) == 0
    # The two sheets with a table; the third has one line of text.
    assert await _count(db, ExtractedTable) == 2
    assert await _count(db, Chunk) == 2
    assert await _count(db, Embedding) == 2
    assert capsys.readouterr().out.splitlines()[0] == (
        'visitors-2023: 3 sheets, 2 tables (sheet "Notes" has no table: '
        "no row has two or more filled cells)"
    )


async def test_a_document_listed_again_as_a_pdf_after_a_spreadsheet_is_stored_as_a_pdf(
    db: AsyncSession, tmp_path: Path, sources_settings: Settings, web: FakeWeb
) -> None:
    """A document registered under the wrong kind is put right by ingesting it again."""
    run = _command(tmp_path, sources_settings, web, [{**ENGLISH, "kind": "spreadsheet"}])
    sources_settings.sources_dir.mkdir()
    shutil.copy(ENGLISH_REPORT_PDF, sources_settings.sources_dir / "water-report-2023.xlsx")
    await run("ingest")
    run = _command(tmp_path, sources_settings, web, [ENGLISH])
    await run("download")

    await run("ingest")

    db.expire_all()
    document = await db.get_one(Document, "water-report-2023")
    assert document.kind == "pdf"
    assert await _count(db, Page) == 5


async def test_the_publication_date_from_the_manifest_filters_retrieval(
    db: AsyncSession,
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    reranker: OrderKeepingReranker,
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH, ARABIC])
    await run("download")
    await run("ingest")

    async def found(date_range: DateRange) -> set[str]:
        passages = await retrieve(
            db,
            run.embedder,
            reranker,
            "the annual report of the authority التقرير السنوي",
            configurations=FULL_TEXT,
            date_range=date_range,
        )
        return {passage.document_id for passage in passages}

    assert await found(DateRange(date(2024, 1, 1), date(2024, 12, 31))) == {"water-report-2023"}
    assert await found(DateRange(end=date(2023, 1, 1))) == {"transport-report-2021"}


async def test_ingest_says_which_device_the_embedding_model_ran_on(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH])
    run.embedder.device = "mps"
    await run("download")
    capsys.readouterr()

    await run("ingest")

    assert capsys.readouterr().out.splitlines()[-1].endswith(" embeddings, on mps")


# --- sources ----------------------------------------------------------------


async def test_sources_writes_the_sources_list_beside_the_manifest_and_check_finds_it_current(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH, ARABIC])

    await run("sources")
    await run("sources", "--check")

    written = (tmp_path / "SOURCES.md").read_text(encoding="utf-8")
    assert "`water-report-2023`" in written
    assert "هيئة النقل المثالية" in written
    assert capsys.readouterr().out.splitlines()[-1].endswith("matches the manifest")


async def test_sources_check_fails_when_the_list_was_edited_by_hand(
    tmp_path: Path,
    sources_settings: Settings,
    web: FakeWeb,
    capsys: pytest.CaptureFixture[str],
) -> None:
    run = _command(tmp_path, sources_settings, web, [ENGLISH])
    await run("sources")
    listing = tmp_path / "SOURCES.md"
    listing.write_text(listing.read_text(encoding="utf-8") + "| extra | row |\n", encoding="utf-8")

    with pytest.raises(SystemExit) as exit_:
        await run("sources", "--check")

    assert exit_.value.code == 1
    assert "does not match the manifest" in capsys.readouterr().err
