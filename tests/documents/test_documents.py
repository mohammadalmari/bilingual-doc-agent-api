"""
The source document endpoints: a corpus document's file and its details.
Over HTTP, against the real database, with the fixture documents ingested
for real and their files in a sources folder of the test's own.
"""

import shutil
from collections.abc import Callable
from pathlib import Path

import anyio
import pytest
from fastapi import FastAPI
from httpx import AsyncClient
from openpyxl import Workbook
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlmodel.ext.asyncio.session import AsyncSession
from starlette.types import Message

from app.core.settings import Settings, get_settings
from app.documents.service import DocumentNotFoundError, find_document
from app.ingestion.models import Document
from tests.helpers import (
    ARABIC_REPORT,
    ARABIC_REPORT_TITLE,
    BROKEN_REPORT,
    BROKEN_REPORT_PDF,
    DOCUMENTS,
    ENGLISH_REPORT,
    ENGLISH_REPORT_PDF,
    ENGLISH_REPORT_TITLE,
    SERVICE_TOKEN,
    bearer,
)

pytestmark = pytest.mark.anyio

PDF = "application/pdf"
XLSX = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

# Beside the sources folder, where an id that escapes it would land.
SECRET = b"not a document of the corpus"

ARABIC_DIGITS_ONE_TO_THREE = [chr(0x0661), chr(0x0662), chr(0x0663)]


def file_of(document_id: str) -> str:
    return f"{DOCUMENTS}/{document_id}/file"


def details_of(document_id: str) -> str:
    return f"{DOCUMENTS}/{document_id}"


@pytest.fixture
def sources_dir(app: FastAPI, settings: Settings, tmp_path: Path) -> Path:
    """
    An empty sources folder the app serves from, with a secret file beside
    it. The fixture documents are copied in as `download` names them.
    """
    folder = tmp_path / "raw"
    folder.mkdir()
    (tmp_path / "outside.pdf").write_bytes(SECRET)
    (tmp_path / "outside").write_bytes(SECRET)
    moved = settings.model_copy(update={"sources_dir": folder})
    app.dependency_overrides[get_settings] = lambda: moved
    return folder


async def register_spreadsheet(db: AsyncSession) -> str:
    """A spreadsheet as ingestion holds one today: a document row, no pages."""
    db.add(
        Document(
            id="example-budget-2022",
            kind="spreadsheet",
            title_en="Example Budget 2022",
            checksum="0" * 64,
        )
    )
    await db.commit()
    return "example-budget-2022"


def download(folder: Path, source: Path, document_id: str) -> None:
    shutil.copyfile(source, folder / f"{document_id}.pdf")


# --- GET /documents/{id}/file -----------------------------------------------


async def test_a_document_file_is_returned_whole_as_a_pdf(
    client: AsyncClient, sources_dir: Path, english_report: str
) -> None:
    download(sources_dir, ENGLISH_REPORT_PDF, english_report)

    response = await client.get(file_of(english_report))

    assert response.status_code == 200
    assert response.headers["content-type"] == PDF
    assert response.content == ENGLISH_REPORT_PDF.read_bytes()
    # Shown in the browser, not saved.
    assert response.headers["content-disposition"].startswith("inline")


# Each the way a request that did not come through the web app may look.
NOT_THE_WEB_APP = [
    pytest.param({}, id="no-credential"),
    pytest.param(bearer("a-guessed-token"), id="wrong-token"),
    # The right token under another scheme is still not the web app's header.
    pytest.param({"Authorization": f"Basic {SERVICE_TOKEN}"}, id="other-scheme"),
    pytest.param({"Authorization": "Bearer"}, id="empty-bearer"),
    # The right token with more after it must not pass on a prefix.
    pytest.param(bearer(f"{SERVICE_TOKEN}x"), id="token-plus-one"),
    # Non-ASCII must be refused, not crash the comparison.
    pytest.param({b"Authorization": "Bearer رمز".encode()}, id="arabic-token"),
]


@pytest.mark.parametrize("headers", NOT_THE_WEB_APP)
async def test_a_document_file_is_refused_to_a_request_that_did_not_come_through_the_web_app(
    stranger: AsyncClient,
    sources_dir: Path,
    english_report: str,
    headers: dict[str, str] | dict[bytes, bytes],
) -> None:
    download(sources_dir, ENGLISH_REPORT_PDF, english_report)

    response = await stranger.get(file_of(english_report), headers=headers)

    assert response.status_code == 401
    assert response.headers["www-authenticate"] == "Bearer"
    assert ENGLISH_REPORT_PDF.read_bytes()[:1024] not in response.content


async def test_a_byte_range_of_a_document_file_is_returned_on_its_own(
    client: AsyncClient, sources_dir: Path, english_report: str
) -> None:
    download(sources_dir, ENGLISH_REPORT_PDF, english_report)
    whole = ENGLISH_REPORT_PDF.read_bytes()

    response = await client.get(file_of(english_report), headers={"Range": "bytes=100-199"})

    assert response.status_code == 206
    assert response.content == whole[100:200]
    assert response.headers["content-range"] == f"bytes 100-199/{len(whole)}"
    assert response.headers["accept-ranges"] == "bytes"


async def test_a_spreadsheet_file_is_returned_as_a_spreadsheet(
    client: AsyncClient, db: AsyncSession, sources_dir: Path
) -> None:
    await register_spreadsheet(db)
    workbook = Workbook()
    workbook.save(sources_dir / "example-budget-2022.xlsx")

    response = await client.get(file_of("example-budget-2022"))

    assert response.status_code == 200
    assert response.headers["content-type"] == XLSX
    assert response.content == (sources_dir / "example-budget-2022.xlsx").read_bytes()


async def test_no_database_connection_is_held_while_a_file_is_sent(
    app: FastAPI, sources_dir: Path, english_report: str
) -> None:
    # Called as a server would, not through httpx, which hands the response
    # over only once the app is done: a slow download must not keep one of
    # the pool's few connections from the questions.
    download(sources_dir, ENGLISH_REPORT_PDF, english_report)
    engine = app.state.engine
    assert isinstance(engine, AsyncEngine)
    held_while_sending: list[int] = []
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "GET",
        "scheme": "http",
        "path": file_of(english_report),
        "raw_path": file_of(english_report).encode(),
        "query_string": b"",
        "headers": [(b"host", b"localhost")],
        "client": ("127.0.0.1", 1),
        "server": ("localhost", 80),
    }

    requests = iter([{"type": "http.request", "body": b"", "more_body": False}])

    async def receive() -> Message:
        # The request, then a client that stays until the response is sent.
        request = next(requests, None)
        if request is not None:
            return request
        await anyio.sleep_forever()
        raise AssertionError("unreachable")

    async def send(message: Message) -> None:
        if message["type"] == "http.response.body":
            held_while_sending.append(engine.pool.checkedout())

    await app(scope, receive, send)

    assert held_while_sending
    assert max(held_while_sending) == 0


async def test_a_document_in_the_database_but_not_downloaded_is_not_found(
    client: AsyncClient, sources_dir: Path, english_report: str
) -> None:
    response = await client.get(file_of(english_report))

    assert response.status_code == 404


async def test_a_link_in_the_sources_folder_to_a_file_outside_it_is_not_followed(
    client: AsyncClient, db: AsyncSession, sources_dir: Path
) -> None:
    db.add(Document(id="planted", kind="pdf", title_en="Planted", checksum="0" * 64))
    await db.commit()
    (sources_dir / "planted.pdf").symlink_to(sources_dir.parent / "outside.pdf")

    response = await client.get(file_of("planted"))

    assert response.status_code == 404
    assert SECRET not in response.content


@pytest.mark.parametrize(
    "path",
    [
        # An encoded slash. The server decodes it before routing, so the
        # route's shape (one segment for the id) is what refuses it: a route
        # that took the rest of the path as the id would serve the secret.
        f"{DOCUMENTS}/..%2Foutside/file",
        # The dots encoded too.
        f"{DOCUMENTS}/%2E%2E%2Foutside/file",
    ],
)
async def test_an_id_cannot_reach_a_file_outside_the_sources_folder(
    client: AsyncClient, sources_dir: Path, path: str
) -> None:
    response = await client.get(path)

    assert response.status_code == 404
    assert SECRET not in response.content


async def test_a_planted_row_whose_id_is_a_path_is_not_a_document(
    db: AsyncSession, sources_dir: Path
) -> None:
    # A row ingestion would never write, since the manifest's id rule
    # forbids it; the id is refused before it names a file. Called below
    # HTTP, because no URL can carry a slash into the id (above).
    db.add(Document(id="../outside", kind="pdf", title_en="Planted", checksum="0" * 64))
    await db.commit()

    with pytest.raises(DocumentNotFoundError):
        await find_document(db, "../outside")


# --- GET /documents/{id} ----------------------------------------------------


async def test_the_details_of_an_english_document_give_its_titles_and_page_labels(
    client: AsyncClient, english_report: str
) -> None:
    response = await client.get(details_of(english_report))

    assert response.status_code == 200
    details = response.json()
    assert details["id"] == ENGLISH_REPORT.id
    assert details["kind"] == "pdf"
    assert details["title_en"] == ENGLISH_REPORT_TITLE
    assert details["title_ar"] is None
    assert details["page_count"] == 5
    assert details["pages"] == [
        {"number": 1, "label": "i"},
        {"number": 2, "label": "ii"},
        {"number": 3, "label": "1"},
        {"number": 4, "label": "2"},
        {"number": 5, "label": "3"},
    ]


async def test_the_details_of_an_arabic_document_give_its_arabic_title_and_labels(
    client: AsyncClient, arabic_report: str
) -> None:
    response = await client.get(details_of(arabic_report))

    assert response.status_code == 200
    details = response.json()
    assert details["id"] == ARABIC_REPORT.id
    assert details["title_ar"] == ARABIC_REPORT_TITLE
    assert details["title_en"] is None
    assert details["page_count"] == 4
    # Page 1 defines no label; the rest are Arabic-Indic digits.
    assert [page["label"] for page in details["pages"]] == [None, *ARABIC_DIGITS_ONE_TO_THREE]


async def test_the_details_of_a_spreadsheet_give_no_pages(
    client: AsyncClient, db: AsyncSession
) -> None:
    spreadsheet = await register_spreadsheet(db)

    response = await client.get(details_of(spreadsheet))

    assert response.status_code == 200
    details = response.json()
    assert details["kind"] == "spreadsheet"
    assert details["title_en"] == "Example Budget 2022"
    assert details["page_count"] == 0
    assert details["pages"] == []


# --- both ---------------------------------------------------------------------


@pytest.mark.parametrize("route", [file_of, details_of])
async def test_an_unknown_id_is_not_found(
    client: AsyncClient, sources_dir: Path, english_report: str, route: Callable[[str], str]
) -> None:
    download(sources_dir, ENGLISH_REPORT_PDF, "no-such-document")

    response = await client.get(route("no-such-document"))

    assert response.status_code == 404


@pytest.mark.parametrize("route", [file_of, details_of])
async def test_a_document_with_failing_pages_is_not_found(
    client: AsyncClient, sources_dir: Path, broken_report: str, route: Callable[[str], str]
) -> None:
    # Its file is here and it is in the database, but it is not in the
    # corpus (ADR 8).
    download(sources_dir, BROKEN_REPORT_PDF, broken_report)

    response = await client.get(route(BROKEN_REPORT.id))

    assert response.status_code == 404
