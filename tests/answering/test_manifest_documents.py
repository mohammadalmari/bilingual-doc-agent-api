"""
A document of the sources manifest, asked about end to end: ingested from
the manifest by the real stages, then a question over HTTP with a scripted
chat model and a stand-in embedding model.
"""

import shutil
from pathlib import Path

import pytest
from httpx import AsyncClient
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.corpus import ingest_documents
from app.ingestion.manifest import load_manifest
from tests.answering.conftest import Say, ScriptedChatModel
from tests.helpers import ENGLISH_REPORT_PDF, FULL_TEXT, HashingEmbedder, ask, named
from tests.ingestion.sources import listed, write_manifest

pytestmark = pytest.mark.anyio


async def test_a_document_ingested_from_the_manifest_is_cited_by_its_manifest_id_and_titles(
    client: AsyncClient,
    db: AsyncSession,
    embedder: HashingEmbedder,
    chat_model: ScriptedChatModel,
    tmp_path: Path,
) -> None:
    document = listed(
        "water-report-2023",
        ENGLISH_REPORT_PDF,
        title_en="Water Authority Annual Report 2023",
        title_ar="التقرير السنوي لهيئة المياه ٢٠٢٣",
    )
    manifest = load_manifest(write_manifest(tmp_path, [document]))
    shutil.copy(ENGLISH_REPORT_PDF, tmp_path / "water-report-2023.pdf")
    await ingest_documents(
        db, manifest.document, tmp_path, embedder=embedder, configurations=FULL_TEXT
    )
    chat_model.script = [
        Say("The authority replaced 42 kilometres of pipeline.", citing=("42 kilometres",))
    ]

    events = await ask(client, "How much pipeline did the water authority replace?")

    [citation] = named(events, "citation")
    assert citation["document_id"] == "water-report-2023"
    assert citation["document_title"] == {
        "en": "Water Authority Annual Report 2023",
        "ar": "التقرير السنوي لهيئة المياه ٢٠٢٣",
    }
    assert citation["locator"]["page"] == 3
    [final] = named(events, "final")
    assert final["refusal"] is False
