"""
The ingestion command, `python -m app.ingestion`: each stage run on its own
with the arguments a person would type, against the real database. The
embedding model is a stand-in.

The command starts its own event loop, as it does from a shell, so the tests
call it from a worker thread.
"""

from datetime import date

import pytest
from asyncer import asyncify
from sqlmodel import col, func, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.core.settings import Settings
from app.ingestion.__main__ import main
from app.ingestion.chunk import search_vector
from app.ingestion.models import Chunk, Document, Embedding, Page
from app.ingestion.text import FullTextConfigurations
from tests.helpers import BROKEN_REPORT_PDF, ENGLISH_REPORT_PDF, HashingEmbedder

pytestmark = pytest.mark.anyio

EXTRACT = ["extract", str(ENGLISH_REPORT_PDF), "--id", "water-2023"]


async def _run(arguments: list[str], settings: Settings, embedder: HashingEmbedder) -> None:
    await asyncify(main)(arguments, settings=settings, embedder=embedder)


async def _count(db: AsyncSession, table: type[Page | Chunk | Embedding]) -> int:
    return (await db.exec(select(func.count()).select_from(table))).one()


async def test_each_stage_is_its_own_command_and_says_what_it_did(
    db: AsyncSession,
    settings: Settings,
    embedder: HashingEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    await _run([*EXTRACT, "--title-en", "Water Report 2023"], settings, embedder)
    after_extract = (await _count(db, Page), await _count(db, Chunk), await _count(db, Embedding))
    await _run(["chunk"], settings, embedder)
    after_chunk = (await _count(db, Page), await _count(db, Chunk), await _count(db, Embedding))
    await _run(["embed"], settings, embedder)
    after_embed = (await _count(db, Page), await _count(db, Chunk), await _count(db, Embedding))

    chunks = after_chunk[1]
    assert after_extract == (5, 0, 0)
    assert after_chunk == (5, chunks, 0)
    assert after_embed == (5, chunks, chunks)
    assert chunks > 0
    assert capsys.readouterr().out.splitlines() == [
        "water-2023: 5 pages",
        f"{chunks} chunks",
        f"{chunks} embeddings",
    ]


async def test_extract_stores_what_the_arguments_say_about_the_document(
    db: AsyncSession, settings: Settings, embedder: HashingEmbedder
) -> None:
    arguments = [
        *EXTRACT,
        "--title-ar",
        "تقرير المياه ٢٠٢٣",
        "--publisher",
        "Example Water Authority",
        "--publication-date",
        "2024-03-01",
        "--origin-url",
        "https://water.example.org/report-2023.pdf",
    ]

    await _run(arguments, settings, embedder)

    document = await db.get_one(Document, "water-2023")
    assert document.title_ar == "تقرير المياه ٢٠٢٣"
    assert document.title_en is None
    assert document.publisher == "Example Water Authority"
    assert document.publication_date == date(2024, 3, 1)
    assert document.origin_url == "https://water.example.org/report-2023.pdf"


async def test_chunk_and_embed_can_be_told_to_work_on_one_document(
    db: AsyncSession,
    settings: Settings,
    embedder: HashingEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    await _run([*EXTRACT, "--title-en", "Water Report 2023"], settings, embedder)

    await _run(["chunk", "--document", "some-other-document"], settings, embedder)
    await _run(["chunk", "--document", "water-2023"], settings, embedder)
    await _run(["embed", "--document", "some-other-document"], settings, embedder)

    chunks = await _count(db, Chunk)
    assert chunks > 0
    assert await _count(db, Embedding) == 0
    assert capsys.readouterr().out.splitlines()[1:] == [
        "0 chunks",
        f"{chunks} chunks",
        "0 embeddings",
    ]


@pytest.mark.parametrize(
    "arguments",
    [
        EXTRACT,  # no title in either language
        ["extract", str(ENGLISH_REPORT_PDF), "--title-en", "Water Report 2023"],  # no id
        [*EXTRACT, "--title-en", "Water Report", "--publication-date", "March 2024"],  # not a date
        ["publish"],  # not a stage
        [],
    ],
)
async def test_arguments_that_make_no_sense_end_the_command_with_usage_and_store_nothing(
    db: AsyncSession,
    settings: Settings,
    embedder: HashingEmbedder,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    with pytest.raises(SystemExit) as exit_:
        await _run(arguments, settings, embedder)

    assert exit_.value.code == 2
    assert "usage:" in capsys.readouterr().err
    assert await _count(db, Page) == 0


async def test_extract_and_chunk_report_a_document_left_out_of_the_corpus_and_why(
    db: AsyncSession,
    settings: Settings,
    embedder: HashingEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    broken = ["extract", str(BROKEN_REPORT_PDF), "--id", "port-2021", "--title-ar", "الميناء"]

    await _run(broken, settings, embedder)
    await _run(["chunk"], settings, embedder)

    extracted, *chunked = capsys.readouterr().out.splitlines()
    assert extracted.startswith("port-2021: 4 pages, excluded from the corpus:")
    for reason in ("page 2 is unexpected script", "page 3 is reversed", "page 4 is scanned"):
        assert reason in extracted
    assert chunked == [
        "0 chunks",
        "port-2021: excluded from the corpus "
        "(page 2 unexpected script, page 3 reversed, page 4 scanned)",
    ]
    assert await _count(db, Chunk) == 0


async def test_chunk_indexes_under_the_configurations_the_settings_name(
    db: AsyncSession, settings: Settings, embedder: HashingEmbedder
) -> None:
    """A name Postgres does not know fails the stage: the setting reached it."""
    unknown = settings.model_copy(update={"full_text_configuration_english": "no_such_one"})
    await _run([*EXTRACT, "--title-en", "Water Report 2023"], settings, embedder)

    with pytest.raises(Exception, match="no_such_one"):
        await _run(["chunk"], unknown, embedder)

    assert await _count(db, Chunk) == 0


async def test_index_parses_the_chunks_again_and_keeps_them_and_their_embeddings(
    db: AsyncSession,
    settings: Settings,
    embedder: HashingEmbedder,
    capsys: pytest.CaptureFixture[str],
) -> None:
    simple = settings.model_copy(
        update={
            "full_text_configuration_arabic": "simple",
            "full_text_configuration_english": "simple",
        }
    )
    await _run([*EXTRACT, "--title-en", "Water Report 2023"], settings, embedder)
    await _run(["chunk"], settings, embedder)
    await _run(["embed"], settings, embedder)
    before = {chunk.id: chunk.text for chunk in (await db.exec(select(Chunk))).all()}
    embeddings = await _count(db, Embedding)
    capsys.readouterr()

    await _run(["index", "--document", "some-other-document"], simple, embedder)
    await _run(["index"], simple, embedder)

    db.expire_all()
    after = {chunk.id: chunk.text for chunk in (await db.exec(select(Chunk))).all()}
    assert after == before
    assert await _count(db, Embedding) == embeddings
    under_simple = FullTextConfigurations(arabic="simple", english="simple")
    for chunk_id, text in after.items():
        same = await db.exec(
            select(col(Chunk.search_vector) == search_vector(text, under_simple)).where(
                col(Chunk.id) == chunk_id
            )
        )
        assert same.one() is True
    assert capsys.readouterr().out.splitlines() == [
        "0 chunks indexed under simple (Arabic) and simple (other words)",
        f"{len(after)} chunks indexed under simple (Arabic) and simple (other words)",
    ]
