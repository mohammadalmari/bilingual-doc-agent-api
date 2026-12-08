"""
The three ingestion stages, extract, chunk and embed, run on the English
and Arabic fixture PDFs. Each is called as the ingestion command calls it, against the
real database; only the embedding model is a stand-in.

What a chunk's boundaries are is not asserted, only what must hold wherever
they fall.
"""

import hashlib
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import override

import pymupdf
import pytest
from asyncer import asyncify
from sqlmodel import col, func, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.chunk import chunk, estimated_tokens
from app.ingestion.embed import embed
from app.ingestion.embedder import EmbeddingKind
from app.ingestion.extract import DocumentDetails, extract
from app.ingestion.models import Chunk, Document, Embedding, Page
from tests.helpers import (
    ARABIC_REPORT,
    ARABIC_REPORT_PDF,
    BROKEN_REPORT,
    BROKEN_REPORT_PDF,
    DIMENSIONS,
    ENGLISH_REPORT,
    ENGLISH_REPORT_PDF,
    ENGLISH_REPORT_TITLE,
    FULL_TEXT,
    HashingEmbedder,
    page_row,
)

pytestmark = pytest.mark.anyio

DETAILS = ENGLISH_REPORT
# The most tokens a chunk may be, as the chunk stage estimates them. Written
# out rather than imported: if the limit grew by accident, the tests should
# notice.
LONGEST_CHUNK = 400

# A second document from the same file, for the tests that work on one of two.
OTHER = DocumentDetails(id="another-report", title_ar="تقرير آخر")


async def _count(db: AsyncSession, table: type[Document | Page | Chunk | Embedding]) -> int:
    return (await db.exec(select(func.count()).select_from(table))).one()


async def _chunks_with_pages(db: AsyncSession, document_id: str) -> Sequence[tuple[Chunk, Page]]:
    return (
        await db.exec(
            select(Chunk, Page)
            .join(Page, col(Page.id) == col(Chunk.page_id))
            .where(Page.document_id == document_id)
            .order_by(col(Page.number), col(Chunk.start_offset))
        )
    ).all()


async def _chunk_ids(db: AsyncSession, document_id: str) -> set[int | None]:
    return {chunk_.id for chunk_, _ in await _chunks_with_pages(db, document_id)}


# --- extract ---


async def test_extract_stores_the_document_and_a_page_per_physical_page_with_its_label(
    db: AsyncSession,
) -> None:
    pages_read = (await extract(db, ENGLISH_REPORT_PDF, DETAILS)).pages

    document = await db.get_one(Document, DETAILS.id)
    pages = (await db.exec(select(Page).order_by(col(Page.number)))).all()
    assert pages_read == 5
    assert document.title_en == ENGLISH_REPORT_TITLE
    assert document.kind == "pdf"
    assert document.checksum == hashlib.sha256(ENGLISH_REPORT_PDF.read_bytes()).hexdigest()
    # The file numbers its front matter in roman numerals: the third sheet
    # of paper is the page the document calls "1".
    assert [(page.number, page.label) for page in pages] == [
        (1, "i"),
        (2, "ii"),
        (3, "1"),
        (4, "2"),
        (5, "3"),
    ]
    assert all(page.document_id == DETAILS.id for page in pages)


async def test_extract_puts_each_pages_own_text_on_that_page(db: AsyncSession) -> None:
    await extract(db, ENGLISH_REPORT_PDF, DETAILS)

    pages = (await db.exec(select(Page).order_by(col(Page.number)))).all()
    holding = [page.number for page in pages if "42 kilometres of pipeline" in page.text]
    assert holding == [3]
    # A paragraph runs over several lines in the file. That is layout: in the
    # text it is one line, and only paragraphs are set apart.
    paragraphs = [paragraph for page in pages for paragraph in page.text.split("\n\n")]
    assert max(len(paragraph) for paragraph in paragraphs) > 200
    assert not any("\n" in paragraph for paragraph in paragraphs)


async def test_extract_runs_neither_later_stage(db: AsyncSession) -> None:
    await extract(db, ENGLISH_REPORT_PDF, DETAILS)

    assert await _count(db, Chunk) == 0
    assert await _count(db, Embedding) == 0


async def test_extracting_again_keeps_the_document_and_replaces_what_was_read_from_it(
    db: AsyncSession, english_report: str
) -> None:
    renamed = DocumentDetails(id=english_report, title_en="Annual Report 2023", publisher="EWA")

    await extract(db, ENGLISH_REPORT_PDF, renamed)

    document = await db.get_one(Document, english_report)
    assert await _count(db, Document) == 1
    assert (document.title_en, document.publisher) == ("Annual Report 2023", "EWA")
    assert await _count(db, Page) == 5
    # Chunks and embeddings belonged to the pages that were replaced.
    assert await _count(db, Chunk) == 0
    assert await _count(db, Embedding) == 0


async def test_a_document_with_no_title_in_either_language_is_refused(db: AsyncSession) -> None:
    with pytest.raises(ValueError, match="title"):
        await extract(db, ENGLISH_REPORT_PDF, DocumentDetails(id="untitled"))

    assert await _count(db, Document) == 0


async def test_a_file_that_is_not_a_pdf_is_refused_and_nothing_is_stored(
    db: AsyncSession, tmp_path: Path
) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("Plain text, which the PDF library would also open if asked to.")

    with pytest.raises(pymupdf.FileDataError):
        await extract(db, notes, DETAILS)

    await db.rollback()
    assert await _count(db, Document) == 0


# --- chunk ---


async def test_every_chunk_is_the_run_of_its_one_page_that_its_offsets_name(
    db: AsyncSession,
) -> None:
    await extract(db, ENGLISH_REPORT_PDF, DETAILS)

    made = (await chunk(db, configurations=FULL_TEXT)).chunks

    chunks = await _chunks_with_pages(db, DETAILS.id)
    assert made == len(chunks) > 0
    for chunk_, page in chunks:
        assert page.text[chunk_.start_offset : chunk_.end_offset] == chunk_.text
    # Every page of the report has text, so every page has a chunk.
    assert {page.number for _, page in chunks} == {1, 2, 3, 4, 5}


async def test_chunks_are_whole_paragraphs_and_no_longer_than_the_limit(db: AsyncSession) -> None:
    await extract(db, ENGLISH_REPORT_PDF, DETAILS)

    await chunk(db, configurations=FULL_TEXT)

    chunks = await _chunks_with_pages(db, DETAILS.id)
    for chunk_, page in chunks:
        assert estimated_tokens(chunk_.text) <= LONGEST_CHUNK
        assert set(chunk_.text.split("\n\n")) <= set(page.text.split("\n\n"))
    # The fourth page is longer than one chunk may be, so it is cut, and no
    # paragraph of it is lost or repeated.
    fourth = [chunk_ for chunk_, page in chunks if page.number == 4]
    fourth_page = next(page for _, page in chunks if page.number == 4)
    assert len(fourth) > 1
    assert "\n\n".join(chunk_.text for chunk_ in fourth) == fourth_page.text


async def test_a_chunk_carries_a_search_vector_of_its_english_words_under_the_english_configuration(
    db: AsyncSession,
) -> None:
    await extract(db, ENGLISH_REPORT_PDF, DETAILS)

    await chunk(db, configurations=FULL_TEXT)

    # "kilometre" is not in the report; "kilometres" is, on the third page.
    # Only a vector made with English stemming holds the two as one term.
    matches = col(Chunk.search_vector).bool_op("@@")(func.to_tsquery("english", "kilometre"))
    pages = (
        await db.exec(
            select(Page.number).join(Chunk, col(Chunk.page_id) == col(Page.id)).where(matches)
        )
    ).all()
    assert pages == [3]


async def test_a_chunk_carries_the_heading_it_stands_under(db: AsyncSession) -> None:
    await extract(db, ENGLISH_REPORT_PDF, DETAILS)

    await chunk(db, configurations=FULL_TEXT)

    chunks = await _chunks_with_pages(db, DETAILS.id)
    headings = {chunk_.heading for chunk_, page in chunks if page.number == 4}
    # Both halves of the page, though the heading's own text is in the first.
    assert headings == {"Customers and service"}


async def test_a_heading_at_the_foot_of_a_page_is_carried_to_the_next_pages_chunks(
    db: AsyncSession,
) -> None:
    # Rows put in directly: the fixture PDF has no page that ends in a heading.
    db.add(Document(id="two-pages", title_ar="تقرير", kind="pdf", checksum="0" * 64))
    await db.flush()
    first = "\n\n".join(["انخفض التسرب.", "صيانة الشبكة"])
    db.add(page_row(document_id="two-pages", number=1, text=first))
    db.add(page_row(document_id="two-pages", number=2, text="استبدلت الهيئة الأنابيب القديمة."))
    await db.commit()

    await chunk(db, configurations=FULL_TEXT)

    chunks = await _chunks_with_pages(db, "two-pages")
    assert [chunk_.heading for chunk_, page in chunks if page.number == 2] == ["صيانة الشبكة"]


async def test_chunking_again_needs_no_pdf_and_replaces_the_chunks_and_their_embeddings(
    db: AsyncSession, embedder: HashingEmbedder, tmp_path: Path
) -> None:
    copy = Path(shutil.copy(ENGLISH_REPORT_PDF, tmp_path))
    await extract(db, copy, DETAILS)
    first = (await chunk(db, configurations=FULL_TEXT)).chunks
    await embed(db, embedder)
    before = await _chunk_ids(db, DETAILS.id)
    await asyncify(copy.unlink)()

    again = (await chunk(db, configurations=FULL_TEXT)).chunks

    assert again == first
    assert before.isdisjoint(await _chunk_ids(db, DETAILS.id))
    assert await _count(db, Page) == 5
    assert await _count(db, Embedding) == 0


async def test_chunking_one_document_leaves_the_others_chunks_alone(db: AsyncSession) -> None:
    await extract(db, ENGLISH_REPORT_PDF, DETAILS)
    await extract(db, ENGLISH_REPORT_PDF, OTHER)
    await chunk(db, configurations=FULL_TEXT)
    others_before = await _chunk_ids(db, OTHER.id)
    ours_before = await _chunk_ids(db, DETAILS.id)

    made = (await chunk(db, DETAILS.id, configurations=FULL_TEXT)).chunks

    assert made == len(ours_before)
    assert await _chunk_ids(db, OTHER.id) == others_before
    assert ours_before.isdisjoint(await _chunk_ids(db, DETAILS.id))


# --- embed ---


async def test_embed_stores_one_vector_per_chunk_under_the_models_name(
    db: AsyncSession, embedder: HashingEmbedder
) -> None:
    await extract(db, ENGLISH_REPORT_PDF, DETAILS)
    chunks = (await chunk(db, configurations=FULL_TEXT)).chunks

    made = await embed(db, embedder)

    embeddings = (await db.exec(select(Embedding))).all()
    assert made == chunks == len(embeddings)
    assert {embedding.chunk_id for embedding in embeddings} == await _chunk_ids(db, DETAILS.id)
    assert {embedding.model for embedding in embeddings} == {embedder.model}
    assert {len(embedding.vector) for embedding in embeddings} == {DIMENSIONS}


async def test_embedding_again_does_not_call_the_model_or_touch_the_chunks(
    db: AsyncSession, embedder: HashingEmbedder, english_report: str
) -> None:
    chunks = await _chunk_ids(db, english_report)
    calls = embedder.calls

    made = await embed(db, embedder)

    assert made == 0
    assert embedder.calls == calls
    assert await _chunk_ids(db, english_report) == chunks


async def test_embed_fills_in_only_the_chunks_that_have_no_embedding(
    db: AsyncSession, embedder: HashingEmbedder, english_report: str
) -> None:
    lost = (await db.exec(select(Embedding))).first()
    await db.delete(lost)
    await db.commit()

    made = await embed(db, embedder)

    assert made == 1
    assert await _count(db, Embedding) == await _count(db, Chunk)


async def test_another_models_embeddings_are_stored_beside_the_firsts(
    db: AsyncSession, english_report: str
) -> None:
    """ADR 4: comparing two embedding models must not mean ingesting twice."""
    chunks = await _count(db, Chunk)
    second = HashingEmbedder(model="test/second-embedder")

    made = await embed(db, second)

    models = (await db.exec(select(Embedding.model))).all()
    assert made == chunks
    assert sorted(models) == sorted(["test/hashing-embedder", "test/second-embedder"] * chunks)


async def test_embedding_one_document_leaves_the_others_without(
    db: AsyncSession, embedder: HashingEmbedder
) -> None:
    await extract(db, ENGLISH_REPORT_PDF, DETAILS)
    await extract(db, ENGLISH_REPORT_PDF, OTHER)
    await chunk(db, configurations=FULL_TEXT)

    made = await embed(db, embedder, OTHER.id)

    embedded = set((await db.exec(select(Embedding.chunk_id))).all())
    assert made == len(embedded) > 0
    assert embedded == await _chunk_ids(db, OTHER.id)


async def test_the_model_is_given_the_documents_titles_and_the_heading_with_the_text(
    db: AsyncSession,
) -> None:
    class Recording(HashingEmbedder):
        def __init__(self) -> None:
            super().__init__()
            self.given: list[str] = []

        @override
        def embed(self, texts: Sequence[str], *, kind: EmbeddingKind) -> list[list[float]]:
            self.given.extend(texts)
            return super().embed(texts, kind=kind)

    both = DocumentDetails(id="both", title_en="Annual Report", title_ar="التقرير السنوي")
    await extract(db, ENGLISH_REPORT_PDF, both)
    await chunk(db, configurations=FULL_TEXT)
    recording = Recording()

    await embed(db, recording)

    finances = next(text for text in recording.given if "58.3 million dinars" in text)
    assert finances.split("\n")[:3] == ["Annual Report", "التقرير السنوي", "Finances"]
    # For a model with prefixes, a chunk is a passage, not a query.
    assert set(recording.kinds) == {"passage"}


async def test_chunks_are_given_to_the_model_in_batches(
    db: AsyncSession, embedder: HashingEmbedder, monkeypatch: pytest.MonkeyPatch
) -> None:
    await extract(db, ENGLISH_REPORT_PDF, DETAILS)
    chunks = (await chunk(db, configurations=FULL_TEXT)).chunks
    # A patch, to make a batch smaller than the fixture: the real size
    # would need a document of more than thirty chunks.
    monkeypatch.setattr("app.ingestion.embed.BATCH_SIZE", chunks - 1)

    made = await embed(db, embedder)

    assert made == chunks == await _count(db, Embedding)
    assert embedder.calls == 2


async def test_a_model_whose_vectors_are_another_size_is_refused(db: AsyncSession) -> None:
    class Small(HashingEmbedder):
        @override
        def embed(self, texts: Sequence[str], *, kind: EmbeddingKind) -> list[list[float]]:
            return [[0.6, 0.8, 0.0] for _ in texts]

    await extract(db, ENGLISH_REPORT_PDF, DETAILS)
    await chunk(db, configurations=FULL_TEXT)

    with pytest.raises(ValueError, match="3-dimensional"):
        await embed(db, Small(model="test/small"))

    await db.rollback()
    assert await _count(db, Embedding) == 0


# --- Arabic documents ---


async def test_extract_stores_arabic_text_as_letters_after_nfkc_not_presentation_forms(
    db: AsyncSession,
) -> None:
    """The fixture's letters read back as presentation forms (U+FB50 to U+FEFF)."""
    report = await extract(db, ARABIC_REPORT_PDF, ARABIC_REPORT)

    pages = (await db.exec(select(Page).order_by(col(Page.number)))).all()
    assert report.pages == 4
    assert not report.excluded
    assert not any(0xFB50 <= ord(character) <= 0xFEFF for page in pages for character in page.text)
    assert "حافلة كهربائية" in pages[1].text
    # Labels in Arabic-Indic digits are kept as the document prints them.
    assert [page.label for page in pages] == [None, "\u0661", "\u0662", "\u0663"]


async def test_each_page_keeps_its_raw_text_beside_a_normalised_copy(db: AsyncSession) -> None:
    await extract(db, ARABIC_REPORT_PDF, ARABIC_REPORT)

    pages = (await db.exec(select(Page).order_by(col(Page.number)))).all()
    safety = pages[2]
    # The raw text keeps the shadda and the Arabic-Indic digits; the copy
    # has neither, and its alef maqsura is a ya.
    assert "وتلقّى" in safety.text
    assert "\u0661\u0662\u0667" in safety.text
    assert "وتلقي" in safety.normalised_text
    assert "127" in safety.normalised_text
    # Alef with hamza below, as the second page spells "administration".
    assert "إدارة" in pages[1].text
    assert "ادارة" in pages[1].normalised_text
    assert all(page.extraction_grade == "usable" for page in pages)


async def test_a_document_with_failing_pages_is_stored_graded_and_reported_with_why(
    db: AsyncSession,
) -> None:
    report = await extract(db, BROKEN_REPORT_PDF, BROKEN_REPORT)

    pages = (await db.exec(select(Page).order_by(col(Page.number)))).all()
    assert [page.extraction_grade for page in pages] == [
        "usable",
        "unexpected_script",
        "reversed",
        "scanned",
    ]
    assert report.excluded
    assert [(page.number, page.grade.grade) for page in report.failing] == [
        (2, "unexpected_script"),
        (3, "reversed"),
        (4, "scanned"),
    ]
    line = report.describe()
    assert BROKEN_REPORT.id in line
    assert "excluded" in line
    assert all(f"page {number}" in line for number in (2, 3, 4))


async def test_a_document_with_a_failing_page_gets_no_chunks_and_the_stage_says_so(
    db: AsyncSession,
) -> None:
    await extract(db, BROKEN_REPORT_PDF, BROKEN_REPORT)
    await extract(db, ARABIC_REPORT_PDF, ARABIC_REPORT)

    report = await chunk(db, configurations=FULL_TEXT)

    # Not even its good first page is searchable.
    assert await _chunks_with_pages(db, BROKEN_REPORT.id) == []
    assert len(await _chunks_with_pages(db, ARABIC_REPORT.id)) == report.chunks > 0
    assert report.excluded == {
        BROKEN_REPORT.id: [(2, "unexpected_script"), (3, "reversed"), (4, "scanned")]
    }
    assert BROKEN_REPORT.id in report.describe()


async def test_chunks_are_tagged_arabic_english_or_mixed(db: AsyncSession) -> None:
    await extract(db, ARABIC_REPORT_PDF, ARABIC_REPORT)
    await extract(db, ENGLISH_REPORT_PDF, DETAILS)
    db.add(Document(id="both", title_en="Both", kind="pdf", checksum="0" * 64))
    await db.flush()
    db.add(
        page_row(
            document_id="both",
            number=1,
            text="بلغت الإيرادات 58.3 مليون دينار. Revenue was 58.3 million dinars.",
        )
    )
    await db.commit()

    await chunk(db, configurations=FULL_TEXT)

    languages = {
        document_id: {chunk_.language for chunk_, _ in await _chunks_with_pages(db, document_id)}
        for document_id in (ARABIC_REPORT.id, DETAILS.id, "both")
    }
    assert languages == {ARABIC_REPORT.id: {"ar"}, DETAILS.id: {"en"}, "both": {"mixed"}}


async def test_an_arabic_chunk_is_indexed_under_the_arabic_configuration_from_its_normalised_text(
    db: AsyncSession,
) -> None:
    """
    "سائق" (a driver) is not in the report; "السائقين" (the drivers) is, on
    the third page. Only Arabic stemming holds them as one term.
    """
    await extract(db, ARABIC_REPORT_PDF, ARABIC_REPORT)

    await chunk(db, configurations=FULL_TEXT)

    matches = col(Chunk.search_vector).bool_op("@@")(func.plainto_tsquery("arabic", "سائق"))
    pages = (
        await db.exec(
            select(Page.number).join(Chunk, col(Chunk.page_id) == col(Page.id)).where(matches)
        )
    ).all()
    assert pages == [3]
