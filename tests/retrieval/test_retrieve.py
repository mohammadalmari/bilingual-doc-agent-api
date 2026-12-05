"""
The retrieval function, called as the answering function calls it, on the
ingested English fixture PDF with the stand-in embedding model.

Scores and the order beyond the nearest passage are not asserted: they
change under tuning, and the eval harness measures them.
"""

import pytest
from sqlmodel.ext.asyncio.session import AsyncSession

from app.retrieval.service import retrieve
from tests.helpers import ENGLISH_REPORT_TITLE, HashingEmbedder

pytestmark = pytest.mark.anyio


async def test_the_nearest_passage_is_the_one_about_the_question_with_where_it_is_from(
    db: AsyncSession, embedder: HashingEmbedder, english_report: str
) -> None:
    passages = await retrieve(db, embedder, "kilometres of pipeline replaced")

    nearest = passages[0]
    assert "42 kilometres of pipeline" in nearest.text
    assert nearest.document_id == english_report
    assert (nearest.title_en, nearest.title_ar) == (ENGLISH_REPORT_TITLE, None)
    # The third sheet of the file, which the document numbers "1".
    assert (nearest.page_number, nearest.page_label) == (3, "1")


async def test_no_more_passages_come_back_than_asked_for(
    db: AsyncSession, embedder: HashingEmbedder, english_report: str
) -> None:
    passages = await retrieve(db, embedder, "revenue in million dinars", limit=2)

    assert len(passages) == 2
    assert len({passage.chunk_id for passage in passages}) == 2


async def test_only_embeddings_from_the_questions_own_model_are_searched(
    db: AsyncSession, english_report: str
) -> None:
    """Vectors from two models are not comparable, whatever their distance says."""
    another = HashingEmbedder(model="test/model-nothing-was-embedded-with")

    passages = await retrieve(db, another, "kilometres of pipeline replaced")

    assert passages == []


async def test_an_empty_corpus_has_no_passages(db: AsyncSession, embedder: HashingEmbedder) -> None:
    assert await retrieve(db, embedder, "kilometres of pipeline replaced") == []
