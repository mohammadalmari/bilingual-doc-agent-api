"""
The retrieval function: a question in, the passages nearest to it out.

This is the only path from a question to chunks. Everything that answers
goes through it, so a filter added here (a document, a date range) holds
everywhere.

Vector search only, for now: the question is embedded with the same model
as the chunks and compared by cosine distance.
"""

from dataclasses import dataclass

from asyncer import asyncify
from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, text
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.embedder import Embedder
from app.ingestion.models import EMBEDDING_DIMENSIONS

# How many passages a question gets. Also what bounds the prompt's size.
PASSAGE_LIMIT = 8

# Ordered by the distance operator itself, with the model as a plain equality,
# which is the shape the per-model index (see the migrations) can serve.
_NEAREST = text(
    """
    SELECT chunk.id, chunk.text, document.id, document.title_en, document.title_ar,
           page.number, page.label,
           1 - (embedding.vector <=> CAST(:question AS vector)) AS score
    FROM embedding
    JOIN chunk ON chunk.id = embedding.chunk_id
    JOIN page ON page.id = chunk.page_id
    JOIN document ON document.id = page.document_id
    WHERE embedding.model = :model
    ORDER BY embedding.vector <=> CAST(:question AS vector)
    LIMIT :limit
    """
).bindparams(bindparam("question", type_=Vector(EMBEDDING_DIMENSIONS)))


@dataclass(frozen=True)
class Passage:
    """A chunk as found for one question, with where it is from."""

    chunk_id: int
    text: str
    document_id: str
    title_en: str | None
    title_ar: str | None
    # The physical page, from 1, and what the document calls it.
    page_number: int
    page_label: str | None
    # Cosine similarity to the question: 1 is the same direction.
    score: float


async def retrieve(
    session: AsyncSession, embedder: Embedder, question: str, *, limit: int = PASSAGE_LIMIT
) -> list[Passage]:
    """The `limit` passages nearest to the question, nearest first."""
    # The model blocks for as long as it computes.
    [vector] = await asyncify(embedder.embed)([question])
    rows = await (await session.connection()).execute(
        _NEAREST, {"question": vector, "model": embedder.model, "limit": limit}
    )
    return [
        Passage(
            chunk_id=row[0],
            text=row[1],
            document_id=row[2],
            title_en=row[3],
            title_ar=row[4],
            page_number=row[5],
            page_label=row[6],
            score=float(row[7]),
        )
        for row in rows
    ]
