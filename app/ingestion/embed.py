"""
Stage three: embed the chunks that have no embedding under the model in use.

Embeddings are keyed by chunk and model (ADR 4), so running the stage with
another model adds rows beside the existing ones, and running it again with
the same model only fills in what is missing. Chunks and pages are not
touched.
"""

from asyncer import asyncify
from sqlmodel import and_, col, func, select
from sqlmodel.ext.asyncio.session import AsyncSession

from app.ingestion.embedder import Embedder
from app.ingestion.models import (
    EMBEDDING_DIMENSIONS,
    Chunk,
    Document,
    Embedding,
    Page,
    Sheet,
)

# How many chunks go to the model at once, and into one commit.
BATCH_SIZE = 32


def describe_embedded(count: int, embedder: Embedder) -> str:
    """How many embeddings were made, and on what, for the person running the stage."""
    device = embedder.device
    return f"{count} embeddings" + ("" if device is None else f", on {device}")


def embedding_input(document: Document, chunk: Chunk) -> str:
    """
    What the model is given for a chunk: the document's titles and the
    nearest heading, then the text. A chunk on its own often does not say
    which report or which section it is from.
    """
    parts = (document.title_en, document.title_ar, chunk.heading, chunk.text)
    return "\n".join(part for part in parts if part)


async def embed(session: AsyncSession, embedder: Embedder, document_id: str | None = None) -> int:
    """
    Embed what is missing for one document, or for every document, committing
    batch by batch. Returns how many embeddings were made.
    """
    statement = (
        select(Chunk, Document)
        # A chunk is on a page or on a sheet, never both.
        .outerjoin(Page, col(Page.id) == col(Chunk.page_id))
        .outerjoin(Sheet, col(Sheet.id) == col(Chunk.sheet_id))
        .join(Document, col(Document.id) == func.coalesce(Page.document_id, Sheet.document_id))
        .outerjoin(
            Embedding,
            and_(
                col(Embedding.chunk_id) == col(Chunk.id),
                col(Embedding.model) == embedder.model,
            ),
        )
        .where(col(Embedding.chunk_id).is_(None))
        .order_by(col(Chunk.id))
    )
    if document_id is not None:
        statement = statement.where(Document.id == document_id)
    missing = (await session.exec(statement)).all()

    for start in range(0, len(missing), BATCH_SIZE):
        batch = missing[start : start + BATCH_SIZE]
        inputs = [embedding_input(document, chunk) for chunk, document in batch]
        # The model blocks for as long as it computes.
        vectors = await asyncify(embedder.embed)(inputs, kind="passage")
        for (chunk, _), vector in zip(batch, vectors, strict=True):
            if len(vector) != EMBEDDING_DIMENSIONS:
                raise ValueError(
                    f"{embedder.model} gives {len(vector)}-dimensional vectors; the "
                    f"embedding table holds {EMBEDDING_DIMENSIONS}"
                )
            if chunk.id is None:  # pragma: no cover - a stored chunk has an id
                continue
            session.add(Embedding(chunk_id=chunk.id, model=embedder.model, vector=vector))
        await session.commit()
    return len(missing)
