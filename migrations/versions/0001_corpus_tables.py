"""
The corpus tables: document, page, chunk, embedding.

Needs the pgvector extension enabled in the database already
(``CREATE EXTENSION vector``); creating it takes rights a migration should
not assume.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector

revision: str = "0001"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "document",
        sa.Column("id", sa.String(), primary_key=True),
        sa.Column("title_en", sa.String()),
        sa.Column("title_ar", sa.String()),
        sa.Column("kind", sa.String(), nullable=False),
        sa.Column("publisher", sa.String()),
        sa.Column("publication_date", sa.Date()),
        sa.Column("origin_url", sa.String()),
        sa.Column("checksum", sa.String(), nullable=False),
        sa.CheckConstraint("kind IN ('pdf', 'spreadsheet')", name="document_kind_known"),
        sa.CheckConstraint(
            "title_en IS NOT NULL OR title_ar IS NOT NULL", name="document_has_a_title"
        ),
    )
    op.create_table(
        "page",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "document_id",
            sa.String(),
            sa.ForeignKey("document.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("number", sa.Integer(), nullable=False),
        sa.Column("label", sa.String()),
        sa.Column("text", sa.String(), nullable=False),
        sa.UniqueConstraint("document_id", "number", name="page_once_per_document"),
        sa.CheckConstraint("number >= 1", name="page_number_from_one"),
    )
    op.create_table(
        "chunk",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "page_id", sa.Integer(), sa.ForeignKey("page.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("start_offset", sa.Integer(), nullable=False),
        sa.Column("end_offset", sa.Integer(), nullable=False),
        sa.Column("text", sa.String(), nullable=False),
        sa.Column("heading", sa.String()),
        sa.CheckConstraint(
            "start_offset >= 0 AND end_offset > start_offset", name="chunk_offsets_in_order"
        ),
    )
    # For the cascade from page to chunk, and for re-chunking one document.
    op.create_index("ix_chunk_page_id", "chunk", ["page_id"])
    op.create_table(
        "embedding",
        sa.Column(
            "chunk_id",
            sa.Integer(),
            sa.ForeignKey("chunk.id", ondelete="CASCADE"),
            primary_key=True,
        ),
        sa.Column("model", sa.String(), primary_key=True),
        sa.Column("vector", Vector(1024), nullable=False),
    )
    # One approximate-nearest-neighbour index per embedding model (ADR 4):
    # vectors of different models are never compared, so each index holds one
    # model's rows only. Another model gets its own index in a new migration;
    # until then its searches scan.
    op.create_index(
        "ix_embedding_vector_bge_m3",
        "embedding",
        ["vector"],
        postgresql_using="hnsw",
        postgresql_ops={"vector": "vector_cosine_ops"},
        postgresql_where=sa.text("model = 'BAAI/bge-m3'"),
    )


def downgrade() -> None:
    op.drop_table("embedding")
    op.drop_table("chunk")
    op.drop_table("page")
    op.drop_table("document")
