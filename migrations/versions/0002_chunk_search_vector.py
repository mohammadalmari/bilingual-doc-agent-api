"""
A full-text search vector on every chunk.

Postgres computes it from the chunk's text, under the English configuration,
so the chunks already stored get theirs when this runs: nothing has to be
ingested again.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import TSVECTOR

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "chunk",
        sa.Column(
            "search_vector",
            TSVECTOR(),
            sa.Computed("to_tsvector('english', text)", persisted=True),
            nullable=False,
        ),
    )
    op.create_index("ix_chunk_search_vector", "chunk", ["search_vector"], postgresql_using="gin")


def downgrade() -> None:
    op.drop_index("ix_chunk_search_vector", table_name="chunk")
    op.drop_column("chunk", "search_vector")
