"""
The nearest-neighbour index for multilingual-e5's embeddings, the second
embedding model (ADR 4). On a corpus large enough for Postgres to prefer
the index, without one e5's searches would be exact while BGE-M3's are
approximate, and the two would not be compared on equal terms.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0009"
down_revision: str | None = "0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "ix_embedding_vector_multilingual_e5_large",
        "embedding",
        ["vector"],
        postgresql_using="hnsw",
        postgresql_ops={"vector": "vector_cosine_ops"},
        postgresql_where=sa.text("model = 'intfloat/multilingual-e5-large'"),
    )


def downgrade() -> None:
    op.drop_index("ix_embedding_vector_multilingual_e5_large", table_name="embedding")
