"""
Arabic documents: a page's normalised text and extraction grade, a chunk's
language, and a search vector the chunk stage writes.

The search vector stops being a column Postgres computes under the English
configuration: the configurations are settings now, which a generated
column cannot read.

Rows already stored are filled in here, with the code's normalisation and
grading as they are now and the default configurations. A page's grade is
read from its text alone, since the PDF is not at hand, so a scanned page
grades as empty: re-extract a document to grade it fully. Chunks of a
document that now fails are deleted.

This revision imports that code from `app.ingestion` rather than keeping a
copy, so it does what the code does on the day it runs; if those functions
move, change the imports here too.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import TSVECTOR

from app.ingestion.grade import FAILING, grade_page
from app.ingestion.text import chunk_language, normalise, split_scripts

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_GRADES = "extraction_grade IN ('usable', 'empty', 'scanned', 'unexpected_script', 'reversed')"


def upgrade() -> None:
    connection = op.get_bind()

    op.add_column("page", sa.Column("normalised_text", sa.String()))
    op.add_column("page", sa.Column("extraction_grade", sa.String()))
    pages = connection.execute(sa.text("SELECT id, text FROM page")).all()
    for id_, text in pages:
        connection.execute(
            sa.text("UPDATE page SET normalised_text = :n, extraction_grade = :g WHERE id = :id"),
            {"n": normalise(text), "g": grade_page(text, 0.0).grade, "id": id_},
        )
    op.alter_column("page", "normalised_text", nullable=False)
    op.alter_column("page", "extraction_grade", nullable=False)
    op.create_check_constraint("page_extraction_grade_known", "page", _GRADES)

    connection.execute(
        sa.text(
            "DELETE FROM chunk USING page WHERE chunk.page_id = page.id AND page.document_id IN "
            "(SELECT document_id FROM page WHERE extraction_grade = ANY(:failing))"
        ),
        {"failing": sorted(FAILING)},
    )

    op.add_column("chunk", sa.Column("language", sa.String()))
    op.execute("ALTER TABLE chunk ALTER COLUMN search_vector DROP EXPRESSION")
    chunks = connection.execute(sa.text("SELECT id, text FROM chunk")).all()
    for id_, text in chunks:
        arabic, other = split_scripts(normalise(text))
        connection.execute(
            sa.text(
                "UPDATE chunk SET language = :language, search_vector = "
                "to_tsvector('arabic', :arabic) || to_tsvector('english', :other) WHERE id = :id"
            ),
            {"language": chunk_language(text), "arabic": arabic, "other": other, "id": id_},
        )
    op.alter_column("chunk", "language", nullable=False)
    op.create_check_constraint("chunk_language_known", "chunk", "language IN ('ar', 'en', 'mixed')")


def downgrade() -> None:
    op.drop_constraint("chunk_language_known", "chunk", type_="check")
    op.drop_column("chunk", "language")
    op.drop_index("ix_chunk_search_vector", table_name="chunk")
    op.drop_column("chunk", "search_vector")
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
    op.drop_constraint("page_extraction_grade_known", "page", type_="check")
    op.drop_column("page", "extraction_grade")
    op.drop_column("page", "normalised_text")
