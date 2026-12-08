"""
PDF tables: an extracted table can be on a PDF page instead of a sheet, and
a page's chunk can be one of its tables' (ADR 3).

A page can hold several tables, so a page's table also has its place among
them.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0005"
down_revision: str | None = "0004"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column("extracted_table", "sheet_id", nullable=True)
    op.add_column(
        "extracted_table",
        sa.Column("page_id", sa.Integer(), sa.ForeignKey("page.id", ondelete="CASCADE")),
    )
    op.add_column("extracted_table", sa.Column("page_position", sa.Integer()))
    op.create_unique_constraint(
        "table_once_per_page_position", "extracted_table", ["page_id", "page_position"]
    )
    op.create_check_constraint(
        "table_on_a_sheet_or_a_page",
        "extracted_table",
        "num_nonnulls(sheet_id, page_id) = 1 AND (page_id IS NULL) = (page_position IS NULL)",
    )
    op.drop_constraint("chunk_on_a_page_or_a_sheet", "chunk", type_="check")
    op.create_check_constraint(
        "chunk_on_a_page_or_a_sheet",
        "chunk",
        "num_nonnulls(page_id, sheet_id) = 1 AND (sheet_id IS NULL OR table_id IS NOT NULL)",
    )


def downgrade() -> None:
    # Tables on pages, and their chunks, could not stay. Their tables in the
    # extracted schema are left; extracting the document again drops them.
    op.execute("DELETE FROM chunk WHERE page_id IS NOT NULL AND table_id IS NOT NULL")
    op.execute("DELETE FROM extracted_table WHERE page_id IS NOT NULL")
    op.drop_constraint("chunk_on_a_page_or_a_sheet", "chunk", type_="check")
    op.create_check_constraint(
        "chunk_on_a_page_or_a_sheet",
        "chunk",
        "num_nonnulls(page_id, sheet_id) = 1 AND (sheet_id IS NULL) = (table_id IS NULL)",
    )
    op.drop_constraint("table_on_a_sheet_or_a_page", "extracted_table", type_="check")
    op.drop_constraint("table_once_per_page_position", "extracted_table", type_="unique")
    op.drop_column("extracted_table", "page_position")
    op.drop_column("extracted_table", "page_id")
    op.alter_column("extracted_table", "sheet_id", nullable=False)
