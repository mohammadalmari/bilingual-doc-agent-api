"""
Spreadsheet tables: sheets, the table catalogue, chunks on a sheet, and the
`extracted` schema with the role that queries it (ADR 3).

The role, `table_reader`, belongs to the whole server, not to one database,
so it is made only when it does not exist, and never dropped. Making it
takes the CREATEROLE right; where the migrations run without it (compose's
`app`), the server's superuser makes it first and grants it to that user
(`compose/initdb/01-app-role.sh`). The user that runs the migrations must
be able to `SET ROLE table_reader`, which is how `query_table` takes on its
rights: a superuser can, and so can a user it was granted to.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

# Written out rather than imported: a migration does what it did on the day
# it was written.
_SCHEMA = "extracted"
_ROLE = "table_reader"


def upgrade() -> None:
    op.create_table(
        "sheet",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "document_id",
            sa.String(),
            sa.ForeignKey("document.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("name", sa.String(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.UniqueConstraint("document_id", "position", name="sheet_once_per_document"),
        sa.UniqueConstraint("document_id", "name", name="sheet_name_once_per_document"),
        sa.CheckConstraint("position >= 1", name="sheet_position_from_one"),
    )
    op.create_table(
        "extracted_table",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column(
            "document_id",
            sa.String(),
            sa.ForeignKey("document.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column(
            "sheet_id",
            sa.Integer(),
            sa.ForeignKey("sheet.id", ondelete="CASCADE"),
            nullable=False,
            unique=True,
        ),
        sa.Column("name", sa.String(), nullable=False, unique=True),
        sa.Column("columns", JSONB(), nullable=False),
        sa.Column("first_row", sa.Integer(), nullable=False),
        sa.Column("last_row", sa.Integer(), nullable=False),
        sa.Column("row_count", sa.Integer(), nullable=False),
        sa.Column("description", sa.String(), nullable=False),
        sa.CheckConstraint("first_row >= 1 AND last_row >= first_row", name="table_rows_in_order"),
    )
    op.create_index("ix_extracted_table_document_id", "extracted_table", ["document_id"])

    op.alter_column("chunk", "page_id", nullable=True)
    op.add_column(
        "chunk",
        sa.Column("sheet_id", sa.Integer(), sa.ForeignKey("sheet.id", ondelete="CASCADE")),
    )
    op.add_column(
        "chunk",
        sa.Column(
            "table_id", sa.Integer(), sa.ForeignKey("extracted_table.id", ondelete="CASCADE")
        ),
    )
    op.create_index("ix_chunk_sheet_id", "chunk", ["sheet_id"])
    op.create_index("ix_chunk_table_id", "chunk", ["table_id"])
    op.create_check_constraint(
        "chunk_on_a_page_or_a_sheet",
        "chunk",
        "num_nonnulls(page_id, sheet_id) = 1 AND (sheet_id IS NULL) = (table_id IS NULL)",
    )

    op.execute(f"CREATE SCHEMA {_SCHEMA}")
    # Two migrations can run at once against two databases of one server (the
    # tests do), and both find no role: the second one's CREATE then fails.
    op.execute(
        f"""
        DO $$
        BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = '{_ROLE}') THEN
                CREATE ROLE {_ROLE} NOLOGIN;
            END IF;
        EXCEPTION
            WHEN duplicate_object OR unique_violation THEN NULL;
            WHEN insufficient_privilege THEN
                RAISE EXCEPTION 'The role {_ROLE} does not exist, and % cannot create it',
                    current_user
                USING HINT = 'As a superuser: CREATE ROLE {_ROLE} NOLOGIN; '
                    'GRANT {_ROLE} TO ' || current_user || ';';
        END
        $$
        """
    )
    # Reading the extracted tables is all the role may do in this database.
    # Each table is granted to it when ingestion makes it.
    op.execute(f"GRANT USAGE ON SCHEMA {_SCHEMA} TO {_ROLE}")


def downgrade() -> None:
    op.execute(f"DROP SCHEMA {_SCHEMA} CASCADE")
    op.drop_constraint("chunk_on_a_page_or_a_sheet", "chunk", type_="check")
    op.drop_index("ix_chunk_table_id", table_name="chunk")
    op.drop_index("ix_chunk_sheet_id", table_name="chunk")
    # The chunks of sheets have no page, and could not stay.
    op.execute("DELETE FROM chunk WHERE page_id IS NULL")
    op.drop_column("chunk", "table_id")
    op.drop_column("chunk", "sheet_id")
    op.alter_column("chunk", "page_id", nullable=False)
    op.drop_index("ix_extracted_table_document_id", table_name="extracted_table")
    op.drop_table("extracted_table")
    op.drop_table("sheet")
