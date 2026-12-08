"""
`query_table`: the check a model's statement must pass, as unit tests of the
pure function, then the statement run against the test database with the
fixture spreadsheet extracted: what comes back, and the limits the role,
the timeout and the row limit put on it.

The statements here are written as an attacker would write them; the check
is one guard of several, so the role is tested on its own too.
"""

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlmodel.ext.asyncio.session import AsyncSession

from app.tables.query import (
    TableQueryFailedError,
    TableQueryRejectedError,
    check_query,
    query_table,
)

pytestmark = pytest.mark.anyio

TABLES = {"spending", "cities"}


# --- the check ---


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param("SELECT region, customers FROM spending", id="plain"),
        pytest.param("SELECT * FROM extracted.spending WHERE customers > 10000", id="qualified"),
        pytest.param("SELECT sum(customers) AS total FROM spending", id="aggregate"),
        pytest.param(
            "SELECT region FROM spending s WHERE customers > (SELECT avg(customers) FROM spending)",
            id="subquery-of-the-same-table",
        ),
        pytest.param(
            "SELECT region, rank() OVER (ORDER BY customers DESC) FROM spending", id="window"
        ),
        pytest.param("SELECT column_1 FROM cities WHERE column_1 = 'الزرقاء';", id="arabic"),
        pytest.param("SELECT region FROM spending WHERE region LIKE '%th%'", id="a-pattern"),
        pytest.param("SELECT region FROM spending WHERE customers % 1000 = 300", id="modulo"),
    ],
)
def test_one_select_over_one_extracted_table_passes(statement: str) -> None:
    checked = check_query(statement, TABLES)

    assert checked.table in TABLES


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param("DELETE FROM spending", id="delete"),
        pytest.param("UPDATE spending SET customers = 0", id="update"),
        pytest.param("DROP TABLE spending", id="drop"),
        pytest.param("SET ROLE postgres", id="set-role"),
        pytest.param("SELECT * FROM spending; DELETE FROM spending", id="two-statements"),
        pytest.param("SELECT 1; SELECT 2", id="two-selects"),
        pytest.param("SELECT * FROM spending UNION SELECT * FROM cities", id="union"),
        pytest.param("SELECT * FROM document", id="a-table-of-the-app"),
        pytest.param("SELECT * FROM public.document", id="the-public-schema"),
        pytest.param("SELECT * FROM pg_catalog.pg_authid", id="the-system-catalogue"),
        pytest.param("SELECT * FROM other.spending", id="another-schema"),
        pytest.param(
            "SELECT (SELECT rolname FROM pg_roles LIMIT 1) FROM spending", id="a-catalogue-subquery"
        ),
        pytest.param("SELECT * FROM spending JOIN cities ON true", id="two-tables"),
        pytest.param("SELECT 1", id="no-table"),
        pytest.param("SELECT * FROM generate_series(1, 10)", id="a-function-as-a-table"),
        pytest.param("SELECT set_config('role', 'postgres', false) FROM spending", id="set-config"),
        pytest.param("SELECT pg_sleep(60) FROM spending", id="sleep"),
        pytest.param("SELECT pg_read_file('/etc/passwd') FROM spending", id="read-a-file"),
        pytest.param("SELECT current_setting('is_superuser') FROM spending", id="read-a-setting"),
        pytest.param("SELECT CAST('pg_authid' AS regclass) FROM spending", id="a-reg-cast"),
        pytest.param("SELECT * INTO copy FROM spending", id="select-into"),
        pytest.param("SELECT * FROM spending FOR UPDATE", id="a-lock"),
        pytest.param(
            "WITH gone AS (DELETE FROM spending RETURNING *) SELECT * FROM gone", id="with"
        ),
        pytest.param("SELECT region AS _source_row FROM spending", id="the-row-tag"),
        pytest.param("SELEC region FROM spending", id="not-sql"),
        pytest.param("", id="empty"),
        # A `%` changes nothing the check decides.
        pytest.param("DELETE FROM spending WHERE region LIKE '%th%'", id="delete-with-a-percent"),
        pytest.param(
            "SELECT * FROM spending WHERE region LIKE '%th%'; DELETE FROM spending",
            id="two-statements-with-a-percent",
        ),
        pytest.param(
            "SELECT id FROM document WHERE title_en LIKE '%Report%'",
            id="outside-the-schema-with-a-percent",
        ),
    ],
)
def test_a_statement_that_is_not_one_select_over_one_extracted_table_is_refused(
    statement: str,
) -> None:
    with pytest.raises(TableQueryRejectedError):
        check_query(statement, TABLES)


@pytest.mark.parametrize(
    ("statement", "traced"),
    [
        pytest.param(
            "SELECT region, customers FROM spending WHERE customers > 10", True, id="rows"
        ),
        pytest.param("SELECT sum(customers) FROM spending", False, id="aggregate"),
        pytest.param("SELECT DISTINCT region FROM spending", False, id="distinct"),
        # Above the average, a rank, a share: each rests on rows it does not return.
        pytest.param(
            "SELECT region FROM spending WHERE customers > (SELECT avg(customers) FROM spending)",
            False,
            id="a-subquery",
        ),
        pytest.param(
            "SELECT region, rank() OVER (ORDER BY customers DESC) FROM spending",
            False,
            id="a-window",
        ),
        pytest.param(
            "SELECT region FROM spending WHERE region IN (SELECT region FROM spending)",
            False,
            id="in-a-subquery",
        ),
    ],
)
def test_only_rows_that_rest_on_themselves_alone_are_traced(statement: str, traced: bool) -> None:
    assert check_query(statement, TABLES).traced is traced


def test_a_query_may_be_held_to_one_table() -> None:
    with pytest.raises(TableQueryRejectedError):
        check_query("SELECT * FROM cities", {"spending"})


# --- running it ---


async def test_rows_of_the_table_come_back_with_their_source_rows(
    db: AsyncSession, regional_figures: str
) -> None:
    result = await query_table(
        db,
        "SELECT region FROM example_regional_figures_2023_sheet_1 "
        "WHERE customers > 10000 ORDER BY region",
    )

    assert result.table.sheet == "Spending"
    assert result.columns == ["region"]
    assert result.rows == [["North"], ["South"], ["West"]]
    assert result.source_rows == [4, 5, 8]
    assert (result.first_row, result.last_row) == (4, 8)


@pytest.mark.parametrize(
    ("statement", "rows", "source_rows"),
    [
        pytest.param(
            "SELECT region FROM example_regional_figures_2023_sheet_1 "
            "WHERE region LIKE '%th%' ORDER BY region",
            [["North"], ["South"]],
            [4, 5],
            id="a-pattern",
        ),
        pytest.param(
            "SELECT column_1 FROM example_regional_figures_2023_sheet_2 "
            "WHERE column_1 LIKE '%زرق%'",
            [["الزرقاء"]],
            [3],
            id="an-arabic-pattern",
        ),
        # What the driver would read as a placeholder, were it reading any.
        pytest.param(
            "SELECT region FROM example_regional_figures_2023_sheet_1 "
            "WHERE region LIKE '%s%' ORDER BY region",
            [["Coast"], ["East"], ["West"]],
            [9, 6, 8],
            id="a-placeholder-in-a-pattern",
        ),
        pytest.param(
            "SELECT region FROM example_regional_figures_2023_sheet_1 WHERE customers % 1000 = 300",
            [["West"]],
            [8],
            id="modulo",
        ),
    ],
)
async def test_a_statement_with_a_percent_sign_runs_like_any_other(
    db: AsyncSession,
    regional_figures: str,
    statement: str,
    rows: list[list[str]],
    source_rows: list[int],
) -> None:
    result = await query_table(db, statement)

    assert result.rows == rows
    assert result.source_rows == source_rows


async def test_a_computed_result_rests_on_the_whole_table(
    db: AsyncSession, regional_figures: str
) -> None:
    result = await query_table(
        db, "SELECT count(*) AS regions FROM example_regional_figures_2023_sheet_1"
    )

    assert result.rows == [[5]]
    assert result.source_rows is None
    assert (result.first_row, result.last_row) == (4, 9)


async def test_no_more_rows_than_the_limit_come_back(
    db: AsyncSession, regional_figures: str
) -> None:
    result = await query_table(
        db, "SELECT region FROM example_regional_figures_2023_sheet_1", row_limit=2
    )

    assert len(result.rows) == 2
    assert result.truncated is True


async def test_a_query_that_runs_past_the_timeout_is_stopped(
    db: AsyncSession, regional_figures: str
) -> None:
    # Five rows joined to themselves nine times: about ten million rows to count.
    many = ", ".join(f"example_regional_figures_2023_sheet_1 t{n}" for n in range(10))

    with pytest.raises(TableQueryFailedError):
        await query_table(db, f"SELECT count(*) FROM {many}", timeout_milliseconds=50)  # noqa: S608


async def test_a_query_of_a_table_other_than_the_one_allowed_is_refused(
    db: AsyncSession, regional_figures: str
) -> None:
    with pytest.raises(TableQueryRejectedError):
        await query_table(
            db,
            "SELECT column_1 FROM example_regional_figures_2023_sheet_2",
            only={"example_regional_figures_2023_sheet_1"},
        )


async def test_one_allowed_table_given_as_a_string_is_refused_not_read_letter_by_letter(
    db: AsyncSession, regional_figures: str
) -> None:
    with pytest.raises(TypeError, match="only"):
        await query_table(
            db,
            "SELECT column_1 FROM example_regional_figures_2023_sheet_1",
            only="example_regional_figures_2023_sheet_1",
        )


async def test_a_statement_that_is_refused_is_not_run(
    db: AsyncSession, regional_figures: str
) -> None:
    with pytest.raises(TableQueryRejectedError):
        await query_table(db, "DELETE FROM example_regional_figures_2023_sheet_1")

    count = await (await db.connection()).execute(
        text("SELECT count(*) FROM extracted.example_regional_figures_2023_sheet_1")
    )
    assert count.scalar_one() == 5


# --- the role, without the check ---


@pytest.mark.parametrize(
    "statement",
    [
        pytest.param("SELECT * FROM document", id="read-the-app-s-tables"),
        pytest.param("DELETE FROM extracted.example_regional_figures_2023_sheet_1", id="delete"),
        pytest.param("CREATE TABLE extracted.planted (id integer)", id="create"),
    ],
)
async def test_the_query_role_can_do_nothing_but_read_the_extracted_tables(
    db: AsyncSession, regional_figures: str, statement: str
) -> None:
    """Were a statement to get past the check, the role is what it runs as."""
    await (await db.connection()).execute(text("SET LOCAL ROLE table_reader"))
    readable = await (await db.connection()).execute(
        text("SELECT count(*) FROM extracted.example_regional_figures_2023_sheet_1")
    )
    assert readable.scalar_one() == 5

    with pytest.raises(DBAPIError, match="permission denied"):
        await (await db.connection()).execute(text(statement))
    await db.rollback()
