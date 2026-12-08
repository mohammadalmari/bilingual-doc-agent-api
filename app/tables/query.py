"""
`query_table`: one `SELECT` over an extracted table, checked, then run with
nothing but the right to read the extracted tables (ADR 3).

The statement is written by a model from a question and from a table whose
headers and values come from outside, so it is untrusted. Four things stand
between it and the database, any one of which stops what the others miss:

- It is parsed, and refused unless it is exactly one `SELECT` built only of
  the parts an ordinary query over a table needs: no other statement, no
  `WITH`, `INTO` or locking clause, no function outside a short list, no
  cast to a type outside one, and no table but one extracted table.
- It runs in a read-only transaction.
- It runs as `table_reader`, a role that can read the extracted schema and
  nothing else of the database.
- It runs under a statement timeout, and at most `row_limit` rows are read.

What comes back says where its rows came from. A query that returns rows
of the table as they are gets each row's `source_row`, added to it when it
did not ask for it, and is cited to those rows. One that computes (sums,
counts, groups, distinct values) cannot be traced to rows, and is cited to
the whole table.
"""

from collections.abc import Collection
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any

import sqlglot
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError
from sqlglot import exp
from sqlmodel.ext.asyncio.session import AsyncSession

from app.tables.extract import TableColumn
from app.tables.schema import EXTRACTED_SCHEMA, SOURCE_ROW, TABLE_READER_ROLE

# The most rows a query gives back, and how long it may run. A question is
# answered from a few rows; a query that needs longer than this over tables
# of a spreadsheet is a mistake or an attack.
ROW_LIMIT = 100
TIMEOUT_MILLISECONDS = 5000

# What a query's own rows are tagged with, so that its result can be traced.
# No column of an extracted table starts with an underscore.
_ROW_TAG = "_source_row"

type ResultValue = Decimal | int | float | str | date | datetime | bool | None


class TableQueryRejectedError(Exception):
    """The statement is not one `query_table` runs. The message says why."""


class TableQueryFailedError(Exception):
    """The database could not run the statement: an error in it, or the timeout."""


# --- the check ---------------------------------------------------------------

# Everything a statement may be built of. Any other node of the parsed
# statement refuses it: a part not listed here is one nobody has looked at.
_STRUCTURE: tuple[type[exp.Expr], ...] = (
    exp.Select, exp.From, exp.Where, exp.Group, exp.Having, exp.Order, exp.Ordered,
    exp.Limit, exp.Offset, exp.Join, exp.Subquery, exp.Table, exp.TableAlias,
    exp.Alias, exp.Column, exp.Identifier, exp.Star, exp.Literal, exp.Null,
    exp.Boolean, exp.Paren, exp.Tuple, exp.Distinct, exp.Window, exp.WindowSpec,
    exp.Filter, exp.Var, exp.DataType, exp.Interval,
    # Operators.
    exp.Neg, exp.Not, exp.And, exp.Or, exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT,
    exp.LTE, exp.Is, exp.In, exp.Between, exp.Like, exp.ILike, exp.Add, exp.Sub,
    exp.Mul, exp.Div, exp.Mod, exp.DPipe, exp.Exists,
)  # fmt: skip

# The functions a statement may call: aggregates, arithmetic, text and
# dates. Nothing that reads or sets the server's state (`set_config`,
# `current_setting`), sleeps, or reaches files or other tables.
_FUNCTIONS: tuple[type[exp.Func], ...] = (
    exp.Count, exp.Sum, exp.Avg, exp.Min, exp.Max, exp.Stddev, exp.StddevPop,
    exp.StddevSamp, exp.Variance, exp.VariancePop, exp.Median, exp.PercentileCont,
    exp.PercentileDisc, exp.Corr,
    exp.Round, exp.Abs, exp.Ceil, exp.Floor, exp.Sqrt, exp.Pow, exp.Ln, exp.Log,
    exp.Exp, exp.Sign,
    exp.Coalesce, exp.Nullif, exp.Greatest, exp.Least, exp.Case, exp.If,
    exp.Lower, exp.Upper, exp.Initcap, exp.Length, exp.Trim, exp.Substring,
    exp.Concat, exp.ConcatWs, exp.Left, exp.Right, exp.Replace, exp.StrPosition,
    exp.Extract, exp.DateTrunc, exp.CurrentDate,
    exp.Cast, exp.TryCast,
    exp.RowNumber, exp.Rank, exp.DenseRank, exp.Lag, exp.Lead,
)  # fmt: skip

# The types a value may be cast to. Not the `reg*` types, which look names
# up in the system catalogues.
_CASTS = frozenset(
    {
        exp.DataType.Type.TEXT, exp.DataType.Type.VARCHAR, exp.DataType.Type.CHAR,
        exp.DataType.Type.INT, exp.DataType.Type.BIGINT, exp.DataType.Type.SMALLINT,
        exp.DataType.Type.DECIMAL, exp.DataType.Type.DOUBLE, exp.DataType.Type.FLOAT,
        exp.DataType.Type.DATE, exp.DataType.Type.TIMESTAMP, exp.DataType.Type.BOOLEAN,
    }
)  # fmt: skip

# What turns rows into computed values that no single source row holds.
_COMPUTING: tuple[type[exp.Expr], ...] = (
    exp.AggFunc, exp.Distinct, exp.Group, exp.Window, exp.Subquery,
)  # fmt: skip


@dataclass(frozen=True)
class CheckedQuery:
    """A statement that passed the check, as it will run."""

    # Regenerated from what was checked, with the table schema-qualified,
    # and with the row tag added when its rows are the table's own.
    sql: str
    # The one extracted table it reads.
    table: str
    # Whether each row it returns is a row of the table, tagged with its source row.
    traced: bool


def _refuse(reason: str) -> TableQueryRejectedError:
    return TableQueryRejectedError(reason)


def _check_node(node: exp.Expr, tables: Collection[str]) -> None:
    if isinstance(node, exp.Func) and not isinstance(node, _STRUCTURE):
        if not isinstance(node, _FUNCTIONS):
            name = node.sql_name() if not isinstance(node, exp.Anonymous) else node.name
            raise _refuse(f"the function {name} is not allowed")
        if isinstance(node, exp.Cast | exp.TryCast) and node.to.this not in _CASTS:
            raise _refuse(f"a cast to {node.to.sql(dialect='postgres')} is not allowed")
        return
    if not isinstance(node, _STRUCTURE):
        raise _refuse(f"{type(node).__name__} is not allowed in a query")
    if isinstance(node, exp.Table):
        if not isinstance(node.this, exp.Identifier):
            raise _refuse("only an extracted table can be read from")
        if node.catalog or node.db not in ("", EXTRACTED_SCHEMA) or node.name not in tables:
            raise _refuse(f"{node.sql(dialect='postgres')} is not an extracted table")
    if isinstance(node, exp.Alias) and node.alias == _ROW_TAG:
        raise _refuse(f"{_ROW_TAG} is a name the query may not use")


def _traces_rows(select: exp.Select) -> bool:
    """
    Whether each row the query returns is one row of the table and rests on
    that row alone: it reads the table directly, joins nothing, and nothing
    in it looks at other rows. A subquery (above the average) and a window
    (a rank, a share) do, so a reader could not check such a result from the
    rows it returned: it rests on the whole table.
    """
    source = select.args.get("from_")
    if source is None or not isinstance(source.this, exp.Table) or select.args.get("joins"):
        return False
    return not any(
        isinstance(node, _COMPUTING) or (isinstance(node, exp.Select) and node is not select)
        for node in select.walk()
    )


def check_query(statement: str, tables: Collection[str]) -> CheckedQuery:
    """
    Parse the statement and refuse it unless it is one `SELECT` that reads
    exactly one of `tables`, the extracted tables' names. Raises
    `TableQueryRejectedError` with the reason.
    """
    try:
        parsed = [node for node in sqlglot.parse(statement, read="postgres") if node is not None]
    except sqlglot.errors.SqlglotError as error:
        raise _refuse("the statement does not parse as SQL") from error
    if len(parsed) != 1:
        raise _refuse("exactly one statement is allowed")
    [select] = parsed
    if not isinstance(select, exp.Select):
        raise _refuse("only a SELECT is allowed")
    for node in select.walk():
        _check_node(node, tables)

    read = {table.name for table in select.find_all(exp.Table)}
    if len(read) != 1:
        raise _refuse("a query reads exactly one extracted table")
    [table] = read
    for node in select.find_all(exp.Table):
        node.set("db", exp.to_identifier(EXTRACTED_SCHEMA))

    traced = _traces_rows(select)
    if traced:
        source = select.args["from_"].this
        reference = source.alias_or_name
        select.select(exp.alias_(exp.column(SOURCE_ROW, table=reference), _ROW_TAG), copy=False)
    return CheckedQuery(sql=select.sql(dialect="postgres"), table=table, traced=traced)


# --- running it --------------------------------------------------------------


@dataclass(frozen=True)
class CatalogueEntry:
    """An extracted table as the table catalogue lists it."""

    id: int
    document_id: str
    title_en: str | None
    title_ar: str | None
    # Where it is: a sheet by its name, or a PDF page, from 1, with the
    # label printed on it. One of the two.
    sheet: str | None
    page: int | None
    page_label: str | None
    # Its name in the extracted schema.
    name: str
    columns: list[TableColumn]
    first_row: int
    last_row: int
    row_count: int
    description: str

    @property
    def place(self) -> str:
        """Where the table is, as words: `sheet "Spending"`, `page 12`."""
        return f'sheet "{self.sheet}"' if self.sheet is not None else f"page {self.page}"


_CATALOGUE = """
    SELECT extracted_table.id, document.id, document.title_en, document.title_ar,
           sheet.name, page.number, page.label, extracted_table.name,
           extracted_table.columns, extracted_table.first_row, extracted_table.last_row,
           extracted_table.row_count, extracted_table.description
    FROM extracted_table
    LEFT JOIN sheet ON sheet.id = extracted_table.sheet_id
    LEFT JOIN page ON page.id = extracted_table.page_id
    JOIN document ON document.id = extracted_table.document_id
"""


def _entry(row: Any) -> CatalogueEntry:
    return CatalogueEntry(
        id=row[0],
        document_id=row[1],
        title_en=row[2],
        title_ar=row[3],
        sheet=row[4],
        page=row[5],
        page_label=row[6],
        name=row[7],
        columns=[
            TableColumn(name=column["name"], header=column["header"], type=column["type"])
            for column in row[8]
        ],
        first_row=row[9],
        last_row=row[10],
        row_count=row[11],
        description=row[12],
    )


async def catalogue_entry(session: AsyncSession, table_id: int) -> CatalogueEntry | None:
    """The catalogue's entry for one extracted table, if it has one."""
    connection = await session.connection()
    result = await connection.execute(
        text(_CATALOGUE + " WHERE extracted_table.id = :id"), {"id": table_id}
    )
    row = result.first()
    return None if row is None else _entry(row)


async def sheet_entry(session: AsyncSession, document_id: str, sheet: str) -> CatalogueEntry | None:
    """The catalogue's entry for the table on a document's sheet, by the sheet's name."""
    connection = await session.connection()
    result = await connection.execute(
        text(_CATALOGUE + " WHERE document.id = :document_id AND sheet.name = :sheet"),
        {"document_id": document_id, "sheet": sheet},
    )
    row = result.first()
    return None if row is None else _entry(row)


@dataclass(frozen=True)
class TableResult:
    """What a query gave back, and the table it read."""

    table: CatalogueEntry
    # As it ran: checked, regenerated and schema-qualified.
    sql: str
    # The result's column names, and its rows in that order. The row tag is
    # not among them; it is in `source_rows`.
    columns: list[str]
    rows: list[list[ResultValue]]
    # Each row's source row, when the rows are the table's own. None when
    # the query computed its rows.
    source_rows: list[int] | None
    # Whether there were more rows than the limit, which were not read.
    truncated: bool

    @property
    def first_row(self) -> int:
        """The first source row the result rests on: its own, or the table's."""
        return min(self.source_rows) if self.source_rows else self.table.first_row

    @property
    def last_row(self) -> int:
        return max(self.source_rows) if self.source_rows else self.table.last_row


async def query_table(
    session: AsyncSession,
    statement: str,
    *,
    only: Collection[str] | None = None,
    row_limit: int = ROW_LIMIT,
    timeout_milliseconds: int = TIMEOUT_MILLISECONDS,
) -> TableResult:
    """
    Check one statement and run it over the extracted tables, or over those
    named in `only`: any other is refused.

    Raises `TableQueryRejectedError` when the check refuses it, and
    `TableQueryFailedError` when the database cannot run it.

    Ends the session's transaction before it starts and after it is done,
    by rolling back: commit what the session has written before calling it.
    """
    if isinstance(only, str):
        # A string is a collection of its characters, which name no table.
        raise TypeError("only takes a collection of table names, not one name as a string")
    # SET TRANSACTION must come first in a transaction.
    await session.rollback()
    try:
        connection = await session.connection()
        await connection.execute(text("SET TRANSACTION READ ONLY"))
        # Read as the app, before the role changes: the catalogue is not
        # in the extracted schema.
        entries = {
            entry.name: entry for entry in map(_entry, await connection.execute(text(_CATALOGUE)))
        }
        if only is not None:
            entries = {name: entry for name, entry in entries.items() if name in only}
        checked = check_query(statement, entries)
        await connection.execute(text(f"SET LOCAL ROLE {TABLE_READER_ROLE}"))
        await connection.execute(text(f"SET LOCAL statement_timeout = {int(timeout_milliseconds)}"))
        # Run as the driver's own SQL: SQLAlchemy would read a `:name` in
        # the statement as a parameter. SQLAlchemy still hands psycopg an
        # empty parameter list, and psycopg then reads every `%` as a
        # placeholder (`LIKE '%a%'` fails); `no_parameters` passes none, so
        # the statement reaches the server as it was checked.
        try:
            # The statement is the checked one, regenerated from its parse.
            wrapped = f"SELECT * FROM ({checked.sql}) AS result LIMIT {int(row_limit) + 1}"  # noqa: S608
            result = await connection.exec_driver_sql(
                wrapped, execution_options={"no_parameters": True}
            )
            names = list(result.keys())
            fetched = [list(row) for row in result.fetchall()]
        except DBAPIError as error:
            raise TableQueryFailedError(str(error.orig).splitlines()[0]) from error
    finally:
        await session.rollback()

    truncated = len(fetched) > row_limit
    fetched = fetched[:row_limit]
    source_rows: list[int] | None = None
    if checked.traced:
        tag = len(names) - 1
        source_rows = [int(row[tag]) for row in fetched]
        names = names[:tag]
        fetched = [row[:tag] for row in fetched]
    return TableResult(
        table=entries[checked.table],
        sql=checked.sql,
        columns=names,
        rows=fetched,
        source_rows=source_rows,
        truncated=truncated,
    )
