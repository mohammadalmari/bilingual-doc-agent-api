"""
The agent's tools, `search_documents`, `query_table`, `draft_report` and
`summarize_document`, and what they have found for one question. The last
two are only declared here; the report is drafted by ``app.agent.report``,
the summary written by ``app.agent.summary``.

Both wrap what exists: `search_documents` is the retrieval function, the
only path to chunks; `query_table` is ticket 15's `query_table`, with its
check, its read-only role, its timeout and its row limit. What they find is
kept in `Found` under passage handles, which is all the answering step reads.
The text each returns goes back to the model, which decides what to call
next.

The model's arguments are untrusted, as its answers are: they are checked
against the tools' schemas, and a query may read only a table a search has
shown it.
"""

import logging
from dataclasses import dataclass, field, replace
from datetime import date
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from sqlmodel.ext.asyncio.session import AsyncSession

from app.answering.events import Usage
from app.answering.prompt import as_text, table_text
from app.answering.service import SAMPLE_ROWS, passage_located
from app.core.tracing import step
from app.ingestion.embedder import Embedder
from app.ingestion.text import FullTextConfigurations
from app.retrieval.reranker import Reranker
from app.retrieval.service import DateRange, Passage, SearchLanguage, retrieve
from app.tables.query import (
    CatalogueEntry,
    TableQueryFailedError,
    TableQueryRejectedError,
    catalogue_entry,
    query_table,
)
from app.tables.rows import table_rows

logger = logging.getLogger(__name__)

# As long as a question may be: the search is embedded and re-ranked.
MAX_SEARCH_CHARACTERS = 2000
# A query is a line or a few; a longer one is a mistake or an attack.
MAX_QUERY_CHARACTERS = 4000

# What one question may cost, whatever the model asks for: a question, or a
# passage addressed to the model, can ask for any number of searches. A
# question needs two or three calls; past these, a call is answered as not
# run, and a passage past the limit is neither kept nor shown.
MAX_TOOL_CALLS = 6
MAX_PASSAGES = 16

SEARCH_DOCUMENTS = "search_documents"
QUERY_TABLE = "query_table"
DRAFT_REPORT = "draft_report"
SUMMARIZE_DOCUMENT = "summarize_document"


class SearchDocuments(BaseModel):
    """Search the documents for passages that answer a question."""

    question: str = Field(
        min_length=1,
        max_length=MAX_SEARCH_CHARACTERS,
        description="What to search for: the question, or a part of it, in Arabic or English.",
    )
    published_from: date | None = Field(
        default=None, description="Only documents published on or after this date."
    )
    published_to: date | None = Field(
        default=None, description="Only documents published on or before this date."
    )
    language: SearchLanguage | None = Field(
        default=None,
        description="Only passages in this language (ar or en), with those mixing both.",
    )


class QueryTable(BaseModel):
    """Run one SQL SELECT over a table a search has shown."""

    sql: str = Field(
        min_length=1,
        max_length=MAX_QUERY_CHARACTERS,
        description="One PostgreSQL SELECT over one of the tables shown, by the name given.",
    )


class DraftReport(BaseModel):
    """Draft a report of several sections on a topic, from searches of the documents."""

    topic: str = Field(
        min_length=1,
        max_length=MAX_SEARCH_CHARACTERS,
        description="What the report is about, as the person named it, in Arabic or English.",
    )


class SummarizeDocument(BaseModel):
    """Summarise one document, page by page, every sentence cited to its page."""

    document: str = Field(
        min_length=1,
        max_length=MAX_SEARCH_CHARACTERS,
        description=(
            "The document as the person named it: its title, or what it is about, "
            "in Arabic or English."
        ),
    )


def _tool(name: str, schema: type[BaseModel]) -> dict[str, Any]:
    """A tool as chat models are given one: its name, what it does, its arguments."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": schema.__doc__,
            "parameters": schema.model_json_schema(),
        },
    }


TOOLS = [
    _tool(SEARCH_DOCUMENTS, SearchDocuments),
    _tool(QUERY_TABLE, QueryTable),
    # Not run by `Tools.run`: the graph drafts the report as its last step
    # (``app.agent.report``).
    _tool(DRAFT_REPORT, DraftReport),
    # Not run by `Tools.run` either: the graph writes the summary as its
    # last step (``app.agent.summary``).
    _tool(SUMMARIZE_DOCUMENT, SummarizeDocument),
]


@dataclass(frozen=True)
class ShownTable:
    """A table a search showed the model: its passage's handle, the passage, its entry."""

    handle: str
    passage: Passage
    entry: CatalogueEntry


@dataclass
class Found:
    """What the tools have found for one question, under passage handles."""

    passages: dict[str, Passage] = field(default_factory=dict)
    # What each model call counted, in order.
    usages: list[Usage | None] = field(default_factory=list)
    _by_chunk: dict[int, str] = field(default_factory=dict)
    # Each kept chunk's text as its search found it, before any query's result.
    searched: dict[int, str] = field(default_factory=dict)
    # The tables searches have shown the model, by name: those it may query.
    tables: dict[str, ShownTable] = field(default_factory=dict)
    # The tables whose passage a query's result has already taken the place of.
    _replaced: set[str] = field(default_factory=set)
    # How many tool calls have been run, of MAX_TOOL_CALLS.
    _calls: int = 0
    # How many passages may be kept: MAX_PASSAGES when None.
    limit: int | None = None

    def _full(self) -> bool:
        limit = MAX_PASSAGES if self.limit is None else self.limit
        return len(self.passages) >= limit

    def take_call(self) -> bool:
        """Whether one more tool call may run, counting it if it may."""
        if self._calls >= MAX_TOOL_CALLS:
            return False
        self._calls += 1
        return True

    def add(self, passage: Passage) -> str | None:
        """
        The passage's handle: its own if it was found before, else the next
        one. None once the limit is kept (MAX_PASSAGES unless set): the
        passage is not.
        """
        if (handle := self._by_chunk.get(passage.chunk_id)) is not None:
            return handle
        if self._full():
            return None
        handle = f"P{len(self.passages) + 1}"
        self.passages[handle] = passage
        self._by_chunk[passage.chunk_id] = handle
        self.searched[passage.chunk_id] = passage.text
        return handle

    def add_result(self, table: ShownTable, passage: Passage) -> str | None:
        """
        A query's result, as a passage. The first takes the place of its
        table's passage, under the same handle, as the fixed router's does;
        a later one of the same table is added under a handle of its own,
        unless the limit is kept (None).
        """
        if table.entry.name in self._replaced:
            if self._full():
                return None
            handle = f"P{len(self.passages) + 1}"
        else:
            handle = table.handle
            self._replaced.add(table.entry.name)
        self.passages[handle] = passage
        return handle


@dataclass(frozen=True)
class Tools:
    """What the tools run with for one question."""

    session: AsyncSession
    embedder: Embedder
    reranker: Reranker
    threshold: float
    # What a passage must score for its document to be the one a summary
    # request named (`summarize_document`).
    name_threshold: float
    configurations: FullTextConfigurations
    found: Found

    async def run(self, name: str, arguments: dict[str, Any]) -> str:
        """Run a tool the model called, and give back what the model is shown."""
        with step(name, "tool"):
            return await self._run(name, arguments)

    async def _run(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            if name == SEARCH_DOCUMENTS:
                return await self.search_documents(SearchDocuments.model_validate(arguments))
            if name == QUERY_TABLE:
                return await self.query_table(QueryTable.model_validate(arguments))
        except ValidationError as invalid:
            # Said to the model, so that it can call again: its own arguments.
            return f"The arguments are not valid: {invalid.errors(include_input=False)}"
        return f"There is no tool called {name}."

    async def search_documents(self, search: SearchDocuments) -> str:
        """The passages found, each under its handle, and each table's columns and first rows."""
        start, end = search.published_from, search.published_to
        passages = await retrieve(
            self.session,
            self.embedder,
            self.reranker,
            search.question,
            configurations=self.configurations,
            date_range=None if start is None and end is None else DateRange(start, end),
            language=search.language,
        )
        if not any(passage.score >= self.threshold for passage in passages):
            # As refusal layer one has it: nothing of this search is close
            # enough to answer from, so none of it is kept.
            return "Nothing in the documents is close enough to this search to answer from."
        shown: list[str] = []
        for passage in passages:
            if (handle := self.found.add(passage)) is None:
                # As many passages as one answer is given are kept already;
                # said, so that the model does not read this as nothing found.
                shown.append(
                    "No more passages can be kept for this question: "
                    "the rest of this search is not shown."
                )
                break
            # What the handle holds now: a table passage found again after a
            # query holds the query's result, which is what will be answered from.
            kept = self.found.passages[handle].text
            shown.append(f'<passage handle="{handle}">\n{as_text(kept)}\n</passage>')
            if passage.table_id is not None and (table := await self._table(handle, passage)):
                shown.append(table)
        # Not held open while the model reads.
        await self.session.rollback()
        return "\n".join(shown)

    async def against_question(self, question: str) -> dict[str, Passage]:
        """
        The passages found, each scored against the person's question, not
        the model's search that found it, so that refusal layer one judges
        the question asked, as without the agent. A query's result is scored
        as the table passage it took the place of.
        """
        searched = self.found.searched
        if not searched:
            return {}
        scores = await self.reranker.score(question, list(searched.values()))
        by_chunk = dict(zip(searched, scores, strict=True))
        return {
            handle: replace(passage, score=by_chunk[passage.chunk_id])
            for handle, passage in self.found.passages.items()
        }

    async def _table(self, handle: str, passage: Passage) -> str | None:
        """A table passage's table, as the model is shown it to query it."""
        if passage.table_id is None:  # pragma: no cover - only a table passage comes here
            return None
        entry = await catalogue_entry(self.session, passage.table_id)
        if entry is None:
            # Re-ingested since the search: there is nothing to query.
            return None
        self.found.tables.setdefault(entry.name, ShownTable(handle, passage, entry))
        first_rows = await table_rows(
            self.session, entry, entry.first_row, entry.last_row, limit=SAMPLE_ROWS
        )
        return table_text(entry, first_rows)

    async def query_table(self, query: QueryTable) -> str:
        """What the query returned, as a passage under its handle; or why it was not run."""
        tables = self.found.tables
        if not tables:
            return "No table has been shown yet: search the documents first."
        try:
            # Only a table a search showed: its locator is known.
            result = await query_table(self.session, query.sql, only=tables.keys())
        except (TableQueryRejectedError, TableQueryFailedError) as failure:
            # The model's query, not the person's question: logged in full.
            logger.warning("The table query was not run (%s): %s", failure, query.sql)
            return f"The query was not run: {failure}."
        table = tables[result.table.name]
        passage = passage_located(table.passage, result, result.table)
        if (handle := self.found.add_result(table, passage)) is None:
            return "The query ran, but no more passages can be kept for this question."
        return f'<passage handle="{handle}">\n{as_text(passage.text)}\n</passage>'
