"""
The agent's two graphs, one per mode, and the entry point both the route
and the eval harness call: `answer_question`.

Free tool choice (`tools`): the model, given the tools, calls what it
chooses, as often as it chooses up to `MAX_TOOL_ROUNDS` rounds, and then
the answering step runs over everything found. When it asks for a report
(`draft_report`), the report is drafted instead (``app.agent.report``),
and that is the answer; when it asks for a summary of one document
(`summarize_document`), the summary is (``app.agent.summary``).

    START -> choose -> (a tool call?) -> use_tools -> (rounds left?) -> choose ...
                    -> (none) -> answer -> END       -> (none) -> answer -> END
                                                     -> (a report?) -> report -> END
                                                     -> (a summary?) -> summarize -> END

A follow-up, asked with its conversation's earlier turns, is first
rewritten into a standalone question (``app.agent.rewrite``); both graphs
then run on that question, as on any other.

The fixed router (`router`), for a model whose tool calling is unreliable:
the documents are searched with the question; when a table is among the
passages found, the model says whether the question is one for a table, and
if it is the best table is queried once (`query_passage`); then the
answering step.

    START -> search -> route -> answer -> END

Every step a tool runs is a `status` event (`searching`, `querying`), then
`answering`. A report's searches are each `searching`; a summary's search
for its document is `searching`, and each run of its pages `summarizing`.
The fixed router has neither `draft_report` nor `summarize_document`: a
report or a summary asked for there is answered as a question. The answering step is
the same in both, `answer_from_passages`: passage handles, handle
validation and both refusal layers are as they were before the agent.
"""

import logging
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass, field
from functools import cache
from typing import Annotated, Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    AnyMessage,
    ToolMessage,
    message_chunk_to_message,
)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from pydantic import BaseModel, ValidationError
from sqlmodel.ext.asyncio.session import AsyncSession

from app.agent.prompt import ROUTE_SCHEMA, build_agent_messages, build_route_messages
from app.agent.report import draft_report
from app.agent.rewrite import PastTurn, follow_up_language, standalone_question
from app.agent.summary import summarize_document
from app.agent.tools import (
    DRAFT_REPORT,
    MAX_TOOL_CALLS,
    QUERY_TABLE,
    SEARCH_DOCUMENTS,
    SUMMARIZE_DOCUMENT,
    TOOLS,
    DraftReport,
    Found,
    SummarizeDocument,
    Tools,
)
from app.answering.events import (
    AnswerEvent,
    CitationEvent,
    ErrorEvent,
    FinalEvent,
    StatusEvent,
    TokenEvent,
    Usage,
)
from app.answering.refusal import Language, question_language
from app.answering.service import (
    Reply,
    StoppedShortError,
    answer_from_passages,
    make_handles,
    query_passage,
)
from app.core.settings.models import AgentMode
from app.ingestion.embedder import Embedder
from app.ingestion.text import FullTextConfigurations
from app.retrieval.reranker import Reranker
from app.retrieval.service import retrieve

logger = logging.getLogger(__name__)

# Shown to people, so they say nothing of what went wrong inside.
FAILED = "Something went wrong while answering. Please try again."

# How many times the model may call tools before the answer is written from
# what it has. A question needs one or two: a search, a query.
MAX_TOOL_ROUNDS = 4

# The status each tool's step is shown as.
_TOOL_STEPS: dict[str, Literal["searching", "querying"]] = {
    SEARCH_DOCUMENTS: "searching",
    QUERY_TABLE: "querying",
}


_EVENTS = (StatusEvent, TokenEvent, CitationEvent, FinalEvent, ErrorEvent)


@dataclass(frozen=True)
class Context:
    """What one question is answered with. The same for every step."""

    # The question as asked, or a follow-up rewritten to stand alone.
    question: str
    chat_model: BaseChatModel
    threshold: float
    tools: Tools
    mode: AgentMode
    # What the answer is written in: the language the person asked in.
    language: Language
    # The chat model as the summary cache knows it; None: no cache.
    chat_model_name: str | None = None

    @property
    def found(self) -> Found:
        return self.tools.found


@dataclass
class State:
    # The model's conversation in free tool choice: its calls, the tools' replies.
    messages: Annotated[list[AnyMessage], add_messages] = field(default_factory=list)
    # How many times the model has been asked which tool to call.
    rounds: int = 0
    # The topic of the report the model asked for (free tool choice), if it did.
    report_topic: str | None = None
    # The document the model asked to summarise, as the person named it.
    summary_of: str | None = None


# --- free tool choice --------------------------------------------------------


def _usage(message: AIMessage) -> Usage | None:
    counted = message.usage_metadata
    if counted is None:
        return None
    return Usage(input_tokens=counted["input_tokens"], output_tokens=counted["output_tokens"])


async def _choose(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """One call of the model with the tools: which to call next, or none."""
    context = runtime.context
    model = context.chat_model.bind_tools(TOOLS)
    # Streamed and joined: some models here only stream.
    joined: AIMessageChunk | None = None
    async for chunk in model.astream(state.messages):
        if isinstance(chunk, AIMessageChunk):
            joined = chunk if joined is None else joined + chunk
    message = message_chunk_to_message(joined) if joined is not None else AIMessage("")
    if not isinstance(message, AIMessage):  # pragma: no cover - a chat model's reply is one
        raise TypeError(f"The chat model replied with a {type(message).__name__}")
    metadata = message.response_metadata
    reason = metadata.get("normalized_finish_reason") or metadata.get("done_reason")
    if reason == "length":
        # A tool call cut off is not one to run.
        raise StoppedShortError(reason)
    context.found.usages.append(_usage(message))
    return {"messages": [message], "rounds": state.rounds + 1}


def _after_choice(state: State) -> Literal["use_tools", "answer"]:
    last = state.messages[-1]
    return "use_tools" if isinstance(last, AIMessage) and last.tool_calls else "answer"


def _after_tools(state: State) -> Literal["choose", "answer", "report", "summarize"]:
    # A report, or a summary, is the answer: once asked for, nothing else
    # is chosen.
    if state.report_topic is not None:
        return "report"
    if state.summary_of is not None:
        return "summarize"
    # The model is not asked again once it has had its rounds: what it
    # chose then would not be run.
    return "choose" if state.rounds < MAX_TOOL_ROUNDS else "answer"


# The tools whose work is the answer, done as the graph's last step, once:
# what the model asked for, and what it is told when it asks.
_LAST_STEPS: dict[str, tuple[type[DraftReport] | type[SummarizeDocument], str]] = {
    DRAFT_REPORT: (DraftReport, "The report is drafted next."),
    SUMMARIZE_DOCUMENT: (SummarizeDocument, "The summary is written next."),
}


def _ask_last_step(name: str, arguments: dict[str, object], asked: dict[str, str | None]) -> str:
    """
    A report or a summary asked for: kept in `asked` (`report_topic`,
    `summary_of`) if neither has been, and what the model is told.
    """
    schema, content = _LAST_STEPS[name]
    try:
        valid = schema.model_validate(arguments)
    except ValidationError as invalid:
        return f"The arguments are not valid: {invalid.errors(include_input=False)}"
    # The first of a report and a summary asked for is the answer.
    if asked["report_topic"] is None and asked["summary_of"] is None:
        if isinstance(valid, DraftReport):
            asked["report_topic"] = valid.topic
        else:
            asked["summary_of"] = valid.document
    return content


async def _use_tools(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """Run each tool the model called, in order, each shown as its step."""
    last = state.messages[-1]
    if not isinstance(last, AIMessage):  # pragma: no cover - only after the model's call
        return {}
    replies: list[AnyMessage] = []
    asked: dict[str, str | None] = {
        "report_topic": state.report_topic,
        "summary_of": state.summary_of,
    }
    for call in last.tool_calls:
        name = call["name"]
        if not runtime.context.found.take_call():
            # Every call is answered, as the providers require; these are
            # not run, and not shown as steps.
            content = f"Not run: this question has had its {MAX_TOOL_CALLS} tool calls."
        elif name in _LAST_STEPS:
            # A report's searches, a summary's reading, are shown as they run.
            content = _ask_last_step(name, call["args"], asked)
        else:
            if (step := _TOOL_STEPS.get(name)) is not None:
                runtime.stream_writer(StatusEvent(step=step))
            content = await runtime.context.tools.run(name, call["args"])
        replies.append(ToolMessage(content, tool_call_id=call["id"] or name, name=name))
    return {"messages": replies, **asked}


# --- the fixed router --------------------------------------------------------


async def _search(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """The question searched as it was asked, every passage under its handle."""
    runtime.stream_writer(StatusEvent(step="searching"))
    tools = runtime.context.tools
    passages = await retrieve(
        tools.session,
        tools.embedder,
        tools.reranker,
        runtime.context.question,
        configurations=tools.configurations,
    )
    # `retrieve` has ended its transaction, so the connection is back in
    # the pool and does not wait out the model.
    tools.found.passages.update(make_handles(passages))
    return {}


class _ModelRoute(BaseModel):
    """The model's route, as ROUTE_SCHEMA describes it."""

    route: Literal["documents", "table"]


async def _classify(context: Context, tables: list[str]) -> Literal["documents", "table"]:
    """The model's word on whether the question is one for the tables found."""
    passages = [context.found.passages[handle] for handle in tables]
    reply = Reply()
    structured = context.chat_model.with_structured_output(ROUTE_SCHEMA, method="json_schema")
    latest: object = None
    messages = build_route_messages(context.question, passages)
    async for partial in structured.astream(messages, config={"callbacks": [reply]}):
        latest = partial
    context.found.usages.append(reply.usage())
    try:
        return _ModelRoute.model_validate(latest).route
    except ValidationError:
        # A reply that is not a route leaves the question to the passages
        # as they are, which is where every question can be answered from.
        logger.warning("The chat model's route was not one: %r", latest)
        return "documents"


async def _route(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """For a question the tables found answer, the best table queried once."""
    context = runtime.context
    found = context.found
    if not any(passage.score >= context.threshold for passage in found.passages.values()):
        # Refused next without a model; there is nothing to classify.
        return {}
    tables = [handle for handle, passage in found.passages.items() if passage.table_id]
    if not tables or await _classify(context, tables) != "table":
        return {}
    runtime.stream_writer(StatusEvent(step="querying"))
    [best, *_] = tables
    queried, usage = await query_passage(
        context.question, found.passages[best], context.tools.session, context.chat_model
    )
    found.usages.append(usage)
    if queried is not None:
        # In the table passage's place, under its handle.
        found.passages[best] = queried
    return {}


# --- both --------------------------------------------------------------------


async def _answer(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """The answering step, over every passage found."""
    context = runtime.context
    # The router searched the question as asked; the model's searches are its own.
    passages = (
        await context.tools.against_question(context.question)
        if context.mode == "tools"
        else dict(context.found.passages)
    )
    async for event in answer_from_passages(
        context.question,
        passages,
        context.chat_model,
        threshold=context.threshold,
        usages=context.found.usages,
        language=context.language,
    ):
        runtime.stream_writer(event)
    return {}


async def _report(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """The report the model asked for, in place of an answer."""
    context = runtime.context
    if state.report_topic is None:  # pragma: no cover - only after a report was asked for
        return {}
    async for event in draft_report(
        state.report_topic,
        tools=context.tools,
        chat_model=context.chat_model,
        language=context.language,
    ):
        runtime.stream_writer(event)
    return {}


async def _summarize(state: State, runtime: Runtime[Context]) -> dict[str, object]:
    """The summary the model asked for, in place of an answer."""
    context = runtime.context
    if state.summary_of is None:  # pragma: no cover - only after a summary was asked for
        return {}
    async for event in summarize_document(
        state.summary_of,
        tools=context.tools,
        chat_model=context.chat_model,
        language=context.language,
        chat_model_name=context.chat_model_name,
    ):
        runtime.stream_writer(event)
    return {}


@cache
def build_graph(mode: AgentMode) -> CompiledStateGraph[State, Context, State, State]:
    """The graph of one mode. It holds no state: one serves every question."""
    graph = StateGraph(State, context_schema=Context)
    graph.add_node("answer", _answer)
    graph.add_edge("answer", END)
    match mode:
        case "tools":
            graph.add_node("choose", _choose)
            graph.add_node("use_tools", _use_tools)
            graph.add_node("report", _report)
            graph.add_edge("report", END)
            graph.add_node("summarize", _summarize)
            graph.add_edge("summarize", END)
            graph.add_edge(START, "choose")
            graph.add_conditional_edges("choose", _after_choice)
            graph.add_conditional_edges("use_tools", _after_tools)
        case "router":
            graph.add_node("search", _search)
            graph.add_node("route", _route)
            graph.add_edge(START, "search")
            graph.add_edge("search", "route")
            graph.add_edge("route", "answer")
    return graph.compile()


async def answer_question(
    question: str,
    *,
    session: AsyncSession,
    embedder: Embedder,
    reranker: Reranker,
    chat_model: BaseChatModel,
    threshold: float,
    name_threshold: float,
    configurations: FullTextConfigurations,
    mode: AgentMode,
    history: Sequence[PastTurn] = (),
    chat_model_name: str | None = None,
) -> AsyncIterator[AnswerEvent]:
    """
    Answer one question from the corpus, as events of the stream contract.

    `threshold` is the re-ranker score at least one passage must reach for
    the answer model to be asked at all; `name_threshold` the score one
    must reach for its document to be the one a summary request named.
    `configurations` are the full-text
    configurations the settings name; `mode` how the agent uses its tools.

    `history` is the conversation's earlier turns, oldest first, when the
    question is a follow-up. It is then rewritten into a standalone question
    (`standalone_question`) before anything is searched, and everything after
    works from that; the answer is still in the follow-up's language.

    `chat_model_name` is the chat model as the summary cache keys it
    (`chat_model_name` in ``app.answering.chat_model``). None: a summary is
    neither read from the cache nor kept in it.

    Never raises for a failure of the database, the embedder, the re-ranker
    or the model: the failure is logged and the stream ends with an `error`
    event.
    """
    found = Found()
    tools = Tools(
        session=session,
        embedder=embedder,
        reranker=reranker,
        threshold=threshold,
        name_threshold=name_threshold,
        configurations=configurations,
        found=found,
    )
    try:
        language = question_language(question)
        if history:
            language = follow_up_language(question, history)
            question, usage = await standalone_question(question, history, chat_model)
            found.usages.append(usage)
        context = Context(
            question=question,
            chat_model=chat_model,
            threshold=threshold,
            tools=tools,
            mode=mode,
            language=language,
            chat_model_name=chat_model_name,
        )
        start = State(messages=build_agent_messages(question) if mode == "tools" else [])
        async for event in build_graph(mode).astream(start, context=context, stream_mode="custom"):
            # Only what the steps write is streamed, and they write only these.
            if isinstance(event, _EVENTS):
                yield event
    except StoppedShortError as stopped:
        logger.error("The chat model stopped before finishing its answer: %s", stopped)
        yield ErrorEvent(message=FAILED)
    except Exception:
        # Whatever failed, the caller is mid-stream: it gets an event it can
        # show, and the reason goes to the log.
        logger.exception("Answering a question failed")
        yield ErrorEvent(message=FAILED)
