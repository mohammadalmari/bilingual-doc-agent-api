"""
`draft_report`: a report of several sections on a topic, every paragraph
cited, as the events of the stream contract.

The model plans the sections, a heading and a search for each
(`PLAN_SCHEMA`). Each search is run, a `searching` status apiece, and the
passages that reach the re-ranker threshold are kept under passage handles,
as any search's are. Then, under one `answering` status, each section is
written from its own passages only (`SECTION_SCHEMA`), paragraph by
paragraph, each paragraph naming the handles it rests on.

The model's output is untrusted, as an answer's is (ADR 2):

- a paragraph with no handle shown for its section is left out;
- a section left with no paragraph is left out, heading and all, and a
  section whose search found nothing close enough, or only passages an
  earlier section has, is not written at all;
- a report with no section left is a refusal, and when no search found
  anything close enough the writing model is not called;
- headings and paragraphs are flattened to one line each, with no `#` at
  the start, and a paragraph's opening block mark (a fence, a list item,
  a quote) is escaped in the Markdown, so that the model's text cannot add
  headings or other structure of its own. `sentences` keep the text as
  written.

A paragraph is streamed once it is whole and its handles have been checked,
so nothing streamed is taken back: the `token` events, joined, are the
report's Markdown, which `final` repeats with the report's sections.
"""

import logging
import re
from collections.abc import AsyncIterator, Mapping
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ValidationError

from app.agent.prompt import (
    PLAN_SCHEMA,
    SECTION_SCHEMA,
    build_plan_messages,
    build_section_messages,
)
from app.agent.tools import MAX_SEARCH_CHARACTERS, Found, Tools
from app.answering.events import (
    AnswerEvent,
    Citation,
    CitationEvent,
    FinalEvent,
    Report,
    ReportSection,
    Sentence,
    StatusEvent,
    TokenEvent,
    Usage,
)
from app.answering.prompt import LANGUAGE_NAMES
from app.answering.refusal import Language, refusal
from app.answering.service import Reply, StoppedShortError, cite, total_usage
from app.retrieval.service import Passage, retrieve

logger = logging.getLogger(__name__)

# What one report may cost, whatever the model plans: a search and a
# writing call per section, and a few passages each, so that one section
# fits the local model's context. A report keeps its passages apart from
# the model's searches, up to MAX_SECTIONS * PASSAGES_PER_SECTION.
MAX_SECTIONS = 5
PASSAGES_PER_SECTION = 3
MAX_HEADING_CHARACTERS = 120


@dataclass(frozen=True)
class PlannedSection:
    heading: str
    search: str


class _ModelPlannedSection(BaseModel):
    heading: str
    search: str


class _ModelPlan(BaseModel):
    """The model's plan, as PLAN_SCHEMA describes it."""

    sections: list[_ModelPlannedSection]


class _ModelParagraph(BaseModel):
    text: str
    handles: list[str]


class _ModelSection(BaseModel):
    """The model's section, as SECTION_SCHEMA describes it."""

    paragraphs: list[_ModelParagraph]


# `#` marks and the space between them, at the start of a line.
_HEADING_MARKS = re.compile(r"^[#\s]+")

# What opens a Markdown block at the start of a line, other than a heading:
# a fence, a quote, a table row, an HTML block (which runs to the end of the
# report if never closed), an underline, a rule, a list item, and a
# numbered item (`1.`, `12)`, in either script's digits). `**bold**` or
# `-5` opens none and is left as it is.
_BLOCK_MARK = re.compile(r"^(?:[`~>|<=]|(?:[-*_]\s*){3,}$|[-+*](?=\s|$)|(\d+)([.)])(?=\s|$))")


def one_line(text: str) -> str:
    """
    The model's text as one line of prose: no line breaks, and no `#` at
    its start, so that it cannot open a heading or a second paragraph in
    the report's Markdown.
    """
    return _HEADING_MARKS.sub("", " ".join(text.split()))


def markdown_line(line: str) -> str:
    """
    A paragraph's line as the report's Markdown writes it: a mark that would
    open a block of its own at its start (a code fence that never closes, a
    list, a quote) escaped, so that the line stays a paragraph.
    """
    opening = _BLOCK_MARK.match(line)
    if opening is None:
        return line
    if opening.group(1) is not None:
        number, mark = opening.group(1), opening.group(2)
        return f"{number}\\{mark}{line[opening.end() :]}"
    return "\\" + line


def planned_sections(plan: object, topic: str) -> list[PlannedSection]:
    """
    The sections of the model's plan that can be used, at most
    MAX_SECTIONS, each heading once. A plan with none is one section on the
    topic, searched as the topic.
    """
    sections: list[PlannedSection] = []
    try:
        planned = _ModelPlan.model_validate(plan).sections
    except ValidationError:
        logger.warning("The chat model's report plan was not one: %r", plan)
        planned = []
    for section in planned:
        heading = one_line(section.heading)[:MAX_HEADING_CHARACTERS].strip()
        search = section.search.strip()
        if not heading or not search or len(search) > MAX_SEARCH_CHARACTERS:
            continue
        if any(heading == kept.heading for kept in sections):
            continue
        sections.append(PlannedSection(heading=heading, search=search))
        if len(sections) == MAX_SECTIONS:
            break
    if not sections:
        heading = one_line(topic)[:MAX_HEADING_CHARACTERS].strip() or topic
        sections.append(PlannedSection(heading=heading, search=topic))
    return sections


async def _plan(
    topic: str, language: Language, chat_model: BaseChatModel, usages: list[Usage | None]
) -> list[PlannedSection]:
    reply = Reply()
    structured = chat_model.with_structured_output(PLAN_SCHEMA, method="json_schema")
    latest: object = None
    messages = build_plan_messages(topic, LANGUAGE_NAMES[language])
    async for partial in structured.astream(messages, config={"callbacks": [reply]}):
        latest = partial
    if (reason := reply.stopped_short()) is not None:
        raise StoppedShortError(reason)
    usages.append(reply.usage())
    return planned_sections(latest, topic)


async def _search(
    tools: Tools, found: Found, section: PlannedSection, taken: set[str]
) -> dict[str, Passage]:
    """
    A section's search: the passages close enough to it, under their
    handles in the report's `found`, leaving out those an earlier section
    has (`taken`, which this adds to). Two sections written from one
    passage say the same thing twice.
    """
    passages = await retrieve(
        tools.session,
        tools.embedder,
        tools.reranker,
        section.search,
        configurations=tools.configurations,
    )
    kept: dict[str, Passage] = {}
    for passage in passages:
        if len(kept) == PASSAGES_PER_SECTION:
            break
        if passage.score < tools.threshold:
            continue
        if (
            handle := found.add(passage)
        ) is None:  # pragma: no cover - the limit fits every section
            break
        if handle in taken:
            continue
        taken.add(handle)
        kept[handle] = passage
    return kept


class _ReportInProgress:
    """The report as it is written: its Markdown so far, its sections, its citations."""

    def __init__(self) -> None:
        self.markdown = ""
        self.sections: list[ReportSection] = []
        self.citations: dict[str, Citation] = {}

    def paragraph(
        self, heading: str, text: object, handles: object, passages: Mapping[str, Passage]
    ) -> list[AnswerEvent]:
        """The events of one finished paragraph, or none if it is not cited or empty."""
        if not isinstance(text, str) or not (written := one_line(text)):
            return []
        shown: list[str] = []
        for handle in handles if isinstance(handles, list) else []:
            # A handle not shown for this section is dropped, however
            # plausible it looks.
            if isinstance(handle, str) and handle in passages and handle not in shown:
                shown.append(handle)
        if not shown:
            return []
        if not self.sections or self.sections[-1].heading != heading:
            opening = f"\n\n## {heading}\n\n" if self.sections else f"## {heading}\n\n"
            self.sections.append(ReportSection(heading=heading, paragraphs=[]))
        else:
            opening = "\n\n"
        self.sections[-1].paragraphs.append(Sentence(text=written, handles=shown))
        added = opening + markdown_line(written)
        self.markdown += added
        events: list[AnswerEvent] = [TokenEvent(text=added)]
        for handle in shown:
            citation = cite(handle, passages[handle])
            self.citations.setdefault(handle, citation)
            events.append(CitationEvent(**citation.model_dump()))
        return events


async def _write(
    topic: str,
    section: PlannedSection,
    passages: Mapping[str, Passage],
    language: Language,
    chat_model: BaseChatModel,
    report: _ReportInProgress,
    usages: list[Usage | None],
) -> AsyncIterator[AnswerEvent]:
    """One section's paragraphs, each streamed once it is whole and checked."""
    reply = Reply()
    structured = chat_model.with_structured_output(SECTION_SCHEMA, method="json_schema")
    messages = build_section_messages(topic, section.heading, passages, LANGUAGE_NAMES[language])
    finished = 0
    latest: object = None
    async for latest in structured.astream(messages, config={"callbacks": [reply]}):
        paragraphs = latest.get("paragraphs") if isinstance(latest, dict) else None
        if not isinstance(paragraphs, list):
            continue
        # Every paragraph but the last is whole: the next one has begun.
        for written in paragraphs[finished : len(paragraphs) - 1]:
            finished += 1
            if isinstance(written, dict):
                for event in report.paragraph(
                    section.heading, written.get("text"), written.get("handles"), passages
                ):
                    yield event
    if (reason := reply.stopped_short()) is not None:
        # The last paragraph may be missing its handles.
        raise StoppedShortError(reason)
    usages.append(reply.usage())
    try:
        complete = _ModelSection.model_validate(latest).paragraphs
    except ValidationError:
        logger.warning("The chat model's report section was not one: %r", latest)
        return
    for written in complete[finished:]:
        for event in report.paragraph(section.heading, written.text, written.handles, passages):
            yield event


async def draft_report(
    topic: str,
    *,
    tools: Tools,
    chat_model: BaseChatModel,
    language: Language,
) -> AsyncIterator[AnswerEvent]:
    """
    A report on `topic` in `language`: a `searching` status for each
    section's search, `answering`, each paragraph's `token` and `citation`
    events, and a `final` with the report. Or a refusal, when no section is
    supported.

    Its model calls are added to `tools.found.usages`, which the `final`
    totals. Raises `StoppedShortError` for a reply cut off, and what the
    model and the searches raise.
    """
    usages = tools.found.usages
    plan = await _plan(topic, language, chat_model, usages)
    # The report's own handles: what the model's searches kept before it
    # asked for the report is not cited, and does not take the room of
    # the report's passages. Its model calls still count.
    found = Found(usages=usages, limit=MAX_SECTIONS * PASSAGES_PER_SECTION)
    searched: list[tuple[PlannedSection, dict[str, Passage]]] = []
    taken: set[str] = set()
    for section in plan:
        yield StatusEvent(step="searching")
        searched.append((section, await _search(tools, found, section, taken)))
    # `retrieve` ends its transactions; this ends a catalogue read, if any,
    # so that no connection is held while the model writes.
    await tools.session.rollback()

    if not any(passages for _, passages in searched):
        # As refusal layer one: nothing found is close enough to write
        # from, so the writing model is not asked.
        yield refusal(language, total_usage(usages))
        return

    yield StatusEvent(step="answering")
    report = _ReportInProgress()
    for section, passages in searched:
        if not passages:
            continue
        async for event in _write(topic, section, passages, language, chat_model, report, usages):
            yield event

    if not report.sections:
        yield refusal(language, total_usage(usages))
        return
    yield FinalEvent(
        refusal=False,
        answer=report.markdown,
        sentences=[paragraph for section in report.sections for paragraph in section.paragraphs],
        citations=list(report.citations.values()),
        usage=total_usage(usages),
        report=Report(sections=report.sections),
    )
