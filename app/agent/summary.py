"""
`summarize_document`: a summary of one document, every sentence cited to
its page, as the events of the stream contract.

1. **The document.** What the person called it is searched (a `searching`
   status); the document of the best passage at the document-name
   threshold (`FASTAPI_DOCUMENT_NAME_THRESHOLDS`, higher than a question's)
   is the one summarised. None at it is a refusal, and no model is
   asked.
2. **The cache.** A summary of that document already written by this chat
   model in this language is sent as it was, without asking the model.
3. **Notes, page by page.** Every chunk of the document, in reading order,
   gets a passage handle. Whole pages (a spreadsheet's sheets), in order,
   are put into runs of at most `RUN_CHARACTERS`, so that a run fits the
   local model's context; a page is never split. For each run, a
   `summarizing` status with how many pages have been read of how many,
   then the model writes notes, each sentence naming the handles it rests
   on (`NOTES_SCHEMA`). A handle not shown for its run is dropped, and a
   note left with none is not kept. Once every page is read, a last
   `summarizing` status with `done` equal to `total`.
4. **The summary.** The notes are shown under the handles they cite: each
   handle holds the notes that rest on its passage. Notes longer than
   `RUN_CHARACTERS` are first condensed the same way, a run of handles at a
   time. The summary is then written and checked by the answering step,
   `answer_from_passages`, as an answer is (ADR 2): a handle not shown is
   stripped, a sentence left without one is retried once, then refused. A
   citation is of the document's own passage under the handle, its page
   and its text, never of the notes.

A summary that is not a refusal is kept in the cache (``app.agent.models``)
by document, chat model and language, before its `final` is sent; if
keeping it fails, the `final` is sent all the same. Re-ingesting the
document clears it; a cached summary whose chunks are gone is not served.
"""

import logging
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, replace

from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ValidationError
from sqlalchemy import func
from sqlalchemy.dialects.postgresql import insert
from sqlmodel import col, select

from app.agent.models import Summary
from app.agent.prompt import NOTES_SCHEMA, build_notes_messages, build_summary_messages
from app.agent.tools import Tools
from app.answering.events import (
    AnswerEvent,
    Citation,
    CitationEvent,
    FinalEvent,
    Sentence,
    StatusEvent,
    TokenEvent,
    Usage,
)
from app.answering.prompt import LANGUAGE_NAMES
from app.answering.refusal import Language, refusal
from app.answering.service import (
    Reply,
    StoppedShortError,
    answer_from_passages,
    make_handles,
    total_usage,
)
from app.ingestion.models import Chunk
from app.retrieval.service import PageLocation, Passage, document_passages, retrieve

logger = logging.getLogger(__name__)

# How much of the document one call is shown, in characters: a run of whole
# pages, or of notes. With the instructions and the reply this fits the
# local model's context (`LOCAL_CONTEXT_TOKENS`) in Arabic too. A single
# page longer than this is shown whole, on its own.
RUN_CHARACTERS = 12_000

# How many times notes are condensed before the summary is written from
# them as they are: each round shortens them, and a model that does not
# must not loop.
MAX_CONDENSE_ROUNDS = 3

# What one summary may cost, whatever the document: a call per run of
# pages. 40 runs is about 480,000 characters, more than three times the
# longest document of the corpus; a longer one is refused unread, as a
# summary that is not kept would be read again on every request.
MAX_SUMMARY_RUNS = 40


@dataclass(frozen=True)
class Note:
    """One sentence of notes, and the handles shown for its run that it rests on."""

    text: str
    handles: list[str]


class _ModelNote(BaseModel):
    text: str
    handles: list[str]


class _ModelNotes(BaseModel):
    """The model's notes, as NOTES_SCHEMA describes them."""

    sentences: list[_ModelNote]


async def _find(tools: Tools, named: str) -> str | None:
    """
    The document of the best passage the name finds at the name threshold,
    if any. Not the question threshold: tuned to let questions through, it
    lets through a name that matches no document.
    """
    passages = await retrieve(
        tools.session, tools.embedder, tools.reranker, named, configurations=tools.configurations
    )
    return next(
        (passage.document_id for passage in passages if passage.score >= tools.name_threshold), None
    )


def pages(passages: Mapping[str, Passage]) -> list[list[str]]:
    """The handles of each page (or sheet), in reading order."""
    grouped: dict[tuple[str, object], list[str]] = {}
    for handle, passage in passages.items():
        location = passage.location
        place = (
            ("page", location.number)
            if isinstance(location, PageLocation)
            else ("sheet", location.sheet)
        )
        grouped.setdefault(place, []).append(handle)
    return list(grouped.values())


def runs(groups: Sequence[list[str]], sizes: Mapping[str, int]) -> list[list[list[str]]]:
    """
    The groups of handles (pages), in order, put into runs of at most
    RUN_CHARACTERS. A group is never split: one longer than that is a run
    of its own.
    """
    packed: list[list[list[str]]] = []
    length = 0
    for group in groups:
        size = sum(sizes[handle] for handle in group)
        if packed and length + size <= RUN_CHARACTERS:
            packed[-1].append(group)
            length += size
        else:
            packed.append([group])
            length = size
    return packed


async def _notes(
    shown: Mapping[str, Passage],
    language: Language,
    chat_model: BaseChatModel,
    usages: list[Usage | None],
) -> list[Note]:
    """The model's notes on what it was shown, each resting on a handle shown."""
    reply = Reply()
    structured = chat_model.with_structured_output(NOTES_SCHEMA, method="json_schema")
    latest: object = None
    messages = build_notes_messages(shown, LANGUAGE_NAMES[language])
    async for partial in structured.astream(messages, config={"callbacks": [reply]}):
        latest = partial
    if (reason := reply.stopped_short()) is not None:
        # The last note may be missing its handles.
        raise StoppedShortError(reason)
    usages.append(reply.usage())
    try:
        written = _ModelNotes.model_validate(latest).sentences
    except ValidationError:
        logger.warning("The chat model's summary notes were not notes: %r", latest)
        return []
    notes: list[Note] = []
    for note in written:
        text = " ".join(note.text.split())
        # A handle not shown for this run is dropped, however plausible.
        handles = list(dict.fromkeys(handle for handle in note.handles if handle in shown))
        if text and handles:
            notes.append(Note(text=text, handles=handles))
    return notes


def under_handles(notes: Sequence[Note], passages: Mapping[str, Passage]) -> dict[str, Passage]:
    """
    The notes as passages: each handle a note cites, in the document's
    order, holding every note that rests on it.
    """
    held: dict[str, list[str]] = {}
    for note in notes:
        for handle in note.handles:
            held.setdefault(handle, []).append(note.text)
    return {
        handle: replace(passage, text=" ".join(held[handle]))
        for handle, passage in passages.items()
        if handle in held
    }


async def _condensed(
    notes: list[Note],
    passages: Mapping[str, Passage],
    language: Language,
    chat_model: BaseChatModel,
    usages: list[Usage | None],
) -> dict[str, Passage]:
    """The notes under their handles, condensed until they fit one call or rounds run out."""
    shown = under_handles(notes, passages)
    for _ in range(MAX_CONDENSE_ROUNDS):
        sizes = {handle: len(passage.text) for handle, passage in shown.items()}
        if sum(sizes.values()) <= RUN_CHARACTERS:
            break
        condensed: list[Note] = []
        for run in runs([[handle] for handle in shown], sizes):
            part = {handle: shown[handle] for [handle] in run}
            condensed += await _notes(part, language, chat_model, usages)
        shown = under_handles(condensed, passages)
    return shown


# --- the cache ---------------------------------------------------------------


async def _cached(
    tools: Tools, document_id: str, chat_model: str, language: Language, usages: list[Usage | None]
) -> list[AnswerEvent] | None:
    """
    The events of the cached summary, if there is one whose chunks are all
    still there.
    """
    session = tools.session
    summary = (
        await session.exec(
            select(Summary).where(
                col(Summary.document_id) == document_id,
                col(Summary.chat_model) == chat_model,
                col(Summary.language) == language,
            )
        )
    ).first()
    events: list[AnswerEvent] | None = None
    if summary is not None:
        present = (
            await session.exec(select(func.count()).where(col(Chunk.id).in_(summary.chunk_ids)))
        ).one()
        # One whose chunks are gone was written from text re-ingestion has
        # since replaced.
        if present == len(set(summary.chunk_ids)):
            # Read before the rollback, which expires the row.
            events = _replay(summary, usages)
    await session.rollback()
    return events


def _replay(summary: Summary, usages: list[Usage | None]) -> list[AnswerEvent] | None:
    """A cached summary as the events it was sent as; None if it no longer parses."""
    try:
        sentences = [Sentence.model_validate(sentence) for sentence in summary.sentences]
        citations = {
            citation.handle: citation
            for citation in (Citation.model_validate(c) for c in summary.citations)
        }
    except ValidationError:
        logger.warning("A cached summary of %s no longer parses", summary.document_id)
        return None
    events: list[AnswerEvent] = [StatusEvent(step="answering")]
    for position, sentence in enumerate(sentences):
        events.append(TokenEvent(text=(" " if position else "") + sentence.text))
        events.extend(
            CitationEvent(**citations[handle].model_dump())
            for handle in sentence.handles
            if handle in citations
        )
    events.append(
        FinalEvent(
            refusal=False,
            answer=summary.answer,
            sentences=sentences,
            citations=list(citations.values()),
            usage=total_usage(usages),
        )
    )
    return events


async def _keep(
    tools: Tools,
    document_id: str,
    chat_model: str,
    language: Language,
    final: FinalEvent,
    passages: Mapping[str, Passage],
) -> None:
    """Keep the summary, replacing one under the same key."""
    values = {
        "document_id": document_id,
        "chat_model": chat_model,
        "language": language,
        "answer": final.answer,
        "sentences": [sentence.model_dump(mode="json") for sentence in final.sentences],
        "citations": [citation.model_dump(mode="json") for citation in final.citations],
        "chunk_ids": sorted({passages[citation.handle].chunk_id for citation in final.citations}),
    }
    statement = insert(Summary).values(values)
    statement = statement.on_conflict_do_update(
        constraint="summary_once_per_key",
        set_={key: statement.excluded[key] for key in values} | {"created_at": func.now()},
    )
    connection = await tools.session.connection()
    await connection.execute(statement)
    await tools.session.commit()


# --- the summary -------------------------------------------------------------


async def summarize_document(
    named: str,
    *,
    tools: Tools,
    chat_model: BaseChatModel,
    language: Language,
    chat_model_name: str | None,
) -> AsyncIterator[AnswerEvent]:
    """
    A summary in `language` of the document `named` names: `searching`,
    a `summarizing` status for each run of pages, `answering`, each
    sentence's `token` and `citation` events, and a `final`. Or a refusal,
    when no document is found, the document is longer than
    MAX_SUMMARY_RUNS runs, or nothing in it can be summarised.

    `chat_model_name` is the cache's key for the chat model; None neither
    reads nor keeps a cached summary. Model calls are added to
    `tools.found.usages`, which the `final` totals. Raises
    `StoppedShortError` for a reply cut off, and what the model and the
    database raise.
    """
    usages = tools.found.usages
    yield StatusEvent(step="searching")
    document_id = await _find(tools, named)
    if document_id is None:
        # As refusal layer one: no document is close enough to the name.
        yield refusal(language, total_usage(usages))
        return

    if chat_model_name is not None:
        events = await _cached(tools, document_id, chat_model_name, language, usages)
        if events is not None:
            for event in events:
                yield event
            return

    passages = make_handles(await document_passages(tools.session, document_id))
    grouped = pages(passages)
    sizes = {handle: len(passage.text) for handle, passage in passages.items()}
    packed = runs(grouped, sizes)
    if len(packed) > MAX_SUMMARY_RUNS:
        logger.warning(
            "Not summarising %s: %d runs of pages, more than %d",
            document_id,
            len(packed),
            MAX_SUMMARY_RUNS,
        )
        yield refusal(language, total_usage(usages))
        return
    notes: list[Note] = []
    read = 0
    for run in packed:
        yield StatusEvent(step="summarizing", done=read, total=len(grouped))
        shown = {handle: passages[handle] for page in run for handle in page}
        notes += await _notes(shown, language, chat_model, usages)
        read += len(run)
    # Every page is read; long notes are condensed before the summary.
    yield StatusEvent(step="summarizing", done=read, total=len(grouped))

    shown = await _condensed(notes, passages, language, chat_model, usages)
    # With no notes nothing is shown, and the answering step refuses
    # without asking the model.
    async for event in answer_from_passages(
        named,
        shown,
        chat_model,
        threshold=tools.threshold,
        usages=usages,
        language=language,
        messages=build_summary_messages(shown, LANGUAGE_NAMES[language]),
        citing=passages,
    ):
        if isinstance(event, FinalEvent) and not event.refusal and chat_model_name is not None:
            # Before the `final` is sent: the caller writes to the same
            # session once it has it.
            try:
                await _keep(tools, document_id, chat_model_name, language, event, passages)
            except Exception:
                # The cache saves work; a summary that passed its checks is
                # still sent without it.
                logger.exception("Keeping the summary of %s failed", document_id)
                await tools.session.rollback()
        yield event
