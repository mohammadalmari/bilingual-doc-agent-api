"""
Scoring one eval item, and a run of them.

An item is asked of the agent the API uses, `answer_question`, with the
run's models, settings and agent mode, and scored from the events it gives
back. Retrieval recall at k comes from the retrieval function that
answering calls, asked the same question on its own.

A follow-up item's previous question is asked first, unscored; the
follow-up is then asked with that turn as its conversation, as the API asks
one. Its retrieval recall is not scored: the follow-up as written is not
what is searched, and the standalone question it is rewritten into is the
agent's.

An answer-only run (`Run.answer_only`) leaves the agent out: retrieval's
passages for the question go straight to the answering step, and the chat
model is asked for nothing but the answer (and, for a follow-up, the
standalone question). No tool is offered and no route asked for. It is how
a model whose tool calling is not to be relied on is scored on answering
alone.

Items run one after another, so that one item's latency is not another's
wait.
"""

import logging
import time
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass

from langchain_core.language_models import BaseChatModel
from sqlalchemy import text
from sqlmodel.ext.asyncio.session import AsyncSession

from app.agent.graph import answer_question
from app.agent.rewrite import PastTurn, follow_up_language, standalone_question
from app.answering.events import (
    AnswerEvent,
    Citation,
    ErrorEvent,
    FinalEvent,
    PageLocator,
    StatusEvent,
    Usage,
)
from app.answering.refusal import question_language
from app.answering.service import answer_from_passages, make_handles, snippet
from app.core.database import SessionFactory
from app.core.settings.models import AgentMode
from app.evals.dataset import EvalItem, PageSource, Place, SheetSource
from app.evals.judge import Judge
from app.evals.prices import Price
from app.evals.report import ItemResult, ItemScores
from app.evals.scores import precision, recall
from app.ingestion.embedder import Embedder
from app.ingestion.text import FullTextConfigurations
from app.retrieval.reranker import Reranker
from app.retrieval.service import PageLocation, Passage, retrieve
from app.tables.rows import SheetNotFoundError, TableRows, sheet_rows

logger = logging.getLogger(__name__)

_CHUNKS_ON_PAGE = text(
    """
    SELECT chunk.text
    FROM chunk
    JOIN page ON page.id = chunk.page_id
    WHERE page.document_id = :document_id AND page.number = :page
    """
)


@dataclass(frozen=True)
class Run:
    """What every item of one run is answered and scored with."""

    sessions: SessionFactory
    embedder: Embedder
    reranker: Reranker
    chat_model: BaseChatModel
    threshold: float
    # What a summary's document name must score: `document_name_threshold`.
    name_threshold: float
    configurations: FullTextConfigurations
    # How the agent uses its tools.
    mode: AgentMode
    judge: Judge
    price: Price
    # How many of retrieval's passages count for retrieval recall.
    k: int
    # Answer from retrieval's passages with no agent: `mode` is not used.
    answer_only: bool = False


def _place(citation: Citation) -> Place:
    locator = citation.locator
    if isinstance(locator, PageLocator):
        return PageSource(document=citation.document_id, page=locator.page)
    return SheetSource(document=citation.document_id, sheet=locator.sheet)


def _passage_place(passage: Passage) -> Place:
    location = passage.location
    if isinstance(location, PageLocation):
        return PageSource(document=passage.document_id, page=location.number)
    return SheetSource(document=passage.document_id, sheet=location.sheet)


def _distinct(places: Sequence[Place]) -> list[Place]:
    return list(dict.fromkeys(places))


# The most cited rows of a sheet the judge is shown. A total cites the whole
# table; its figure is in the snippet, and the rows are only context.
SUPPORT_ROWS = 100


def _rows_text(found: TableRows) -> str:
    """The cited rows as the judge reads them, one line each under the headers."""
    headers = [column.header or column.name for column in found.table.columns]
    lines = [f'Rows {found.first_row} to {found.last_row} of sheet "{found.table.sheet}":']
    lines.append(" | ".join(["row", *headers]))
    lines.extend(
        " | ".join([str(number), *("" if value is None else str(value) for value in values)])
        for number, values in found.rows
    )
    if found.truncated:
        lines.append("…")
    return "\n".join(lines)


async def _passage_text(run: Run, citation: Citation) -> str | None:
    """
    The whole passage a citation stands for. A citation carries the start of
    its passage, not its text, so the passage is found among the chunks of
    the cited page by that start.

    A sheet's passage is what a query returned, which is not stored. The
    support check reads the start the citation carries (the computed figure,
    or where the rows came from) and the cited rows themselves, read again
    from the table: the snippet alone holds about one row.
    """
    locator = citation.locator
    if not isinstance(locator, PageLocator):
        async with run.sessions() as session:
            try:
                found = await sheet_rows(
                    session,
                    citation.document_id,
                    locator.sheet,
                    locator.first_row,
                    locator.last_row,
                    limit=SUPPORT_ROWS,
                )
            except SheetNotFoundError:
                return None
        return f"{citation.snippet}\n\n{_rows_text(found)}"
    async with run.sessions() as session:
        connection = await session.connection()
        texts = await connection.scalars(
            _CHUNKS_ON_PAGE,
            {"document_id": citation.document_id, "page": locator.page},
        )
    return next((text_ for text_ in texts if snippet(text_) == citation.snippet), None)


async def _support(run: Run, final: FinalEvent) -> float | None:
    """The share of (sentence, cited passage) pairs whose passage backs the sentence."""
    citations = {citation.handle: citation for citation in final.citations}
    verdicts: list[float] = []
    for sentence in final.sentences:
        for handle in sentence.handles:
            try:
                passage = await _passage_text(run, citations[handle])
            except Exception as failure:
                # Named, so that a database failure is not read as the judge's.
                raise RuntimeError(f"reading the cited passage failed: {failure}") from failure
            # Not found: the corpus changed under the run. Nothing backs
            # the sentence that the judge could be shown.
            if passage is None:
                verdicts.append(0.0)
                continue
            verdicts.append((await run.judge.support(sentence.text, passage)).score)
    return sum(verdicts) / len(verdicts) if verdicts else None


async def _ask(run: Run, item: EvalItem) -> tuple[FinalEvent | ErrorEvent, bool, float]:
    """
    The answer's last event, whether the chat model was asked, and the
    seconds taken. For a follow-up, those of the follow-up alone.
    """
    history: list[PastTurn] = []
    if item.previous is not None:
        before, asked, elapsed = await _answer(run, item.previous, [])
        if isinstance(before, ErrorEvent):
            # The time and the model's calls it took are the item's.
            failed = ErrorEvent(message=f"the previous question failed: {before.message}")
            return failed, asked, elapsed
        history = [PastTurn(question=item.previous, answer=before.answer)]
    return await _answer(run, item.question, history)


async def answer_only(
    run: Run, session: AsyncSession, question: str, history: Sequence[PastTurn]
) -> AsyncIterator[AnswerEvent]:
    """
    The answer with no agent: the question (a follow-up rewritten first, as
    the agent does) searched as it is, and its passages answered from.
    Ends in an `error` event, not an exception, as `answer_question` does.
    """
    usages: list[Usage | None] = []
    try:
        language = question_language(question)
        if history:
            language = follow_up_language(question, history)
            question, usage = await standalone_question(question, history, run.chat_model)
            usages.append(usage)
        passages = await retrieve(
            session, run.embedder, run.reranker, question, configurations=run.configurations
        )
        async for event in answer_from_passages(
            question,
            make_handles(passages),
            run.chat_model,
            threshold=run.threshold,
            usages=usages,
            language=language,
        ):
            yield event
    except Exception as failure:
        # The run goes on to the next item; the reason is in the log and
        # the item's error.
        logger.exception("Answering without the agent failed")
        yield ErrorEvent(message=f"answering failed: {type(failure).__name__}: {failure}")


def _events(
    run: Run, session: AsyncSession, question: str, history: list[PastTurn]
) -> AsyncIterator[AnswerEvent]:
    if run.answer_only:
        return answer_only(run, session, question, history)
    return answer_question(
        question,
        session=session,
        embedder=run.embedder,
        reranker=run.reranker,
        chat_model=run.chat_model,
        threshold=run.threshold,
        name_threshold=run.name_threshold,
        configurations=run.configurations,
        mode=run.mode,
        history=history,
    )


async def _answer(
    run: Run, question: str, history: list[PastTurn]
) -> tuple[FinalEvent | ErrorEvent, bool, float]:
    # With free tool choice the model is asked before anything else, and a
    # follow-up is rewritten by it first.
    asked_model = (run.mode == "tools" and not run.answer_only) or bool(history)
    last: FinalEvent | ErrorEvent | None = None
    started = time.perf_counter()
    async with run.sessions() as session:
        async for event in _events(run, session, question, history):
            # Writing a table's query is a call of the model too.
            if isinstance(event, StatusEvent) and event.step in ("querying", "answering"):
                asked_model = True
            elif isinstance(event, FinalEvent | ErrorEvent):
                last = event
    elapsed = time.perf_counter() - started
    if last is None:
        raise RuntimeError("The answering function ended without a final or an error event")
    return last, asked_model, elapsed


def _as_asked(item: EvalItem) -> str:
    """
    The question as the judge reads it: a follow-up after the question it
    follows, without which "And what did Jordan do?" has no subject.
    """
    if item.previous is None:
        return item.question
    return f"{item.previous}\n\nThen, as a follow-up: {item.question}"


async def _retrieved(run: Run, item: EvalItem) -> list[Place]:
    """The places of the top k passages retrieval gives the item's question."""
    async with run.sessions() as session:
        passages = await retrieve(
            session,
            run.embedder,
            run.reranker,
            item.question,
            configurations=run.configurations,
            limit=run.k,
        )
    return _distinct([_passage_place(passage) for passage in passages])


def _tokens(final: FinalEvent | None, asked_model: bool) -> tuple[int | None, int | None]:
    """
    The answer's input and output tokens: none for a question refused before
    the model was asked, unknown for a model that reported no counts.
    """
    if final is not None and final.usage is not None:
        return final.usage.input_tokens, final.usage.output_tokens
    return (None, None) if asked_model else (0, 0)


async def score_item(run: Run, item: EvalItem) -> ItemResult:
    """
    Ask one item's question and score the answer. A failure of the
    harness's own retrieval call or of the judge is the item's error, as an
    answer that ended in one is: the run goes on, and is reported as failed.
    """
    problems: list[str] = []
    # Retrieval first: on the first item this loads the embedding model and
    # the re-ranker, which is then not counted in the answer's latency.
    retrieved: list[Place] | None = None
    try:
        if not item.follow_up:
            retrieved = await _retrieved(run, item)
    except Exception as failure:
        logger.exception("Retrieval for eval item %s failed", item.id)
        problems.append(f"retrieval failed: {failure}")

    last, asked_model, latency = await _ask(run, item)
    final = last if isinstance(last, FinalEvent) else None
    if isinstance(last, ErrorEvent):
        problems.insert(0, last.message)
    input_tokens, output_tokens = _tokens(final, asked_model)
    refused = final is not None and final.refusal
    cited = _distinct([_place(citation) for citation in final.citations]) if final else []
    retrieval_recall = (
        recall(item.expected_sources, retrieved)
        if retrieved is not None and not item.refusal
        else None
    )

    correctness_reason: str | None = None
    if item.refusal:
        scores = ItemScores(
            answer_correctness=None,
            citation_recall=None,
            citation_precision=None,
            support=None,
            retrieval_recall_at_k=None,
            refusal_correct=refused,
        )
    elif final is None or final.refusal:
        # Nothing to judge: an answerable question that got no answer.
        scores = ItemScores(
            answer_correctness=0.0,
            citation_recall=0.0,
            citation_precision=None,
            support=None,
            retrieval_recall_at_k=retrieval_recall,
            refusal_correct=False,
        )
    else:
        # Apart, so that a failed support check keeps the correctness
        # verdict, and the other way round.
        correctness: float | None = None
        support: float | None = None
        try:
            judgement = await run.judge.correctness(
                _as_asked(item), item.expected_answer, final.answer
            )
            correctness, correctness_reason = judgement.score, judgement.reason
        except Exception as failure:
            logger.exception("Judging the correctness of eval item %s failed", item.id)
            problems.append(f"judging correctness failed: {failure}")
        try:
            support = await _support(run, final)
        except Exception as failure:
            logger.exception("The support check of eval item %s failed", item.id)
            problems.append(f"support check failed: {failure}")
        scores = ItemScores(
            answer_correctness=correctness,
            citation_recall=recall(item.expected_sources, cited),
            citation_precision=precision(item.expected_sources, cited),
            support=support,
            retrieval_recall_at_k=retrieval_recall,
            refusal_correct=True,
        )

    return ItemResult(
        id=item.id,
        language=item.language,
        type=item.type,
        cross_language=item.cross_language,
        follow_up=item.follow_up,
        answer=final.answer if final is not None else "",
        refused=refused,
        error="; ".join(problems) or None,
        cited=cited,
        retrieved=retrieved or [],
        scores=scores,
        correctness_reason=correctness_reason,
        latency_seconds=latency,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cost_usd=(
            run.price.cost(input_tokens, output_tokens)
            if input_tokens is not None and output_tokens is not None
            else None
        ),
    )


async def run_items(run: Run, items: Sequence[EvalItem]) -> list[ItemResult]:
    """Score the items in order."""
    return [await score_item(run, item) for item in items]
