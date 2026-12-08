"""
A run's results: the file a run writes, which the gate reads.

The format is these models as JSON. `format` says which version of it a
file is; a change that a reader of an older file would misread raises it.
Items are in the dataset's order and keyed by their stable id, so two runs
are compared question by question.

A score is None where it does not apply: on a refusal item every score but
`refusal_correct` (refusal items count only toward refusal accuracy), and
precision and support on an answer that cited nothing.
"""

from collections.abc import Sequence
from datetime import datetime
from typing import Literal

from pydantic import BaseModel

from app.answering.refusal import Language
from app.core.settings.models import AgentMode
from app.evals.dataset import ItemType, Place
from app.evals.scores import mean, percentile

FORMAT = 1


class ItemScores(BaseModel):
    """One item's scores, each from 0 to 1."""

    # From the judge: correct 1, partly correct 0.5, incorrect 0. A refused
    # or failed answer to an answerable item is 0, without asking the judge.
    answer_correctness: float | None
    # The share of expected sources the answer cited.
    citation_recall: float | None
    # The share of the places cited that were expected.
    citation_precision: float | None
    # The share of (sentence, cited passage) pairs the judge found the
    # passage backs.
    support: float | None
    # The share of expected sources among the top k passages retrieval
    # returned for the question.
    retrieval_recall_at_k: float | None
    # Whether the answer refused exactly when the item expects a refusal.
    refusal_correct: bool


class ItemResult(BaseModel):
    id: str
    language: Language
    type: ItemType
    cross_language: bool
    # Asked as a follow-up, after the item's previous question. Missing from
    # files written before follow-ups were scored, which had none.
    follow_up: bool = False
    # What the answering function ended with: its answer text, whether it
    # refused, or the error it gave instead.
    answer: str
    refused: bool
    error: str | None
    # Distinct places the answer cited, and the top k retrieval returned,
    # in order.
    cited: list[Place]
    retrieved: list[Place]
    scores: ItemScores
    # The judge's reason for the correctness score, when it was asked.
    correctness_reason: str | None
    # From asking to the last event, in seconds.
    latency_seconds: float
    # None when the chat model was asked but reported no counts. A question
    # refused before the model was asked used no tokens.
    input_tokens: int | None
    output_tokens: int | None
    cost_usd: float | None


class RunParameters(BaseModel):
    """What was run: enough to tell two runs' set-ups apart."""

    started_at: datetime
    dataset_sha256: str
    embedding_model: str
    reranker_model: str
    reranker_threshold: float
    chat_model: str
    # None in a run file from before the agent: the fixed path of then. None
    # too in an answer-only run, which has no agent.
    agent_mode: AgentMode | None = None
    # Answered from retrieval's passages with no agent: no tools, no route.
    # Missing from files written before there were such runs.
    answer_only: bool = False
    full_text_configuration_arabic: str
    full_text_configuration_english: str
    judge_model: str
    retrieval_k: int


class Summary(BaseModel):
    items: int
    answerable_items: int
    refusal_items: int
    errors: int
    # Means over the answerable items. Precision and support only over
    # those whose answer cited something.
    answer_correctness: float | None
    citation_recall: float | None
    citation_precision: float | None
    support: float | None
    retrieval_recall_at_k: float | None
    # The same, over the answerable items of each slice: questions in Arabic
    # and in English about a document in their own language, and
    # cross-language questions. Full-text search cannot help the last, so
    # they tell embedding models apart most. Missing from older files.
    retrieval_recall_at_k_arabic: float | None = None
    retrieval_recall_at_k_english: float | None = None
    retrieval_recall_at_k_cross_language: float | None = None
    # The share of all items where the answer refused exactly when it
    # should have; then the two ways to get it wrong, counted apart.
    refusal_accuracy: float
    refusal_items_refused: int
    answerable_items_refused: int
    latency_p50_seconds: float | None
    latency_p95_seconds: float | None
    # The mean over the items whose cost is known: all of them unless the
    # model reported no token counts.
    cost_per_question_usd: float | None
    total_cost_usd: float


class RunReport(BaseModel):
    format: Literal[1] = FORMAT
    parameters: RunParameters
    summary: Summary
    items: list[ItemResult]


def _retrieval_recall(
    items: Sequence[ItemResult], language: Language, *, cross_language: bool
) -> float | None:
    return mean(
        [
            item.scores.retrieval_recall_at_k
            for item in items
            if item.language == language and item.cross_language == cross_language
        ]
    )


def summarise(items: Sequence[ItemResult]) -> Summary:
    """The run's metrics from its items' scores."""
    answerable = [item for item in items if item.type != "refusal"]
    refusal_items = [item for item in items if item.type == "refusal"]
    latencies = [item.latency_seconds for item in items]
    costs = [item.cost_usd for item in items if item.cost_usd is not None]
    return Summary(
        items=len(items),
        answerable_items=len(answerable),
        refusal_items=len(refusal_items),
        errors=sum(item.error is not None for item in items),
        answer_correctness=mean([item.scores.answer_correctness for item in answerable]),
        citation_recall=mean([item.scores.citation_recall for item in answerable]),
        citation_precision=mean([item.scores.citation_precision for item in answerable]),
        support=mean([item.scores.support for item in answerable]),
        retrieval_recall_at_k=mean([item.scores.retrieval_recall_at_k for item in answerable]),
        retrieval_recall_at_k_arabic=_retrieval_recall(answerable, "ar", cross_language=False),
        retrieval_recall_at_k_english=_retrieval_recall(answerable, "en", cross_language=False),
        retrieval_recall_at_k_cross_language=mean(
            [item.scores.retrieval_recall_at_k for item in answerable if item.cross_language]
        ),
        refusal_accuracy=(
            sum(item.scores.refusal_correct for item in items) / len(items) if items else 0.0
        ),
        refusal_items_refused=sum(item.refused for item in refusal_items),
        answerable_items_refused=sum(item.refused for item in answerable),
        latency_p50_seconds=percentile(latencies, 0.50),
        latency_p95_seconds=percentile(latencies, 0.95),
        cost_per_question_usd=sum(costs) / len(costs) if costs else None,
        total_cost_usd=sum(costs),
    )


def describe(report: RunReport) -> str:
    """The run as a person reads it at the end of the command."""
    summary = report.summary

    def score(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.2f}"

    def seconds(value: float | None) -> str:
        return "n/a" if value is None else f"{value:.1f} s"

    lines = [
        f"{'item':<28} {'refused':<8} {'correct':>7} {'recall':>6} {'retrieval':>9} {'seconds':>7}",
    ]
    for item in report.items:
        refused = "error" if item.error is not None else ("yes" if item.refused else "no")
        lines.append(
            f"{item.id:<28} {refused:<8} {score(item.scores.answer_correctness):>7} "
            f"{score(item.scores.citation_recall):>6} "
            f"{score(item.scores.retrieval_recall_at_k):>9} {item.latency_seconds:>7.1f}"
        )
    cost = summary.cost_per_question_usd
    at_k = f"retrieval recall at {report.parameters.retrieval_k}"
    lines += [
        "",
        f"{summary.items} items: {summary.answerable_items} answerable, "
        f"{summary.refusal_items} refusals, {summary.errors} errors",
        f"answer correctness        {score(summary.answer_correctness)}",
        f"citation recall           {score(summary.citation_recall)}",
        f"citation precision        {score(summary.citation_precision)}",
        f"support check             {score(summary.support)}",
        f"{at_k:<25} {score(summary.retrieval_recall_at_k)} "
        f"(Arabic {score(summary.retrieval_recall_at_k_arabic)}, "
        f"English {score(summary.retrieval_recall_at_k_english)}, "
        f"cross-language {score(summary.retrieval_recall_at_k_cross_language)})",
        f"refusal accuracy          {score(summary.refusal_accuracy)} "
        f"({summary.refusal_items_refused} of {summary.refusal_items} refusal items refused, "
        f"{summary.answerable_items_refused} answerable items refused)",
        f"latency p50 / p95         {seconds(summary.latency_p50_seconds)} / "
        f"{seconds(summary.latency_p95_seconds)}",
        f"cost per question         {'n/a' if cost is None else f'${cost:.4f}'} "
        f"(${summary.total_cost_usd:.4f} in all)",
    ]
    return "\n".join(lines)
