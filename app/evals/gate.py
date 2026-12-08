"""
The gate: whether a change may merge, from its run's scores and the
baseline's, and the comment a contributor reads about it (ADR 6).

The comparison is paired: for each gated score, the mean over the questions
of the gate set scored in both runs of how far the candidate fell below the
baseline on that question. With about 100 questions, two runs' means move
around four points from noise alone; pairing compares each question with
itself. The gate fails when the paired drop in answer correctness or in
citation recall is more than five points (0.05 of a 0 to 1 score).

Tuning-set items and follow-ups (two-turn items) never count: not in the
verdict, the regressed questions or the metrics shown. A question in only
one of the two runs was added to or removed from the dataset; it is
reported and left out of the pairing.
"""

from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, replace

from app.evals.report import ItemResult, ItemScores, RunReport, Summary, summarise

# A drop of exactly this many points passes.
DROP_LIMIT_POINTS = 5.0


@dataclass(frozen=True)
class _Score:
    name: str
    read: Callable[[ItemScores], float | None]


GATED_SCORES = (
    _Score("answer correctness", lambda scores: scores.answer_correctness),
    _Score("citation recall", lambda scores: scores.citation_recall),
)


@dataclass(frozen=True)
class PairedDrop:
    """How far a gated score fell, over the questions scored in both runs."""

    score: str
    # Mean of baseline minus candidate, in points (hundredths); negative is a
    # gain. None when no question has the score in both runs.
    points: float | None
    questions: int

    @property
    def exceeds_limit(self) -> bool:
        # Rounded so that float noise does not fail an exact five-point drop.
        return self.points is not None and round(self.points, 6) > DROP_LIMIT_POINTS


@dataclass(frozen=True)
class Regression:
    """A gate-set question that scored worse than on the baseline."""

    id: str
    before: ItemScores
    after: ItemScores


@dataclass(frozen=True)
class GateDecision:
    passed: bool
    # Markdown, for the pull request.
    comment: str
    drops: tuple[PairedDrop, ...]
    regressions: tuple[Regression, ...]
    added: tuple[str, ...]
    removed: tuple[str, ...]


def _candidate_score(score: _Score, item: ItemResult) -> float | None:
    """
    The candidate's score for the pairing. One an error kept it from getting
    counts as 0, as the harness counts a failed answer: a judge that fails
    on every answer, or only on some, must not take them out of the gate.
    """
    value = score.read(item.scores)
    return 0.0 if value is None and item.error is not None else value


def _regressed(before: ItemResult, after: ItemResult) -> bool:
    """A gated score fell, or a question answered or refused as it should no longer is."""
    for score in GATED_SCORES:
        was, now = score.read(before.scores), _candidate_score(score, after)
        if was is not None and now is not None and now < was:
            return True
    return before.scores.refusal_correct and not after.scores.refusal_correct


def _paired_drop(score: _Score, pairs: Sequence[tuple[ItemResult, ItemResult]]) -> PairedDrop:
    differences = [
        was - now
        for before, after in pairs
        if (was := score.read(before.scores)) is not None
        and (now := _candidate_score(score, after)) is not None
    ]
    if not differences:
        return PairedDrop(score.name, None, 0)
    return PairedDrop(score.name, 100 * sum(differences) / len(differences), len(differences))


def _gated(run: RunReport, tuning: Collection[str]) -> dict[str, ItemResult]:
    # A follow-up's score depends on how its previous question was answered,
    # so, like the tuning set, it is measured but never gated.
    return {item.id: item for item in run.items if item.id not in tuning and not item.follow_up}


def decide(
    baseline: RunReport | None,
    candidate: RunReport,
    *,
    tuning: Collection[str] = frozenset(),
    reset: bool = False,
) -> GateDecision:
    """
    The gate's verdict on `candidate` against `baseline`, and its comment.

    `tuning` holds the ids of the tuning set's items. With no baseline the
    change passes with a notice; with `reset` (a pull request labelled to
    reset the baseline, because it changes the judge, a rubric or the
    dataset) it passes and the comment says why, with the comparison shown
    for information.
    """
    candidate_items = _gated(candidate, tuning)
    baseline_items = _gated(baseline, tuning) if baseline else {}

    pairs = [
        (baseline_items[id_], item)
        for id_, item in candidate_items.items()
        if id_ in baseline_items
    ]
    drops = tuple(_paired_drop(score, pairs) for score in GATED_SCORES) if baseline else ()
    regressions = tuple(
        Regression(after.id, before.scores, after.scores)
        for before, after in pairs
        if _regressed(before, after)
    )
    added = tuple(id_ for id_ in candidate_items if baseline and id_ not in baseline_items)
    removed = tuple(id_ for id_ in baseline_items if id_ not in candidate_items)

    failed = not reset and any(drop.exceeds_limit for drop in drops)
    decision = GateDecision(
        passed=not failed,
        comment="",
        drops=drops,
        regressions=regressions,
        added=added,
        removed=removed,
    )
    comment = _comment(
        decision,
        baseline=summarise(list(baseline_items.values())) if baseline else None,
        candidate=summarise(list(candidate_items.values())),
        errors=(
            sum(item.error is not None for item in baseline_items.values()),
            sum(item.error is not None for item in candidate_items.values()),
        ),
        reset=reset,
    )
    return replace(decision, comment=comment)


# --- The comment ---


def _code(text: str) -> str:
    """An id as inline code that cannot break out of its cell or span."""
    return "`" + " ".join(text.replace("`", "'").replace("|", "/").split()) + "`"


def _score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"


def _seconds(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f} s"


def _dollars(value: float | None) -> str:
    return "n/a" if value is None else f"${value:.4f}"


def _metric_rows(summary: Summary | None) -> list[str]:
    def cell(read: Callable[[Summary], str]) -> str:
        return "n/a" if summary is None else read(summary)

    return [
        cell(lambda s: str(s.items)),
        cell(lambda s: _score(s.answer_correctness)),
        cell(lambda s: _score(s.citation_recall)),
        cell(lambda s: _score(s.citation_precision)),
        cell(lambda s: _score(s.support)),
        cell(lambda s: _score(s.retrieval_recall_at_k)),
        cell(lambda s: _score(s.refusal_accuracy)),
        cell(lambda s: _seconds(s.latency_p50_seconds)),
        cell(lambda s: _seconds(s.latency_p95_seconds)),
        cell(lambda s: _dollars(s.cost_per_question_usd)),
    ]


_METRICS = (
    "Questions",
    "Answer correctness (gated)",
    "Citation recall (gated)",
    "Citation precision",
    "Support check",
    "Retrieval recall at k",
    "Refusal accuracy",
    "Latency p50",
    "Latency p95",
    "Cost per question",
)


def _drop_line(drop: PairedDrop) -> str:
    if drop.points is None:
        return f"- {drop.score}: no question scored in both runs"
    # + 0.0 turns -0.0, an unchanged score, into 0.0.
    change = round(-drop.points, 1) + 0.0
    verdict = (
        f"**more than {DROP_LIMIT_POINTS:g} points down**"
        if drop.exceeds_limit
        else f"within {DROP_LIMIT_POINTS:g} points"
    )
    return f"- {drop.score}: {change:+.1f} points over {drop.questions} paired questions, {verdict}"


def _change(before: float | bool | None, after: float | bool | None) -> str:
    def show(value: float | bool | None) -> str:
        if isinstance(value, bool):
            return "yes" if value else "no"
        return _score(value)

    return show(before) if before == after else f"{show(before)} → {show(after)}"


def _regressions(regressions: Sequence[Regression]) -> list[str]:
    lines = ["", "### Regressed questions", ""]
    if not regressions:
        return [*lines, "None."]
    lines += [
        "| Question | Answer correctness | Citation recall | Citation precision "
        "| Support check | Retrieval recall | Refused or answered as it should |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for regression in regressions:
        before, after = regression.before, regression.after
        cells = [
            _change(before.answer_correctness, after.answer_correctness),
            _change(before.citation_recall, after.citation_recall),
            _change(before.citation_precision, after.citation_precision),
            _change(before.support, after.support),
            _change(before.retrieval_recall_at_k, after.retrieval_recall_at_k),
            _change(before.refusal_correct, after.refusal_correct),
        ]
        lines.append(f"| {_code(regression.id)} | {' | '.join(cells)} |")
    return lines


def _comment(
    decision: GateDecision,
    *,
    baseline: Summary | None,
    candidate: Summary,
    errors: tuple[int, int],
    reset: bool,
) -> str:
    lines = [f"## Eval gate: {'passed' if decision.passed else 'failed'}", ""]
    if reset:
        lines += [
            "This pull request resets the baseline: it changes the judge, a rubric or the "
            "dataset, so its scores are not held to the old ones. The comparison below is "
            "for information.",
            "",
        ]
    if baseline is None:
        lines += [
            "There is no baseline to compare with, so the gate passes. The scores below are "
            "this change's alone.",
            "",
        ]
    if baseline is None and errors[1]:
        lines += [
            f"{errors[1]} gate-set question{'s' if errors[1] > 1 else ''} of this change "
            "ended in an error.",
            "",
        ]
    elif baseline is not None and any(errors):
        lines += [
            f"Of the gate-set questions, {errors[0]} in the baseline and {errors[1]} in this "
            "change ended in an error. A gated score the baseline lacks leaves its question "
            "out of the pairing; one this change lacks counts as 0.",
            "",
        ]

    lines += ["| Metric | Baseline | This change |", "| --- | ---: | ---: |"]
    lines += [
        f"| {name} | {before} | {after} |"
        for name, before, after in zip(
            _METRICS, _metric_rows(baseline), _metric_rows(candidate), strict=True
        )
    ]

    if decision.drops:
        lines += [
            "",
            f"Paired change per question on the gate set (the gate fails on a drop of more "
            f"than {DROP_LIMIT_POINTS:g} points):",
            "",
        ]
        lines += [_drop_line(drop) for drop in decision.drops]

    if baseline is not None:
        lines += _regressions(decision.regressions)

    if decision.added or decision.removed:
        lines += ["", "### Dataset changes", "", "Not compared, as they are not in both runs:", ""]
        if decision.added:
            lines.append(f"- Added: {', '.join(_code(id_) for id_ in decision.added)}")
        if decision.removed:
            lines.append(f"- Removed: {', '.join(_code(id_) for id_ in decision.removed)}")

    return "\n".join(lines) + "\n"
