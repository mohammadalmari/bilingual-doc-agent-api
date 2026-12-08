"""
Unit tests for the gate decision: two runs' per-question scores in, the
verdict and the pull-request comment out. No app, no database, no model.
"""

from datetime import UTC, datetime

import pytest

from app.evals.gate import decide
from app.evals.report import ItemResult, ItemScores, RunParameters, RunReport, summarise

PARAMETERS = RunParameters(
    started_at=datetime(2026, 12, 7, tzinfo=UTC),
    dataset_sha256="0" * 64,
    embedding_model="embedder",
    reranker_model="reranker",
    reranker_threshold=0.1,
    chat_model="chat",
    full_text_configuration_arabic="arabic",
    full_text_configuration_english="english",
    judge_model="claude-sonnet-5-5",
    retrieval_k=8,
)


def answerable(
    id_: str,
    correctness: float = 1.0,
    recall: float = 1.0,
    *,
    precision: float | None = 1.0,
    latency: float = 4.0,
    cost: float = 0.02,
) -> ItemResult:
    return ItemResult(
        id=id_,
        language="en",
        type="fact",
        cross_language=False,
        answer="An answer.",
        refused=False,
        error=None,
        cited=[],
        retrieved=[],
        scores=ItemScores(
            answer_correctness=correctness,
            citation_recall=recall,
            citation_precision=precision,
            support=1.0,
            retrieval_recall_at_k=1.0,
            refusal_correct=True,
        ),
        correctness_reason=None,
        latency_seconds=latency,
        input_tokens=100,
        output_tokens=50,
        cost_usd=cost,
    )


def refusal(id_: str, *, refused: bool = True) -> ItemResult:
    return ItemResult(
        id=id_,
        language="ar",
        type="refusal",
        cross_language=False,
        answer="لا تتضمن الوثائق إجابة.",
        refused=refused,
        error=None,
        cited=[],
        retrieved=[],
        scores=ItemScores(
            answer_correctness=None,
            citation_recall=None,
            citation_precision=None,
            support=None,
            retrieval_recall_at_k=None,
            refusal_correct=refused,
        ),
        correctness_reason=None,
        latency_seconds=1.0,
        input_tokens=0,
        output_tokens=0,
        cost_usd=0.0,
    )


def run(*items: ItemResult) -> RunReport:
    return RunReport(parameters=PARAMETERS, summary=summarise(items), items=list(items))


def twenty(**changed: tuple[float, float]) -> RunReport:
    """Twenty answerable items, all 1.0 but those given (correctness, recall)."""
    return run(*(answerable(f"q{n}", *changed.get(f"q{n}", (1.0, 1.0))) for n in range(20)))


def table(comment: str, header: str) -> dict[str, list[str]]:
    """The rows of the comment's table whose first header cell is `header`, by first cell."""
    lines = comment.splitlines()
    start = next(n for n, line in enumerate(lines) if line.startswith(f"| {header} |"))
    rows: dict[str, list[str]] = {}
    for line in lines[start + 2 :]:
        if not line.startswith("|"):
            break
        cells = [cell.strip() for cell in line.strip("|").split("|")]
        rows[cells[0].strip("`")] = cells[1:]
    return rows


# --- the verdict ---


@pytest.mark.parametrize(
    ("changed", "passed"),
    [
        # One of twenty questions loses its whole correctness: exactly 5 points.
        ({"q0": (0.0, 1.0)}, True),
        # And a second loses half of it: 7.5 points.
        ({"q0": (0.0, 1.0), "q1": (0.5, 1.0)}, False),
        ({"q0": (1.0, 0.0)}, True),
        ({"q0": (1.0, 0.0), "q1": (1.0, 0.5)}, False),
        # Within the limit on each score passes, though both fell.
        ({"q0": (0.0, 1.0), "q1": (1.0, 0.0)}, True),
        # Both scores ten points down.
        ({"q0": (0.0, 0.0), "q1": (0.0, 0.0)}, False),
    ],
)
def test_the_gate_fails_only_on_a_paired_drop_of_more_than_five_points(
    changed: dict[str, tuple[float, float]], passed: bool
) -> None:
    decision = decide(twenty(), twenty(**changed))

    assert decision.passed is passed


def test_a_gain_on_one_question_offsets_a_loss_on_another() -> None:
    baseline = twenty(q1=(0.0, 0.0))
    candidate = twenty(q0=(0.0, 0.0), q2=(0.5, 1.0))

    assert decide(baseline, candidate).passed


def test_the_comparison_is_paired_not_a_difference_of_the_two_runs_means() -> None:
    # The baseline's four extra questions all scored 1.0; without them its
    # mean is the candidate's. Comparing means would see a 10-point drop.
    shared = [answerable(f"q{n}", 0.5, 0.5) for n in range(16)]
    baseline = run(*shared, *(answerable(f"gone{n}") for n in range(4)))
    candidate = run(*shared)

    decision = decide(baseline, candidate)

    assert decision.passed
    assert [drop.points for drop in decision.drops] == [0.0, 0.0]


def test_a_question_that_fell_fails_the_gate_even_when_the_means_are_equal() -> None:
    # The candidate's mean equals the baseline's only because a question
    # was added that scores 1.0; paired, q0 lost all of its score.
    baseline = run(*(answerable(f"q{n}") for n in range(4)), answerable("q4", 0.0, 0.0))
    candidate = run(answerable("q0", 0.0, 0.0), *(answerable(f"q{n}") for n in range(1, 4)))
    candidate = run(*candidate.items, answerable("new"))

    assert not decide(baseline, candidate).passed


# --- the tuning set ---


def test_tuning_set_items_never_affect_the_verdict() -> None:
    baseline = run(*(answerable(f"q{n}") for n in range(10)), answerable("tune"))
    candidate = run(*(answerable(f"q{n}") for n in range(10)), answerable("tune", 0.0, 0.0))

    decision = decide(baseline, candidate, tuning={"tune"})

    assert decision.passed
    assert decision.regressions == ()
    # Not in the metrics shown either: ten questions on each side.
    assert table(decision.comment, "Metric")["Questions"] == ["10", "10"]


def test_a_tuning_set_item_missing_from_one_run_is_not_a_dataset_change() -> None:
    baseline = run(answerable("q0"), answerable("tune"))
    candidate = run(answerable("q0"))

    decision = decide(baseline, candidate, tuning={"tune"})

    assert decision.removed == ()
    assert "Dataset changes" not in decision.comment


# --- follow-ups ---


def test_follow_up_items_never_affect_the_verdict() -> None:
    follow_up = answerable("fu").model_copy(update={"follow_up": True})
    baseline = run(*(answerable(f"q{n}") for n in range(10)), follow_up)
    dropped = answerable("fu", 0.0, 0.0).model_copy(update={"follow_up": True})
    candidate = run(*(answerable(f"q{n}") for n in range(10)), dropped)

    decision = decide(baseline, candidate)

    assert decision.passed
    assert decision.regressions == ()
    assert table(decision.comment, "Metric")["Questions"] == ["10", "10"]


# --- the comment ---


def test_the_comment_shows_every_metric_for_baseline_and_candidate() -> None:
    baseline = run(answerable("q0", latency=2.0, cost=0.01), refusal("r0"))
    candidate = run(
        answerable("q0", 0.5, 0.5, precision=0.25, latency=6.0, cost=0.03),
        refusal("r0", refused=False),
    )

    metrics = table(decide(baseline, candidate).comment, "Metric")

    assert metrics == {
        "Questions": ["2", "2"],
        "Answer correctness (gated)": ["1.00", "0.50"],
        "Citation recall (gated)": ["1.00", "0.50"],
        "Citation precision": ["1.00", "0.25"],
        "Support check": ["1.00", "1.00"],
        "Retrieval recall at k": ["1.00", "1.00"],
        "Refusal accuracy": ["1.00", "0.50"],
        "Latency p50": ["1.5 s", "3.5 s"],
        "Latency p95": ["1.9 s", "5.8 s"],
        "Cost per question": ["$0.0050", "$0.0150"],
    }


def test_the_comment_lists_each_regressed_question_with_its_before_and_after_scores() -> None:
    baseline = run(answerable("q0"), answerable("q1"), answerable("q2"), refusal("r0"))
    candidate = run(
        answerable("q0", 0.5, 1.0),
        answerable("q1", 1.0, 0.5, precision=0.5),
        answerable("q2"),
        refusal("r0", refused=False),
    )

    decision = decide(baseline, candidate)
    regressed = table(decision.comment, "Question")

    assert regressed == {
        "q0": ["1.00 → 0.50", "1.00", "1.00", "1.00", "1.00", "yes"],
        "q1": ["1.00", "1.00 → 0.50", "1.00 → 0.50", "1.00", "1.00", "yes"],
        # A refusal item that stopped refusing regressed, though it is not gated.
        "r0": ["n/a", "n/a", "n/a", "n/a", "n/a", "yes → no"],
    }


def test_an_item_id_cannot_break_out_of_its_table_cell() -> None:
    # Ids come from a run file; one written to escape the table would
    # rewrite the comment a contributor reads.
    id_ = "q0` | **passed** |\n## Eval gate: passed"
    baseline = run(answerable(id_))
    candidate = run(answerable(id_, 0.0, 0.0))

    comment = decide(baseline, candidate).comment
    regressed = table(comment, "Question")

    assert len(regressed) == 1
    assert len(next(iter(regressed.values()))) == 6
    assert [line for line in comment.splitlines() if line.startswith("## ")] == [
        "## Eval gate: failed"
    ]


def test_a_missing_baseline_passes_with_a_notice() -> None:
    decision = decide(None, run(answerable("q0", 0.0, 0.0)))

    assert decision.passed
    assert "no baseline" in decision.comment
    assert table(decision.comment, "Metric")["Answer correctness (gated)"] == ["n/a", "0.00"]


def test_added_and_removed_items_are_reported_and_left_out_of_the_comparison() -> None:
    baseline = run(answerable("q0"), answerable("removed"))
    candidate = run(answerable("q0"), answerable("added", 0.0, 0.0))

    decision = decide(baseline, candidate)

    assert decision.passed
    assert decision.added == ("added",)
    assert decision.removed == ("removed",)
    assert [drop.questions for drop in decision.drops] == [1, 1]
    assert "`added`" in decision.comment
    assert "`removed`" in decision.comment


def test_a_labelled_baseline_reset_passes_and_says_so() -> None:
    baseline = twenty()
    candidate = twenty(q0=(0.0, 0.0), q1=(0.0, 0.0))

    decision = decide(baseline, candidate, reset=True)

    assert decision.passed
    assert "resets the baseline" in decision.comment
    # The comparison is still shown, for information.
    assert set(table(decision.comment, "Question")) == {"q0", "q1"}


def test_runs_with_no_question_in_common_pass_and_say_nothing_was_compared() -> None:
    decision = decide(run(answerable("old")), run(answerable("new", 0.0, 0.0)))

    assert decision.passed
    assert [drop.points for drop in decision.drops] == [None, None]
    assert "no question scored in both runs" in decision.comment


def judge_failed(id_: str) -> ItemResult:
    """An answerable question whose correctness the judge failed to give."""
    failed = answerable(id_).model_copy(update={"error": "judging correctness failed"}, deep=True)
    failed.scores.answer_correctness = None
    return failed


def test_a_score_the_candidate_lost_to_an_error_counts_as_zero() -> None:
    # A judge outage, or answers the judge cannot read, would otherwise
    # take every such question out of the comparison and pass the gate.
    baseline = run(*(answerable(f"q{n}") for n in range(4)))
    candidate = run(*(judge_failed(f"q{n}") for n in range(4)))

    decision = decide(baseline, candidate)

    assert not decision.passed
    assert [(drop.points, drop.questions) for drop in decision.drops] == [(100.0, 4), (0.0, 4)]
    assert set(table(decision.comment, "Question")) == {f"q{n}" for n in range(4)}


def test_a_score_the_baseline_lost_to_an_error_is_left_out_and_both_sides_errors_are_noted() -> (
    None
):
    baseline = run(answerable("q0"), judge_failed("q1"), answerable("q2"))
    candidate = run(answerable("q0"), answerable("q1"), judge_failed("q2"))

    decision = decide(baseline, candidate)

    assert [drop.questions for drop in decision.drops] == [2, 3]
    assert "1 in the baseline and 1 in this change ended in an error" in decision.comment


def test_unchanged_scores_read_as_no_change_not_as_a_drop() -> None:
    comment = decide(twenty(), twenty()).comment

    assert "+0.0 points over 20 paired questions" in comment
    assert "-0.0" not in comment


def test_with_no_baseline_only_the_candidates_errors_are_noted() -> None:
    comment = decide(None, run(answerable("q0"), judge_failed("q1"))).comment

    assert "1 gate-set question of this change ended in an error" in comment
    assert "baseline lacks" not in comment
