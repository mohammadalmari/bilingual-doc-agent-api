"""Unit tests for a run's summary: retrieval recall split by slice. No database."""

from app.evals.report import ItemResult, ItemScores, summarise


def _result(
    id_: str, language: str, recall: float | None, *, cross_language: bool = False
) -> ItemResult:
    return ItemResult.model_validate(
        {
            "id": id_,
            "language": language,
            "type": "fact" if recall is not None else "refusal",
            "cross_language": cross_language,
            "answer": "",
            "refused": False,
            "error": None,
            "cited": [],
            "retrieved": [],
            "scores": ItemScores(
                answer_correctness=None,
                citation_recall=None,
                citation_precision=None,
                support=None,
                retrieval_recall_at_k=recall,
                refusal_correct=True,
            ),
            "correctness_reason": None,
            "latency_seconds": 1.0,
            "input_tokens": 0,
            "output_tokens": 0,
            "cost_usd": 0.0,
        }
    )


def test_retrieval_recall_is_reported_for_arabic_english_and_cross_language_items_apart() -> None:
    items = [
        _result("ar-1", "ar", 1.0),
        _result("ar-2", "ar", 0.5),
        _result("en-1", "en", 0.0),
        # An English question on an Arabic-only report: its own slice, not English's.
        _result("xl-1", "en", 0.25, cross_language=True),
        # A refusal item has no retrieval recall, and counts in no slice.
        _result("ref-ar", "ar", None),
    ]

    summary = summarise(items)

    assert summary.retrieval_recall_at_k_arabic == 0.75
    assert summary.retrieval_recall_at_k_english == 0.0
    assert summary.retrieval_recall_at_k_cross_language == 0.25
    assert summary.retrieval_recall_at_k == (1.0 + 0.5 + 0.0 + 0.25) / 4


def test_a_slice_with_no_items_has_no_retrieval_recall() -> None:
    summary = summarise([_result("en-1", "en", 1.0)])

    assert summary.retrieval_recall_at_k_english == 1.0
    assert summary.retrieval_recall_at_k_arabic is None
    assert summary.retrieval_recall_at_k_cross_language is None
