"""Unit tests for the scores counted without a model. No app, no database."""

import pytest

from app.evals.dataset import PageSource, Place, SheetSource
from app.evals.scores import percentile, precision, recall

REPORT_EN = PageSource(document="report-en", page=12)
REPORT_AR = PageSource(document="report-ar", page=14)
OTHER = PageSource(document="report-en", page=40)
SHEET = SheetSource(document="indicators", sheet="Energy")


@pytest.mark.parametrize(
    ("found", "expected"),
    [
        ({REPORT_EN, SHEET}, 1.0),
        # Either edition of the first source counts for it.
        ({REPORT_AR, SHEET}, 1.0),
        ({REPORT_AR}, 0.5),
        # Both editions are still one source.
        ({REPORT_EN, REPORT_AR}, 0.5),
        ({OTHER}, 0.0),
        (set(), 0.0),
    ],
)
def test_recall_is_the_share_of_expected_sources_found(
    found: set[PageSource | SheetSource], expected: float
) -> None:
    sources: list[list[Place]] = [[REPORT_EN, REPORT_AR], [SHEET]]

    assert recall(sources, found) == expected


@pytest.mark.parametrize(
    ("cited", "expected"),
    [
        ([REPORT_EN, REPORT_AR], 1.0),
        ([REPORT_EN, OTHER], 0.5),
        ([OTHER], 0.0),
        # Nothing cited: nothing to be wrong about.
        ([], None),
    ],
)
def test_precision_is_the_share_of_citations_that_were_expected(
    cited: list[PageSource | SheetSource], expected: float | None
) -> None:
    assert precision([[REPORT_EN, REPORT_AR]], cited) == expected


def test_recall_needs_an_expected_source() -> None:
    with pytest.raises(ValueError, match="at least one expected source"):
        recall([], {REPORT_EN})


@pytest.mark.parametrize(
    ("values", "share", "expected"),
    [
        ([4.0, 1.0, 3.0, 2.0], 0.5, 2.5),
        ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0], 0.95, 10.5),
        ([7.0], 0.95, 7.0),
        ([], 0.5, None),
    ],
)
def test_a_percentile_interpolates_between_the_nearest_values(
    values: list[float], share: float, expected: float | None
) -> None:
    assert percentile(values, share) == expected
