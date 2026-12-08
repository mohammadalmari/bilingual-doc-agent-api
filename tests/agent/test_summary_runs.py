"""
Unit tests for how a summary reads a document: pages put into runs that fit
one call, in order and never split. No app, no database.
"""

import pytest

from app.agent.summary import RUN_CHARACTERS, runs

HALF = RUN_CHARACTERS // 2


@pytest.mark.parametrize(
    ("pages", "sizes", "expected"),
    [
        # Small pages share a run, in order.
        ([["P1"], ["P2"], ["P3"]], {"P1": 10, "P2": 10, "P3": 10}, [[["P1"], ["P2"], ["P3"]]]),
        # A page that would overflow the run starts the next one.
        (
            [["P1"], ["P2"], ["P3"]],
            {"P1": HALF, "P2": HALF, "P3": 1},
            [[["P1"], ["P2"]], [["P3"]]],
        ),
        # A page of two chunks is never split between runs.
        (
            [["P1"], ["P2", "P3"]],
            {"P1": HALF, "P2": HALF, "P3": HALF},
            [[["P1"]], [["P2", "P3"]]],
        ),
        # A page longer than a run is a run of its own, whole.
        (
            [["P1"], ["P2"], ["P3"]],
            {"P1": 1, "P2": RUN_CHARACTERS * 3, "P3": 1},
            [[["P1"]], [["P2"]], [["P3"]]],
        ),
        ([], {}, []),
    ],
)
def test_pages_are_put_into_runs_in_order_whole_and_within_the_budget(
    pages: list[list[str]], sizes: dict[str, int], expected: list[list[list[str]]]
) -> None:
    assert runs(pages, sizes) == expected
