"""Unit tests for reciprocal rank fusion. No app, no database."""

import pytest

from app.retrieval.fusion import reciprocal_rank_fusion


def test_an_item_both_rankings_hold_beats_the_item_one_ranking_puts_first() -> None:
    vector, full_text = [1, 2, 3], [4, 2]

    merged = reciprocal_rank_fusion([vector, full_text])

    assert merged[0] == 2
    assert sorted(merged) == [1, 2, 3, 4]


def test_a_first_place_and_a_third_outweigh_two_second_places() -> None:
    # 8 and 9 are each first once and third once, 7 is second twice. A rank
    # is worth 1 / (k + rank), so the step from second to first gains more
    # than the step from second to third loses.
    merged = reciprocal_rank_fusion([[8, 7, 9], [9, 7, 8]], k=1)

    assert merged == [8, 9, 7]


def test_one_ranking_alone_keeps_its_order() -> None:
    assert reciprocal_rank_fusion([[5, 3, 8], []]) == [5, 3, 8]


def test_items_with_equal_sums_stay_in_the_order_they_were_first_met() -> None:
    """So that the same question gives the same passages on every run."""
    merged = reciprocal_rank_fusion([[1, 2], [3, 4]])

    assert merged == [1, 3, 2, 4]


@pytest.mark.parametrize("rankings", [[], [[]], [[], []]])
def test_nothing_ranked_merges_to_nothing(rankings: list[list[int]]) -> None:
    assert reciprocal_rank_fusion(rankings) == []
