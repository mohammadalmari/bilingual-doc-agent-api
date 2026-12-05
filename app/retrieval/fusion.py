"""
Reciprocal rank fusion: one ranking out of several.

The two legs of retrieval score in units that cannot be compared, a cosine
distance and a full-text rank. Their ranks can: an item earns 1 / (k + rank)
from every ranking it is in, and the sums decide the order.
"""

from collections.abc import Sequence

# How much less each further rank is worth. 60 is the value from the paper
# that introduced the method, and what is used nearly everywhere; not tuned.
RRF_K = 60


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], *, k: int = RRF_K) -> list[int]:
    """
    Merge rankings of ids, each best first, into one, best first.

    An id in several rankings beats an id at the same ranks in fewer. Ids
    with equal sums stay in the order they were first met, so the result is
    the same on every run.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    # A dict keeps the order of first insertion and the sort is stable.
    return sorted(scores, key=lambda item: scores[item], reverse=True)
