"""
The scores that need no model: citation recall and precision, retrieval
recall at k, and the percentiles of latency.
"""

import math
from collections.abc import Collection, Sequence

from app.evals.dataset import ExpectedSource, Place


def recall(expected: Sequence[ExpectedSource], found: Collection[Place]) -> float:
    """
    The share of expected sources with at least one of their places in
    `found`: what an answer cited, or what retrieval returned.
    """
    if not expected:
        raise ValueError("recall needs at least one expected source")
    hits = sum(any(place in found for place in source) for source in expected)
    return hits / len(expected)


def precision(expected: Sequence[ExpectedSource], cited: Collection[Place]) -> float | None:
    """
    The share of the places an answer cited that are among the expected
    sources' places. None for an answer that cited nothing: it made no
    citation to be wrong about.
    """
    if not cited:
        return None
    allowed = {place for source in expected for place in source}
    return sum(place in allowed for place in cited) / len(cited)


def percentile(values: Sequence[float], share: float) -> float | None:
    """
    The value below which `share` (0 to 1) of the values lie, interpolated
    between the two nearest ones. None for no values.
    """
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * share
    below, above = math.floor(position), math.ceil(position)
    return ordered[below] + (ordered[above] - ordered[below]) * (position - below)


def mean(values: Sequence[float | None]) -> float | None:
    """The mean of the values that are there; None if none are."""
    present = [value for value in values if value is not None]
    return sum(present) / len(present) if present else None
