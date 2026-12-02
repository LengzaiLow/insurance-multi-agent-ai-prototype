"""Small, dependency-free statistics for the evaluation report.

Read the intervals with care. Repeated runs of one frozen input are **correlated**: they share
the proposal, the prompt and the model. A Wilson interval over the runs of one proposal
describes how that proposal behaves under repetition, nothing more. Across proposals, the
unit is the proposal, and with a handful of proposals the report lists them one by one
instead of pooling runs into an interval that would look far more certain than it is.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Hashable, Iterable, Sequence
from itertools import combinations
from typing import Any

Z_95 = 1.959963984540054


def wilson(successes: int, trials: int, z: float = Z_95) -> tuple[float, float] | None:
    """The Wilson score interval for a proportion, or ``None`` with no trials."""
    if trials <= 0:
        return None
    if not 0 <= successes <= trials:
        raise ValueError("successes must be between 0 and trials")
    p = successes / trials
    denominator = 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    margin = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return round(max(0.0, centre - margin), 4), round(min(1.0, centre + margin), 4)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear interpolation between the closest ranks (q in [0, 1])."""
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low, high = math.floor(position), math.ceil(position)
    value = ordered[low] + (ordered[high] - ordered[low]) * (position - low)
    return round(value, 3)


def distribution(values: Iterable[float]) -> dict[str, Any]:
    data = [float(v) for v in values]
    if not data:
        return {"n": 0}
    return {"n": len(data), "min": round(min(data), 3), "p50": percentile(data, 0.5), "p90": percentile(data, 0.9),
            "max": round(max(data), 3), "mean": round(sum(data) / len(data), 3)}


def jaccard(a: set[Hashable], b: set[Hashable]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def mean_pairwise_jaccard(sets: Sequence[set[Hashable]]) -> float | None:
    """Average overlap between every two runs; ``None`` with fewer than two runs."""
    pairs = list(combinations(sets, 2))
    if not pairs:
        return None
    return round(sum(jaccard(a, b) for a, b in pairs) / len(pairs), 4)


def modal_agreement(values: Sequence[Hashable]) -> tuple[Hashable | None, float | None]:
    """The most common value and the share of runs that gave it (ties: the first seen)."""
    if not values:
        return None, None
    counts = Counter(values)
    best = max(counts.values())
    mode = next(v for v in values if counts[v] == best)
    return mode, round(best / len(values), 4)


def rate(successes: int, trials: int) -> dict[str, Any]:
    """A count with its proportion and Wilson interval, for one proposal's runs."""
    interval = wilson(successes, trials)
    return {"k": successes, "n": trials, "rate": None if trials == 0 else round(successes / trials, 4),
            "wilson95": list(interval) if interval else None}
