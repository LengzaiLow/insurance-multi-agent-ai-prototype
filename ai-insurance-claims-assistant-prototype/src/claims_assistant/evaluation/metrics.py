"""Small, dependency-free metric functions used by the evaluation runner.

Undefined values are returned as ``None`` (for example precision when nothing was predicted)
rather than silently treated as 0 or 1; summaries print them as "n/a".
"""

from __future__ import annotations

import statistics
from collections.abc import Iterable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class PRF:
    """Counts behind precision, recall and F1 for a set-prediction task."""

    tp: int = 0
    fp: int = 0
    fn: int = 0

    @property
    def precision(self) -> float | None:
        return self.tp / (self.tp + self.fp) if (self.tp + self.fp) else None

    @property
    def recall(self) -> float | None:
        return self.tp / (self.tp + self.fn) if (self.tp + self.fn) else None

    @property
    def f1(self) -> float | None:
        p, r = self.precision, self.recall
        if p is None or r is None or (p + r) == 0:
            return None
        return 2 * p * r / (p + r)

    def __add__(self, other: PRF) -> PRF:
        return PRF(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn)

    def as_dict(self) -> dict[str, float | int | None]:
        return {"tp": self.tp, "fp": self.fp, "fn": self.fn,
                "precision": _round(self.precision), "recall": _round(self.recall), "f1": _round(self.f1)}


def prf(predicted: Iterable[str], gold: Iterable[str]) -> PRF:
    predicted, gold = set(predicted), set(gold)
    return PRF(tp=len(predicted & gold), fp=len(predicted - gold), fn=len(gold - predicted))


def micro(counts: Iterable[PRF]) -> PRF:
    """Micro-average: add up the counts across cases, then compute the ratios."""
    total = PRF()
    for item in counts:
        total = total + item
    return total


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int | None = None) -> float | None:
    """Fraction of relevant items found in the first ``k`` results (all results if k is None)."""
    relevant = set(relevant)
    if not relevant:
        return None
    window = ranked if k is None else ranked[:k]
    return len(relevant & set(window)) / len(relevant)


def precision_of(retrieved: Sequence[str], relevant: Iterable[str]) -> float | None:
    if not retrieved:
        return None
    return len(set(retrieved) & set(relevant)) / len(set(retrieved))


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    a, b = set(a), set(b)
    return 1.0 if not a and not b else len(a & b) / len(a | b)


def mean(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return _round(statistics.fmean(present)) if present else None


def median(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return _round(statistics.median(present)) if present else None


def maximum(values: Iterable[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return _round(max(present)) if present else None


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, 4)
