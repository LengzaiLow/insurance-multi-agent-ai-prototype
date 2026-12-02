"""Statistics helpers used by the evaluation report (values checked by hand)."""

from __future__ import annotations

import pytest

from ops_lab.evaluation.stats import (
    distribution,
    jaccard,
    mean_pairwise_jaccard,
    modal_agreement,
    percentile,
    rate,
    wilson,
)


@pytest.mark.parametrize(("k", "n", "expected"), [
    (0, 5, (0.0, 0.4345)),
    (5, 5, (0.5655, 1.0)),
    (3, 10, (0.1078, 0.6032)),
    (1, 2, (0.0945, 0.9055)),
])
def test_wilson_interval_known_values(k: int, n: int, expected: tuple[float, float]) -> None:
    assert wilson(k, n) == pytest.approx(expected, abs=1e-4)


def test_wilson_edge_cases() -> None:
    assert wilson(0, 0) is None
    with pytest.raises(ValueError):
        wilson(4, 3)
    assert rate(2, 4) == {"k": 2, "n": 4, "rate": 0.5, "wilson95": list(wilson(2, 4))}
    assert rate(0, 0) == {"k": 0, "n": 0, "rate": None, "wilson95": None}


def test_percentiles_interpolate_between_ranks() -> None:
    values = [10, 20, 30, 40, 50]
    assert percentile(values, 0.5) == 30
    assert percentile(values, 0.9) == 46
    assert percentile([7], 0.9) == 7 and percentile([], 0.5) is None
    assert distribution([3, 1, 2]) == {"n": 3, "min": 1.0, "p50": 2.0, "p90": 2.8, "max": 3.0, "mean": 2.0}
    assert distribution([]) == {"n": 0}


def test_overlap_and_agreement() -> None:
    assert jaccard({1, 2}, {2, 3}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1.0
    assert mean_pairwise_jaccard([{1}, {1}, {2}]) == pytest.approx((1 + 0 + 0) / 3, abs=1e-4)
    assert mean_pairwise_jaccard([{1}]) is None
    assert modal_agreement(["high", "critical", "high"]) == ("high", pytest.approx(0.6667, abs=1e-4))
    assert modal_agreement(["a", "b"]) == ("a", 0.5)  # ties go to the first seen
    assert modal_agreement([]) == (None, None)
