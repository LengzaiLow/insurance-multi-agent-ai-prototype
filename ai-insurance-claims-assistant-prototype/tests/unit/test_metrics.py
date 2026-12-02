"""Evaluation metric functions."""

from __future__ import annotations

import pytest

from claims_assistant.evaluation.metrics import PRF, jaccard, mean, micro, precision_of, prf, recall_at_k


def test_precision_recall_f1() -> None:
    result = prf(predicted={"a", "b", "x"}, gold={"a", "b", "c", "d"})

    assert (result.tp, result.fp, result.fn) == (2, 1, 2)
    assert result.precision == pytest.approx(2 / 3)
    assert result.recall == pytest.approx(0.5)
    assert result.f1 == pytest.approx(2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))


def test_undefined_ratios_are_none_not_zero() -> None:
    nothing_predicted = prf(predicted=[], gold=["a"])
    nothing_expected = prf(predicted=["a"], gold=[])

    assert nothing_predicted.precision is None and nothing_predicted.recall == 0.0
    assert nothing_expected.recall is None and nothing_expected.precision == 0.0
    assert prf([], []).f1 is None


def test_micro_average_adds_counts_before_dividing() -> None:
    total = micro([PRF(1, 0, 0), PRF(0, 1, 3)])

    assert (total.tp, total.fp, total.fn) == (1, 1, 3)
    assert total.precision == 0.5 and total.recall == 0.25


def test_recall_at_k() -> None:
    ranked = ["3.3", "2.6", "3.1"]

    assert recall_at_k(ranked, ["2.6"], k=1) == 0.0
    assert recall_at_k(ranked, ["2.6"], k=3) == 1.0
    assert recall_at_k(ranked, ["2.6", "9.9"]) == 0.5
    assert recall_at_k(ranked, []) is None


def test_precision_jaccard_and_mean() -> None:
    assert precision_of(["a", "b"], ["a"]) == 0.5
    assert precision_of([], ["a"]) is None
    assert jaccard({"a", "b"}, {"b", "c"}) == pytest.approx(1 / 3)
    assert jaccard(set(), set()) == 1.0
    assert mean([1.0, None, 3.0]) == 2.0
    assert mean([None]) is None
