"""RMP-POLICY 5.1 severity rule: every effect x key-control x legal-breach combination."""

from __future__ import annotations

import itertools

import pytest

from ops_lab.evaluation.policy import EFFECTS, SEVERITIES, SeverityRange, policy_severity, rank

# (effect, key_control, likely_breach) -> (minimum, maximum, basis)
EXPECTED = {
    ("removed_or_bypassed", True, False): ("critical", "critical", "policy_rule"),
    ("materially_weakened", True, False): ("high", "high", "policy_rule"),
    ("partly_weakened", True, False): ("medium", "high", "requires_judgement"),
    ("not_weakened", True, False): ("low", "medium", "requires_judgement"),
    ("removed_or_bypassed", False, False): ("medium", "high", "requires_judgement"),
    ("materially_weakened", False, False): ("medium", "high", "requires_judgement"),
    ("partly_weakened", False, False): ("medium", "high", "requires_judgement"),
    ("not_weakened", False, False): ("low", "medium", "requires_judgement"),
}


def test_the_table_covers_every_combination() -> None:
    assert set(EXPECTED) == {(e, k, False) for e, k in itertools.product(EFFECTS, (True, False))}


@pytest.mark.parametrize(("effect", "key", "breach"), sorted(EXPECTED))
def test_control_effect_criteria(effect: str, key: bool, breach: bool) -> None:
    result = policy_severity(effect, key_control=key, likely_breach_of_law=breach)
    assert (result.minimum, result.maximum, result.basis) == EXPECTED[(effect, key, breach)]
    assert result.clause


@pytest.mark.parametrize(("effect", "key"), list(itertools.product(EFFECTS, (True, False))))
def test_a_likely_breach_of_law_is_critical_whatever_the_control(effect: str, key: bool) -> None:
    result = policy_severity(effect, key_control=key, likely_breach_of_law=True)
    assert (result.fixed, result.basis) == ("critical", "policy_rule")


def test_only_key_controls_reach_critical_or_a_fixed_high_without_a_breach() -> None:
    for effect in EFFECTS:
        assert policy_severity(effect, key_control=False).maximum != "critical"
        assert policy_severity(effect, key_control=False).fixed is None


def test_judgement_ranges_are_never_reported_as_a_single_rating() -> None:
    for (effect, key, _), (low, high, basis) in EXPECTED.items():
        result = policy_severity(effect, key_control=key)
        assert (result.fixed is None) == (basis == "requires_judgement")
        assert result.severities == tuple(s for s in SEVERITIES if rank(low) <= rank(s) <= rank(high))


def test_range_helpers() -> None:
    band = SeverityRange("medium", "high", "requires_judgement", "x")
    assert band.contains("medium") and band.contains("high")
    assert not band.contains("low") and not band.contains("critical")
    assert SEVERITIES == ("low", "medium", "high", "critical")
    with pytest.raises(ValueError):
        SeverityRange("high", "medium", "policy_rule", "x")


def test_unknown_effect_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown control effect"):
        policy_severity("weakened a bit", key_control=True)
