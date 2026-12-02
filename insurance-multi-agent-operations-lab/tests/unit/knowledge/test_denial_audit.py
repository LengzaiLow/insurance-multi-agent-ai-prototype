"""Refused reads are reported immediately, with a target that cannot carry document text."""

from __future__ import annotations

from datetime import date

import pytest
from fakes import load_knowledge

from ops_lab.contracts import BUSINESS_AGENT, RISK_AGENT
from ops_lab.knowledge import AccessDenied, PassageNotFound
from ops_lab.knowledge.session import safe_target

TODAY = date(2026, 11, 12)
SECRET = load_knowledge().lookup("RCS-FRAUD-IND@2026.1#2.1")[1].text


def session(agent, reported):
    return load_knowledge().open_session(agent, as_of=TODAY, on_denial=reported.append)


@pytest.mark.parametrize(("requested", "kept"), [
    ("RCS-FRAUD-IND@2026.1#2.1", True), ("CTL-INTAKE-01", True),
    (SECRET, False), ("RCS-FRAUD-IND@2026.1#2.1 and also the thresholds", False), ("", False), (None, False),
])
def test_only_well_formed_ids_are_recorded_verbatim(requested, kept) -> None:
    target = safe_target(requested)
    assert (target == requested) is kept
    if not kept:
        assert target.startswith("(unrecognised request") and "65" not in target


def test_each_refusal_is_reported_before_the_agent_sees_it() -> None:
    reported = []
    business = session(BUSINESS_AGENT, reported)
    with pytest.raises(AccessDenied):
        try:
            business.get_section("RCS-FRAUD@2026.1#4.2")
        finally:
            assert [(d.target, d.code) for d in reported] == [("RCS-FRAUD@2026.1#4.2", "restricted")]
    with pytest.raises(AccessDenied):
        business.get_control("CTL-INTAKE-01")
    with pytest.raises(PassageNotFound):
        business.get_section("RCS-IDV@2025.1#3.2")
    assert [d.code for d in reported] == ["restricted", "not_permitted", "not_effective"]
    assert list(business.denials) == reported  # the ledger and the audit feed agree


def test_text_smuggled_into_a_request_is_never_reported() -> None:
    reported = []
    risk = session(RISK_AGENT, reported)
    risk.get_section("RCS-FRAUD-IND@2026.1#2.1")  # allowed: Risk owns it
    with pytest.raises(PassageNotFound) as error:
        risk.get_section(SECRET)
    with pytest.raises(PassageNotFound):
        risk.get_control(SECRET)
    assert "65" not in str(error.value)
    assert all("65 or more" not in f"{d.target} {d.detail}" for d in reported)
    assert all(d.target.startswith("(unrecognised request") for d in reported)


def test_successful_reads_and_searches_report_nothing() -> None:
    reported = []
    risk = session(RISK_AGENT, reported)
    risk.search("theft police report")
    risk.get_section("RCS-FRAUD@2026.1#4.2")
    assert reported == []


def test_a_failing_audit_feed_fails_the_request_closed() -> None:
    def broken(_denial):
        raise OSError("audit store unavailable")

    business = load_knowledge().open_session(BUSINESS_AGENT, as_of=TODAY, on_denial=broken)
    with pytest.raises(OSError):
        business.get_section("RCS-FRAUD@2026.1#4.2")
