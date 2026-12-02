"""Reference-free policy flags and the corpus-derived control linkage."""

from __future__ import annotations

from fakes import load_knowledge
from test_scoring import ACK_61, FRAUD_42, INTAKE_31, INTAKE_41, PERFECT, assessment

from ops_lab.evaluation.linkage import build_control_links
from ops_lab.evaluation.policy_checks import policy_flags

KB = load_knowledge()
LINKS = build_control_links(KB)
SCOPE = ("CHG-1", "CHG-2", "CHG-3", "CHG-4", "CHG-5")


def codes(rows, *, questions=("Q-1",), **kwargs) -> list[tuple[str, str]]:
    flags = policy_flags(assessment(rows, **kwargs), controls=KB.controls, links=LINKS, question_ids=questions,
                         changes_in_scope=SCOPE)
    return [(f.code, f.where) for f in flags]


def test_links_come_from_definitions_and_explicit_control_ids_only() -> None:
    # RCF-CTRL 7.2 (2026 testing results) names controls too: a linked citation is about the
    # control, which says nothing about whether the control applies to a change.
    assert LINKS.sections("CTL-INTAKE-01") == {"RCF-CTRL@2026.1#4.1", INTAKE_31, "RCS-CLAIMS-INTAKE@2025.1#3.1",
                                               "RCF-CTRL@2026.1#7.2"}
    assert LINKS.sections("CTL-FRAUD-02") == {"RCF-CTRL@2026.1#5.2", FRAUD_42, "RCF-CTRL@2026.1#7.2"}
    assert LINKS.sections("CTL-FRAUD-04") == {"RCF-CTRL@2026.1#5.3"}  # never named elsewhere
    assert LINKS.sections("CTL-PRIV-01") == {"RCF-CTRL@2026.1#6.1", "RCS-PRIVACY@2026.1#1"}
    # RCF-CTRL 3.1 lists the key controls by name, not by ID: no keyword guessing.
    assert not any("RCF-CTRL@2026.1#3.1" in s for s in LINKS.by_control.values())
    assert LINKS.linked("CTL-INTAKE-02", [ACK_61, INTAKE_41]) and not LINKS.linked("CTL-INTAKE-02", [ACK_61])
    assert LINKS.sections("CTL-INTAKE-00") == frozenset()  # retired, defined nowhere


def test_a_consistent_complete_assessment_has_no_flags() -> None:
    assert codes(PERFECT) == []


def test_policy_contradictions_on_the_face_of_an_assessment() -> None:
    rows = [[["CHG-1"], ["CTL-INTAKE-02"], "low", [INTAKE_41]],
            [["CHG-2"], ["CTL-REC-01"], "critical", ["RCF-CTRL@2026.1#6.2"]],
            [["CHG-4"], ["CTL-INTAKE-01"], "critical", [ACK_61]],
            [["CHG-4"], ["CTL-INTAKE-01"], "high", [INTAKE_31]],
            PERFECT[2]]
    found = codes(rows)
    assert ("key_control_rated_low", "RF-1") in found
    assert ("critical_without_key_control", "RF-2") in found
    assert ("control_citation_unlinked", "RF-3") in found
    assert ("pair_severity_conflict", "CHG-4/CTL-INTAKE-01") in found
    assert len(found) == 4


def test_unanswered_questions_and_uncovered_changes() -> None:
    found = codes(PERFECT[:2], questions=("Q-1", "Q-2"), no_finding=(), completeness="incomplete")
    assert ("question_unanswered", "Q-2") in found
    assert [w for c, w in found if c == "change_not_covered"] == ["CHG-3", "CHG-4", "CHG-5"]
