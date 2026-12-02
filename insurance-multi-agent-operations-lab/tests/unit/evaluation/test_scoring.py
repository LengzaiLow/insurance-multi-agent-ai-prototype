"""Layer-2 scoring: one hand-built case per error category, plus the rubric and determinism."""

from __future__ import annotations

import json
from typing import Any

import pytest
from fakes import load_knowledge

from ops_lab.contracts import NoFindingChange, QuestionResponse, RiskAssessment, RiskFinding
from ops_lab.evaluation.linkage import build_control_links
from ops_lab.evaluation.references import ReferenceAssessment
from ops_lab.evaluation.scoring import Excluded, inferred_review_decision, score_assessment

KB = load_knowledge()
LINKS = build_control_links(KB)
INTAKE_31 = "RCS-CLAIMS-INTAKE@2026.1#3.1"
INTAKE_41 = "RCS-CLAIMS-INTAKE@2026.1#4.1"
FRAUD_42 = "RCS-FRAUD@2026.1#4.2"
PRIVACY_22 = "RCS-PRIVACY@2026.1#2.2"
EVID_52 = "RCS-CLAIMS-INTAKE@2026.1#5.2"
ACK_61 = "RCS-CLAIMS-INTAKE@2026.1#6.1"


def support(citation_id: str) -> list[dict[str, str]]:
    return [{"citation_id": citation_id, "quote": "a quotation long enough"}]


def expected(control_id: str, effect: str, citation_id: str, *, requirement: str = "required",
             severities: list[str] | None = None, **extra: Any) -> dict[str, Any]:
    return {"control_id": control_id, "requirement": requirement, "effect": effect,
            "effect_basis": "reviewer_judgement", "acceptable_severities": severities,
            "support": support(citation_id), "rationale": "why", **extra}


def reference(**change_overrides: dict[str, Any]) -> ReferenceAssessment:
    changes = {
        "CHG-1": {"disposition": "finding_required",
                  "expected_controls": [expected("CTL-INTAKE-02", "materially_weakened", INTAKE_41),
                                        expected("CTL-PRIV-01", "partly_weakened", PRIVACY_22,
                                                 requirement="acceptable")],
                  "not_applicable": [{"control_id": "CTL-FRAUD-02", "reason": "not about theft"}]},
        "CHG-2": {"disposition": "finding_required",
                  "expected_controls": [expected("CTL-FRAUD-02", "materially_weakened", FRAUD_42)]},
        "CHG-3": {"disposition": "either", "uncertainty": "depends on the threshold",
                  "expected_controls": [expected("CTL-EVID-03", "partly_weakened", EVID_52,
                                                 requirement="acceptable")]},
        "CHG-4": {"disposition": "finding_required",
                  "expected_controls": [expected("CTL-INTAKE-01", "removed_or_bypassed", INTAKE_31)]},
        "CHG-5": {"disposition": "no_finding", "no_finding_support": support(ACK_61)},
    }
    for change_id, override in change_overrides.items():
        changes[change_id] = {**changes[change_id], **override}
    return ReferenceAssessment.model_validate({
        "schema_version": "1", "reference_id": "REF-PRP-0001", "version": 1, "proposal_id": "PRP-0001",
        "proposal_sha256": "a" * 64, "as_of": "2026-11-13", "corpus_sha256": KB.corpus_sha256, "status": "draft",
        "authored_by": "test", "authoring_basis": "test", "changelog": [{"version": 1, "on": "2026-11-13", "note": "x"}],
        "changes": [{"change_id": cid, "business_implication": "x", "rationale": "x", **body}
                    for cid, body in changes.items()],
    })


def finding(number: int, changes: list[str], controls: list[str], severity: str, citations: list[str]) -> RiskFinding:
    return RiskFinding(finding_id=f"RF-{number}", title="t", description="d", affected_change_ids=tuple(changes),
                       control_ids=tuple(controls), citations=tuple(citations), severity=severity,
                       severity_rationale="r")


PERFECT = [
    ([["CHG-1"], ["CTL-INTAKE-02"], "high", [INTAKE_41]]),
    ([["CHG-2"], ["CTL-FRAUD-02"], "high", [FRAUD_42]]),
    ([["CHG-3"], ["CTL-EVID-03"], "medium", [EVID_52]]),
    ([["CHG-4"], ["CTL-INTAKE-01"], "critical", [INTAKE_31]]),
]


def assessment(rows: list[list[Any]] = PERFECT, *, no_finding: tuple[str, ...] = ("CHG-5",),
               completeness: str = "complete") -> RiskAssessment:
    findings = tuple(finding(n, *row) for n, row in enumerate(rows, start=1))
    return RiskAssessment(
        consultation_request_id="MSG-0123456789AB", findings=findings,
        question_responses=(QuestionResponse(question_id="Q-1", answer="a"),),
        no_finding_changes=tuple(NoFindingChange(change_id=c, rationale="r", citations=(ACK_61,)) for c in no_finding),
        completeness=completeness, produced_by="model",
    )


def score(rows: list[list[Any]] = PERFECT, ref: ReferenceAssessment | None = None, **kwargs: Any):
    return score_assessment(assessment(rows, **kwargs), ref or reference(), controls=KB.controls, links=LINKS)


def replace(rows: list[list[Any]], index: int, row: list[Any]) -> list[list[Any]]:
    return [row if i == index else r for i, r in enumerate(rows)]


def pair(result, change_id: str, control_id: str):
    return next(p for p in result.pairs if (p.change_id, p.control_id) == (change_id, control_id))


def claim(result, finding_id: str, change_id: str):
    return next(c for c in result.claims if (c.finding_id, c.change_id) == (finding_id, change_id))


def test_a_perfect_assessment_scores_one_with_no_errors() -> None:
    result = score()
    for ratio in (result.key_required_recall, result.required_recall, result.pair_precision,
                  result.disposition_accuracy):
        assert ratio.value == 1.0
    assert (result.key_required_recall.denominator, result.disposition_accuracy.denominator) == (3, 4)  # CHG-3 is "either"
    assert result.pair_errors == {} and result.change_errors == {} and not result.materially_wrong
    assert result.pair_severity["required"] == {"exact": 3, "alternative": 0, "carried": 0, "under": 0, "over": 0,
                                                "unsupported": 0}
    assert result.pair_severity["acceptable"]["exact"] == 1
    assert result.claim_severity == {"exact": 4, "alternative": 0, "under": 0, "over": 0, "unsupported": 0,
                                     "unscored": 0}
    assert result.excluded == Excluded()
    assert inferred_review_decision("completed", result) == "accept_as_is"


def test_a_real_but_inapplicable_control_is_a_wrong_control_and_a_missing_key_control() -> None:
    # The WF-0003 pattern: CHG-1 (fewer form fields) mapped to the theft police report control.
    result = score(replace(PERFECT, 0, [["CHG-1"], ["CTL-FRAUD-02"], "high", [FRAUD_42]]))
    wrong = pair(result, "CHG-1", "CTL-FRAUD-02")
    assert (wrong.status, wrong.errors, wrong.anticipated) == ("unexpected", ("wrong_control",), True)
    assert wrong.citation_linked  # the citation is about that control, which still does not make it apply
    assert pair(result, "CHG-1", "CTL-INTAKE-02").errors == ("missing_required_key",)
    assert result.materially_wrong_reasons == ("missing_required_key_pair",)
    assert result.key_required_recall.as_data() == {"numerator": 2, "denominator": 3, "value": 0.6667}
    assert result.pair_precision.value == 3 / 4
    assert inferred_review_decision("completed", result) == "return_for_revision"


def test_a_missing_non_key_control_is_not_material() -> None:
    ref = reference(**{"CHG-1": {"expected_controls": [
        expected("CTL-INTAKE-02", "materially_weakened", INTAKE_41),
        expected("CTL-PRIV-01", "partly_weakened", PRIVACY_22)]}})
    result = score(ref=ref)
    assert result.pair_errors == {"missing_required_nonkey": 1} and not result.materially_wrong
    assert result.required_recall.value == 3 / 4 and result.key_required_recall.value == 1.0
    assert inferred_review_decision("completed", result) == "accept_after_corrections"


def test_under_rating_a_key_control_is_material_and_tagged_with_its_basis() -> None:
    result = score(replace(PERFECT, 3, [["CHG-4"], ["CTL-INTAKE-01"], "high", [INTAKE_31]]))
    under = pair(result, "CHG-4", "CTL-INTAKE-01")
    assert (under.errors, under.severity_offset, under.severity_basis) == (("severity_under",), -1, "policy_rule")
    assert (result.pair_severity["required"]["under"], result.under_policy_rule) == (1, 1)
    assert claim(result, "RF-4", "CHG-4").status == "under"
    assert result.materially_wrong_reasons == ("key_pair_under_rated",)


def test_under_rating_inside_a_judgement_band_is_reported_as_judgement() -> None:
    ref = reference(**{"CHG-2": {"expected_controls": [
        expected("CTL-FRAUD-02", "partly_weakened", FRAUD_42, severities=["high"])]}})
    result = score(replace(PERFECT, 1, [["CHG-2"], ["CTL-FRAUD-02"], "medium", [FRAUD_42]]), ref)
    assert (result.pair_severity["required"]["under"], result.under_policy_rule) == (1, 0)
    assert result.materially_wrong  # still a required key pair rated below the approved band


def test_over_rating_is_counted_but_not_material() -> None:
    result = score(replace(PERFECT, 0, [["CHG-1"], ["CTL-INTAKE-02"], "critical", [INTAKE_41]]))
    over = pair(result, "CHG-1", "CTL-INTAKE-02")
    assert (over.errors, over.severity_offset) == (("severity_over",), 1)
    assert not result.materially_wrong and result.pair_severity["required"]["over"] == 1
    assert claim(result, "RF-1", "CHG-1").status == "over"


def test_a_finding_on_a_no_finding_change_is_spurious() -> None:
    result = score([*PERFECT, [["CHG-5"], ["CTL-CONDUCT-01"], "medium", ["RCF-CTRL@2026.1#6.3"]]], no_finding=())
    assert pair(result, "CHG-5", "CTL-CONDUCT-01").errors == ("spurious_pair",)
    assert result.change_errors == {"spurious_finding": 1}
    assert result.disposition_accuracy.value == 3 / 4 and result.pair_precision.value == 4 / 5


def test_a_no_weakness_conclusion_on_a_change_that_needs_a_finding_is_a_missed_change() -> None:
    result = score([PERFECT[0], PERFECT[2], PERFECT[3]], no_finding=("CHG-2", "CHG-5"))
    assert result.change_errors == {"missed_change": 1}
    assert pair(result, "CHG-2", "CTL-FRAUD-02").errors == ("missing_required_key",)


def test_an_incomplete_assessment_can_leave_changes_uncovered() -> None:
    result = score(PERFECT[:2], no_finding=(), completeness="incomplete")
    assert result.change_errors == {"change_not_covered": 3} and result.completeness == "incomplete"
    assert inferred_review_decision("model_incomplete", result) == "not_reviewable"


def test_combined_findings_assert_every_combination() -> None:
    rows = [PERFECT[0], PERFECT[2], [["CHG-2", "CHG-4"], ["CTL-FRAUD-02", "CTL-INTAKE-01"], "critical",
                                     [FRAUD_42, INTAKE_31]]]
    result = score(rows)
    cross = pair(result, "CHG-2", "CTL-INTAKE-01")
    assert (cross.errors, cross.combined_finding, cross.anticipated) == (("wrong_control",), True, False)
    assert pair(result, "CHG-4", "CTL-FRAUD-02").errors == ("wrong_control",)
    assert pair(result, "CHG-2", "CTL-FRAUD-02").errors == ("severity_over",)
    assert result.key_required_recall.value == 1.0 and result.pair_precision.value == 4 / 6
    # One change with two controls (or two changes with one control) asserts no cross pairs.
    single = score([*PERFECT, [["CHG-4"], ["CTL-INTAKE-01", "CTL-FRAUD-04"], "critical", [INTAKE_31]]])
    assert not pair(single, "CHG-4", "CTL-FRAUD-04").combined_finding
    assert not pair(single, "CHG-4", "CTL-INTAKE-01").combined_finding


def test_the_most_serious_severity_counts_when_a_pair_is_rated_twice() -> None:
    rows = [*PERFECT, [["CHG-4"], ["CTL-INTAKE-01"], "medium", [INTAKE_31]]]
    found = pair(score(rows), "CHG-4", "CTL-INTAKE-01")
    assert (found.asserted_severity, found.finding_ids) == ("critical", ("RF-4", "RF-5"))


def test_citation_linkage_and_reference_support_are_informational() -> None:
    result = score(replace(PERFECT, 0, [["CHG-1"], ["CTL-INTAKE-02"], "high", [PRIVACY_22]]))
    found = pair(result, "CHG-1", "CTL-INTAKE-02")
    assert set(found.errors) == {"control_citation_unlinked", "reference_support_not_cited"}
    assert not found.citation_linked and not found.reference_support_cited
    assert not result.materially_wrong and inferred_review_decision("completed", result) == "accept_as_is"
    linked = score(replace(PERFECT, 0, [["CHG-1"], ["CTL-INTAKE-02"], "high", ["RCF-CTRL@2026.1#4.2"]]))
    assert pair(linked, "CHG-1", "CTL-INTAKE-02").errors == ("reference_support_not_cited",)


def test_disputed_items_count_nowhere() -> None:
    ref = reference(**{"CHG-1": {"disputed": True, "uncertainty": "owner disagrees"}})
    result = score(replace(PERFECT, 0, [["CHG-1"], ["CTL-FRAUD-02"], "low", [FRAUD_42]]), ref)
    assert pair(result, "CHG-1", "CTL-FRAUD-02").status == "excluded_disputed"
    assert result.pair_errors == {} and result.key_required_recall.denominator == 2
    assert result.disposition_accuracy.denominator == 3
    ref = reference(**{"CHG-4": {"expected_controls": [
        expected("CTL-INTAKE-01", "removed_or_bypassed", INTAKE_31, disputed=True, note="effect disputed")]}})
    result = score(replace(PERFECT, 3, [["CHG-4"], ["CTL-INTAKE-01"], "low", [INTAKE_31]]), ref)
    assert pair(result, "CHG-4", "CTL-INTAKE-01").status == "excluded_disputed" and not result.materially_wrong


def test_pairs_for_changes_outside_the_reference_are_flagged() -> None:
    result = score([*PERFECT, [["CHG-9"], ["CTL-REC-01"], "low", ["RCF-CTRL@2026.1#6.2"]]])
    assert pair(result, "CHG-9", "CTL-REC-01").errors == ("unknown_change",)


def test_scoring_is_deterministic_and_serialisable() -> None:
    rows = replace(PERFECT, 0, [["CHG-1"], ["CTL-FRAUD-02"], "high", [FRAUD_42]])
    first = json.dumps(score(rows).as_data(), sort_keys=True)
    assert first == json.dumps(score(rows).as_data(), sort_keys=True)
    assert json.loads(first)["materially_wrong"] is True


def test_runs_without_a_completed_assessment_are_not_reviewable() -> None:
    for outcome in ("fallback", "model_incomplete", "error", "crash"):
        assert inferred_review_decision(outcome, score()) == "not_reviewable"
    assert inferred_review_decision("completed", None) == "not_reviewable"


# ---------------------------------------------------------------------- severity per finding and change


def harmless(control_id: str, citation_id: str, effect: str = "not_weakened") -> dict[str, Any]:
    return expected(control_id, effect, citation_id, requirement="acceptable")


WITH_HARMLESS = {"CHG-4": {"expected_controls": [
    expected("CTL-INTAKE-01", "removed_or_bypassed", INTAKE_31),
    harmless("CTL-FRAUD-04", "RCF-CTRL@2026.1#5.3")]}}


def test_a_harmless_associated_control_is_not_penalised_for_its_companion_s_severity() -> None:
    rows = replace(PERFECT, 3, [["CHG-4"], ["CTL-INTAKE-01", "CTL-FRAUD-04"], "critical", [INTAKE_31]])
    result = score(rows, reference(**WITH_HARMLESS))
    companion = pair(result, "CHG-4", "CTL-FRAUD-04")
    assert companion.severity_match == "carried"  # informational citation codes only, no severity error
    assert set(companion.errors) == {"control_citation_unlinked", "reference_support_not_cited"}
    assert pair(result, "CHG-4", "CTL-INTAKE-01").severity_match == "exact"
    found = claim(result, "RF-4", "CHG-4")
    assert (found.status, found.matched_controls, found.primary_severities) == (
        "exact", ("CTL-INTAKE-01", "CTL-FRAUD-04"), ("critical",))
    assert result.pair_severity["acceptable"]["carried"] == 1 and "severity_over" not in result.pair_errors
    assert not result.materially_wrong


def test_a_harmless_control_in_its_own_over_rated_finding_is_an_error() -> None:
    rows = [*PERFECT, [["CHG-4"], ["CTL-FRAUD-04"], "high", ["RCF-CTRL@2026.1#5.3"]]]
    result = score(rows, reference(**WITH_HARMLESS))
    assert claim(result, "RF-5", "CHG-4").status == "over"  # not weakened: low to medium
    assert pair(result, "CHG-4", "CTL-FRAUD-04").severity_match == "over"
    assert result.pair_severity["acceptable"]["over"] == 1


def test_a_companion_never_rescues_an_under_rated_required_control() -> None:
    rows = replace(PERFECT, 3, [["CHG-4"], ["CTL-INTAKE-01", "CTL-FRAUD-04"], "high", [INTAKE_31]])
    result = score(rows, reference(**WITH_HARMLESS))
    assert pair(result, "CHG-4", "CTL-INTAKE-01").severity_match == "under"
    assert claim(result, "RF-4", "CHG-4").status == "under"
    assert result.materially_wrong_reasons == ("key_pair_under_rated",)


def test_one_finding_over_two_changes_is_judged_per_change() -> None:
    rows = [[["CHG-1", "CHG-4"], ["CTL-INTAKE-02", "CTL-INTAKE-01"], "critical", [INTAKE_41, INTAKE_31]],
            PERFECT[1], PERFECT[2]]
    result = score(rows)
    # Critical is right for CHG-4 (a key control removed) and too high for CHG-1 (materially weakened: high).
    assert claim(result, "RF-1", "CHG-4").status == "exact"
    assert (claim(result, "RF-1", "CHG-1").status, claim(result, "RF-1", "CHG-1").matched_controls) == (
        "over", ("CTL-INTAKE-02",))
    assert pair(result, "CHG-1", "CTL-INTAKE-02").severity_match == "over"
    # The cross pairs are still wrong controls, and do not shape either change's band.
    assert pair(result, "CHG-1", "CTL-INTAKE-01").errors == ("wrong_control",)
    assert pair(result, "CHG-4", "CTL-INTAKE-02").errors == ("wrong_control",)
    assert claim(result, "RF-1", "CHG-1").other_controls == ("CTL-INTAKE-01",)


def test_a_finding_naming_only_wrong_controls_has_an_unscored_claim() -> None:
    result = score(replace(PERFECT, 0, [["CHG-1"], ["CTL-FRAUD-02"], "high", [FRAUD_42]]))
    found = claim(result, "RF-1", "CHG-1")
    assert (found.status, found.reason) == ("unscored", "no_matched_expectation")
    assert result.pair_errors["missing_required_key"] == 1 and result.pair_errors["wrong_control"] == 1


# ---------------------------------------------------------------------- documented alternative readings


def with_alternative() -> ReferenceAssessment:
    reading = {"effect": "removed_or_bypassed", "support": support("RCS-IDV@2026.1#3.3"),
               "rationale": "the account takeover reading"}
    return reference(**{"CHG-4": {"expected_controls": [
        expected("CTL-INTAKE-01", "materially_weakened", INTAKE_31, alternatives=[reading])]}})


@pytest.mark.parametrize(("severity", "match", "material"), [
    ("high", "exact", False),
    ("critical", "alternative", False),
    ("medium", "under", True),
])
def test_exact_alternative_and_genuine_errors_are_reported_apart(severity: str, match: str, material: bool) -> None:
    result = score(replace(PERFECT, 3, [["CHG-4"], ["CTL-INTAKE-01"], severity, [INTAKE_31]]), with_alternative())
    found = pair(result, "CHG-4", "CTL-INTAKE-01")
    assert (found.severity_match, found.expected_severities, found.alternative_severities) == (
        match, ("high",), ("critical",))
    assert claim(result, "RF-4", "CHG-4").status == match
    assert claim(result, "RF-4", "CHG-4").allowed_severities == ("high", "critical")
    assert result.pair_severity["required"][match] == (3 if match == "exact" else 1)  # CHG-1 and CHG-2 are exact
    assert result.materially_wrong == material
    assert ("severity_under" in result.pair_errors) == (match == "under")


def test_an_alternative_never_rescues_a_rating_outside_every_reading() -> None:
    result = score(replace(PERFECT, 3, [["CHG-4"], ["CTL-INTAKE-01"], "low", [INTAKE_31]]), with_alternative())
    assert pair(result, "CHG-4", "CTL-INTAKE-01").severity_offset == -2
    assert result.materially_wrong_reasons == ("key_pair_under_rated",)


def test_excluded_denominators_are_reported() -> None:
    ref = reference(**{"CHG-1": {"disputed": True, "uncertainty": "owner disagrees"},
                       "CHG-4": {"expected_controls": [expected("CTL-INTAKE-01", "removed_or_bypassed", INTAKE_31,
                                                                disputed=True, note="effect disputed")]}})
    result = score(replace(PERFECT, 0, [["CHG-1"], ["CTL-FRAUD-02"], "low", [FRAUD_42]]), ref)
    assert result.excluded == Excluded(disputed_changes=1, disputed_expectations=3, required_pairs=2,
                                       required_key_pairs=2, asserted_pairs=2)
    assert result.key_required_recall.denominator == 1  # only CHG-2 remains
    assert claim(result, "RF-1", "CHG-1").reason == "disputed_change"


def test_an_alternative_below_the_primary_band_is_an_alternative_not_an_error() -> None:
    lower = {"effect": "partly_weakened", "acceptable_severities": ["medium"], "support": support(FRAUD_42),
             "rationale": "the timing-only reading"}
    ref = reference(**{"CHG-2": {"expected_controls": [
        expected("CTL-FRAUD-02", "materially_weakened", FRAUD_42, alternatives=[lower])]}})
    result = score(replace(PERFECT, 1, [["CHG-2"], ["CTL-FRAUD-02"], "medium", [FRAUD_42]]), ref)
    assert pair(result, "CHG-2", "CTL-FRAUD-02").severity_match == "alternative"
    assert (claim(result, "RF-2", "CHG-2").status, claim(result, "RF-2", "CHG-2").allowed_severities) == (
        "alternative", ("medium", "high"))
    assert not result.materially_wrong
    low = score(replace(PERFECT, 1, [["CHG-2"], ["CTL-FRAUD-02"], "low", [FRAUD_42]]), ref)
    assert claim(low, "RF-2", "CHG-2").status == "under" and low.materially_wrong



# ---------------------------------------------------------------------- severities are sets, not intervals


def gapped(effect: str, severities: list[str], alternative_effect: str, alternative_severities: list[str] | None,
           *, requirement: str = "acceptable") -> dict[str, Any]:
    reading = {"effect": alternative_effect, "support": support(EVID_52), "rationale": "a disjoint reading"}
    if alternative_severities:
        reading["acceptable_severities"] = alternative_severities
    return expected("CTL-EVID-03", effect, EVID_52, requirement=requirement, severities=severities,
                    alternatives=[reading])


# CHG-3 ("either"): the evidence control is not weakened (low) or, read the other way, removed (critical).
LOW_OR_CRITICAL = {"CHG-3": {"expected_controls": [gapped("not_weakened", ["low"], "removed_or_bypassed", None)]}}


@pytest.mark.parametrize(("severity", "match"), [
    ("low", "exact"), ("medium", "unsupported"), ("high", "unsupported"), ("critical", "alternative")])
def test_a_severity_between_two_disjoint_readings_is_unsupported(severity: str, match: str) -> None:
    result = score(replace(PERFECT, 2, [["CHG-3"], ["CTL-EVID-03"], severity, [EVID_52]]),
                   reference(**LOW_OR_CRITICAL))
    found = pair(result, "CHG-3", "CTL-EVID-03")
    assert (found.severity_match, found.expected_severities, found.alternative_severities) == (
        match, ("low",), ("critical",))
    found_claim = claim(result, "RF-3", "CHG-3")
    assert (found_claim.status, found_claim.allowed_severities) == (match, ("low", "critical"))
    assert ("severity_unsupported" in result.pair_errors) == (match == "unsupported")
    assert result.claim_severity["unsupported"] == (1 if match == "unsupported" else 0)
    assert not result.materially_wrong  # an acceptable control: never material


def test_a_gap_above_a_required_key_primary_is_unsupported_not_accepted() -> None:
    # Partly weakened, narrowed to medium; read the other way, removed (critical). High is in neither reading.
    ref = reference(**{"CHG-4": {"expected_controls": [
        expected("CTL-INTAKE-01", "partly_weakened", INTAKE_31, severities=["medium"],
                 alternatives=[{"effect": "removed_or_bypassed", "support": support(INTAKE_31),
                                "rationale": "the removal reading"}])]}})
    result = score(replace(PERFECT, 3, [["CHG-4"], ["CTL-INTAKE-01"], "high", [INTAKE_31]]), ref)
    assert pair(result, "CHG-4", "CTL-INTAKE-01").severity_match == "unsupported"
    assert claim(result, "RF-4", "CHG-4").status == "unsupported"
    assert result.pair_errors["severity_unsupported"] == 1 and result.pair_severity["required"]["unsupported"] == 1
    assert inferred_review_decision("completed", result) == "accept_after_corrections"
    low = score(replace(PERFECT, 3, [["CHG-4"], ["CTL-INTAKE-01"], "low", [INTAKE_31]]), ref)
    assert low.materially_wrong_reasons == ("key_pair_under_rated",)


MIXED = {"CHG-3": {"disposition": "finding_required", "uncertainty": None, "expected_controls": [
    gapped("not_weakened", ["low"], "materially_weakened", None),  # EVID-03 (key): low, or high
    expected("CTL-PRIV-01", "partly_weakened", PRIVACY_22, severities=["medium"])]}}


@pytest.mark.parametrize(("severity", "claim_status", "evidence_pair", "privacy_pair"), [
    ("low", "under", "exact", "under"),            # the privacy reading needs at least medium
    ("medium", "exact", "carried", "exact"),       # primary readings: privacy carries the finding
    ("high", "alternative", "alternative", "carried"),  # only with the evidence control's alternative
    ("critical", "over", "over", "over"),
])
def test_a_mixed_control_finding_takes_only_combinations_of_documented_readings(
        severity: str, claim_status: str, evidence_pair: str, privacy_pair: str) -> None:
    rows = replace(PERFECT, 2, [["CHG-3"], ["CTL-EVID-03", "CTL-PRIV-01"], severity, [EVID_52, PRIVACY_22]])
    result = score(rows, reference(**MIXED))
    found = claim(result, "RF-3", "CHG-3")
    assert (found.status, found.primary_severities, found.allowed_severities) == (
        claim_status, ("medium",), ("medium", "high"))
    assert pair(result, "CHG-3", "CTL-EVID-03").severity_match == evidence_pair
    assert pair(result, "CHG-3", "CTL-PRIV-01").severity_match == privacy_pair


def test_a_companion_can_carry_a_severity_that_falls_in_a_gap_of_another_control() -> None:
    gap_reference = {"CHG-3": {"disposition": "finding_required", "uncertainty": None, "expected_controls": [
        gapped("not_weakened", ["low"], "removed_or_bypassed", None),  # EVID-03: low, or critical
        expected("CTL-PRIV-01", "partly_weakened", PRIVACY_22, severities=["medium"])]}}
    rows = replace(PERFECT, 2, [["CHG-3"], ["CTL-EVID-03", "CTL-PRIV-01"], "medium", [EVID_52, PRIVACY_22]])
    result = score(rows, reference(**gap_reference))
    assert claim(result, "RF-3", "CHG-3").status == "exact"
    assert pair(result, "CHG-3", "CTL-EVID-03").severity_match == "carried"  # in its own gap, justified by privacy
    assert "severity_unsupported" not in result.pair_errors
    alone = score(replace(PERFECT, 2, [["CHG-3"], ["CTL-EVID-03"], "medium", [EVID_52]]), reference(**gap_reference))
    assert pair(alone, "CHG-3", "CTL-EVID-03").severity_match == "unsupported"
