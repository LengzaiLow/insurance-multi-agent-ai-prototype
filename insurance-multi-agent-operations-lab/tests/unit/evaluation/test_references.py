"""Reference assessment schema, corpus checks, severity bands and the evaluation manifest."""

from __future__ import annotations

import copy
import json
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from fakes import load_knowledge

from ops_lab.contracts import ProcessChangeProposal, ProposedChange
from ops_lab.evaluation.references import (
    EvaluationManifest,
    ReferenceAssessment,
    ReferenceInvalid,
    expected_severity,
    file_sha256,
    load_manifest,
    load_reference,
    manifest_problems,
    parse_reference,
    policy_versions_in_force,
    reference_problems,
    severity_readings,
)

KB = load_knowledge()
AS_OF = "2026-11-13"
IDV_QUOTE = "Removing or skipping re-verification for existing customers would remove key control CTL-INTAKE-01"
ACK_QUOTE = "An automated acknowledgement is acceptable if it gives the claim number and next steps"

PROPOSAL = ProcessChangeProposal(
    title="Test proposal", process_area="motor_claims_intake", problem_statement="A test problem.",
    proposed_changes=(ProposedChange(change_id="CHG-1", summary="Skip identity re-verification for existing customers"),
                      ProposedChange(change_id="CHG-2", summary="Send an automatic acknowledgement")),
    submitted_by="STF-001",
)


def valid() -> dict[str, Any]:
    return {
        "schema_version": "1", "reference_id": "REF-PRP-9001", "version": 1, "proposal_id": "PRP-9001",
        "proposal_sha256": "a" * 64, "as_of": AS_OF, "corpus_sha256": KB.corpus_sha256, "status": "draft",
        "authored_by": "test author", "authoring_basis": "the fictional policy corpus only",
        "policy_versions": policy_versions_in_force(KB, date(2026, 11, 13)),
        "changelog": [{"version": 1, "on": AS_OF, "note": "first draft"}],
        "changes": [
            {"change_id": "CHG-1", "business_implication": "Faster lodgement for signed-in customers.",
             "disposition": "finding_required", "rationale": "Re-verification is mandatory.",
             "expected_controls": [{
                 "control_id": "CTL-INTAKE-01", "requirement": "required", "effect": "removed_or_bypassed",
                 "effect_basis": "stated_in_source", "rationale": "The standard says so.",
                 "support": [{"citation_id": "RCS-CLAIMS-INTAKE@2026.1#3.1", "quote": IDV_QUOTE}]}],
             "not_applicable": [{"control_id": "CTL-FRAUD-02", "reason": "Not a theft claim change."}]},
            {"change_id": "CHG-2", "business_implication": "Customers hear back sooner.",
             "disposition": "no_finding", "rationale": "Automated acknowledgements are allowed.",
             "no_finding_support": [{"citation_id": "RCS-CLAIMS-INTAKE@2026.1#6.1", "quote": ACK_QUOTE}]},
        ],
    }


def problems_of(data: dict[str, Any], **kwargs: Any) -> set[str]:
    reference = ReferenceAssessment.model_validate(data)
    return {p.code for p in reference_problems(reference, controls=KB.controls, kb=KB, **kwargs)}


def control(data: dict[str, Any], change: int = 0, index: int = 0) -> dict[str, Any]:
    return data["changes"][change]["expected_controls"][index]


def test_a_valid_reference_has_no_problems() -> None:
    assert problems_of(valid(), proposal=PROPOSAL) == set()


def test_unknown_fields_and_bad_ids_are_schema_errors() -> None:
    data = valid()
    data["changes"][0]["severity"] = "critical"  # severity is never free text
    with pytest.raises(ReferenceInvalid) as caught:
        parse_reference(json.dumps(data))
    assert {p.code for p in caught.value.problems} == {"schema"}
    data = valid()
    control(data)["control_id"] = "INTAKE-01"
    with pytest.raises(ReferenceInvalid):
        parse_reference(json.dumps(data))


@pytest.mark.parametrize(("control_id", "code"), [("CTL-INTAKE-77", "unknown_control"),
                                                  ("CTL-INTAKE-00", "retired_control")])
def test_controls_must_be_active_catalogue_entries(control_id: str, code: str) -> None:
    data = valid()
    control(data)["control_id"] = control_id
    assert code in problems_of(data)
    data = valid()
    data["changes"][0]["not_applicable"][0]["control_id"] = control_id
    assert code in problems_of(data)


def test_severity_must_lie_inside_the_policy_range() -> None:
    data = valid()
    control(data)["acceptable_severities"] = ["high"]  # key control removed -> critical only
    assert "severity_outside_policy" in problems_of(data)
    control(data)["acceptable_severities"] = ["critical"]
    assert problems_of(data) == set()


def test_severities_must_be_adjacent() -> None:
    data = valid()
    entry = control(data)
    entry.update(effect="partly_weakened", effect_basis="reviewer_judgement", acceptable_severities=["medium", "medium"])
    assert "severity_not_contiguous" in problems_of(data)
    entry["acceptable_severities"] = []
    assert "severity_not_contiguous" in problems_of(data)


def test_expected_severity_reports_whether_the_policy_or_a_reviewer_fixed_it() -> None:
    entry = ReferenceAssessment.model_validate(valid()).changes[0].expected_controls[0]
    fixed = expected_severity(entry, key_control=True)
    assert (fixed.severities, fixed.basis) == (("critical",), "policy_rule")
    partly = entry.model_copy(update={"effect": "partly_weakened"})
    assert expected_severity(partly, key_control=True).severities == ("medium", "high")
    assert expected_severity(partly, key_control=True).basis == "reviewer_judgement"
    narrowed = partly.model_copy(update={"acceptable_severities": ("medium",)})
    result = expected_severity(narrowed, key_control=True)
    assert (result.minimum, result.maximum, result.basis) == ("medium", "medium", "reviewer_judgement")


def test_dispositions_must_match_their_controls() -> None:
    data = valid()
    control(data)["requirement"] = "acceptable"
    assert "disposition_requires_control" in problems_of(data)
    data = valid()
    data["changes"][1]["expected_controls"] = [copy.deepcopy(control(valid()))]
    assert "no_finding_has_controls" in problems_of(data)
    data = valid()
    data["changes"][1]["no_finding_support"] = []
    assert "no_finding_without_support" in problems_of(data)
    data = valid()
    data["changes"][0]["disposition"] = "either"
    codes = problems_of(data)
    assert {"either_has_required_control", "uncertainty_missing"} <= codes


def test_disputes_and_required_controls_need_substance() -> None:
    data = valid()
    control(data)["disputed"] = True
    assert "disputed_without_note" in problems_of(data)
    data = valid()
    data["changes"][0]["disputed"] = True
    assert "uncertainty_missing" in problems_of(data)
    data = valid()
    control(data).update(effect="not_weakened", effect_basis="reviewer_judgement")
    assert "required_not_weakened" in problems_of(data)


def test_a_legal_breach_override_needs_a_source() -> None:
    data = valid()
    control(data)["likely_breach_of_law"] = True
    assert "breach_without_support" in problems_of(data)
    control(data)["breach_support"] = [{"citation_id": "RCS-CLAIMS-INTAKE@2026.1#3.1", "quote": IDV_QUOTE}]
    assert problems_of(data) == set()


def test_a_control_is_listed_once_per_change() -> None:
    data = valid()
    data["changes"][0]["not_applicable"].append({"control_id": "CTL-INTAKE-01", "reason": "also rejected"})
    assert "control_listed_twice" in problems_of(data)


@pytest.mark.parametrize(("citation_id", "quote", "code"), [
    ("RCS-CLAIMS-INTAKE@2026.1#9.9", IDV_QUOTE, "unknown_section"),
    ("RCS-IDV@2027.1#3.2", "Re-verification at lodgement cannot be skipped for existing customers",
     "section_not_in_force"),  # in force only from 2027-01-01
    ("RCS-CLAIMS-INTAKE@2026.1#3.1", "Existing customers need no further verification at lodgement",
     "quote_not_in_section"),
    ("RCS-CLAIMS-INTAKE@2026.1#3.1", None, "quote_missing"),
    ("RCS-FRAUD-IND@2026.1#2.1", "Each claim receives a fraud indicator score", "confidential_quote"),
])
def test_supporting_sections_are_checked_against_the_corpus(citation_id: str, quote: str | None, code: str) -> None:
    data = valid()
    control(data)["support"] = [{"citation_id": citation_id, "quote": quote}]
    assert code in problems_of(data)


def test_confidential_sections_may_be_cited_without_a_quote() -> None:
    data = valid()
    control(data)["support"].append({"citation_id": "RCS-FRAUD-IND@2026.1#2.1"})
    assert problems_of(data) == set()


def test_changes_must_match_the_proposal() -> None:
    data = valid()
    data["changes"] = data["changes"][:1]
    assert "change_missing" in problems_of(data, proposal=PROPOSAL)
    data = valid()
    data["changes"][1]["change_id"] = "CHG-7"
    assert {"change_not_in_proposal", "change_missing"} <= problems_of(data, proposal=PROPOSAL)
    data = valid()
    data["changes"].append(copy.deepcopy(data["changes"][1]))
    assert "duplicate_change" in problems_of(data)
    assert "proposal_sha_mismatch" in problems_of(valid(), proposal_sha256="b" * 64)


def test_header_rules() -> None:
    data = valid()
    data["status"] = "approved"
    assert "approval_incomplete" in problems_of(data)
    data.update(reviewed_by="project owner", approved_on=AS_OF, approval_scope="project review only")
    assert problems_of(data) == set()
    data = valid()
    data["reference_id"] = "REF-PRP-9002"
    assert "reference_id_mismatch" in problems_of(data)
    data = valid()
    data["version"] = 2
    assert "changelog_version" in problems_of(data)
    data = valid()
    data["corpus_sha256"] = "c" * 64
    assert "corpus_changed" in problems_of(data)


def test_load_reference_hashes_the_file_and_refuses_invalid_files(tmp_path: Path) -> None:
    proposal_path = tmp_path / "PRP-9001.json"
    proposal_path.write_text(PROPOSAL.model_dump_json(), encoding="utf-8")
    data = valid()
    data["proposal_sha256"] = file_sha256(proposal_path)
    path = tmp_path / "REF-PRP-9001.v1.json"
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    loaded = load_reference(path, controls=KB.controls, kb=KB, proposal_path=proposal_path)
    assert loaded.sha256 == file_sha256(path) and len(loaded.sha256) == 64
    assert load_reference(path, controls=KB.controls).sha256 == loaded.sha256  # stable
    data["changes"][0]["expected_controls"][0]["control_id"] = "CTL-INTAKE-00"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ReferenceInvalid) as caught:
        load_reference(path, controls=KB.controls, kb=KB)
    assert "retired_control" in {p.code for p in caught.value.problems}


# ---------------------------------------------------------------------- alternative readings

TAKEOVER = {"citation_id": "RCS-IDV@2026.1#3.3",
            "quote": "For 30 days after a change, claim lodgement requires full verification"}


def with_alternatives(*alternatives: dict, effect: str = "materially_weakened") -> dict:
    data = valid()
    control(data).update(effect=effect, effect_basis="reviewer_judgement", alternatives=list(alternatives))
    return data


def alternative(effect: str = "removed_or_bypassed", **extra) -> dict:
    return {"effect": effect, "support": [TAKEOVER], "rationale": "a second defensible reading", **extra}


def test_a_documented_alternative_reading_is_valid_and_ordered_after_the_primary() -> None:
    data = with_alternatives(alternative())
    assert problems_of(data) == set()
    entry = ReferenceAssessment.model_validate(data).changes[0].expected_controls[0]
    readings = severity_readings(entry, key_control=True)
    assert [(r.kind, r.effect, r.severities) for r in readings] == [
        ("primary", "materially_weakened", ("high",)), ("alternative", "removed_or_bypassed", ("critical",))]


def test_an_alternative_needs_a_rationale_and_sources() -> None:
    for broken in ({"effect": "removed_or_bypassed", "rationale": "no sources"},
                   {"effect": "removed_or_bypassed", "support": [TAKEOVER]}):
        with pytest.raises(ReferenceInvalid):
            parse_reference(json.dumps(with_alternatives(broken)))


def test_an_effect_stated_in_the_source_admits_no_alternative() -> None:
    data = valid()  # CHG-1: re-verification skipped, which the intake standard says removes the key control
    control(data)["alternatives"] = [alternative("materially_weakened")]
    assert "alternative_on_source_effect" in problems_of(data)


@pytest.mark.parametrize(("alternatives", "code"), [
    ([alternative("materially_weakened")], "alternative_duplicates_primary"),
    ([alternative(acceptable_severities=["high"])], "severity_outside_policy"),
    ([alternative(likely_breach_of_law=True)], "breach_without_support"),
    ([alternative(support=[{"citation_id": "RCS-IDV@2026.1#3.3", "quote": "biometric verification in the app"}])],
     "quote_not_in_section"),
])
def test_alternative_readings_are_checked_like_primary_ones(alternatives: list, code: str) -> None:
    assert code in problems_of(with_alternatives(*alternatives))


def test_the_readings_together_may_not_accept_every_severity() -> None:
    data = with_alternatives(alternative("not_weakened", acceptable_severities=["low"]), alternative(),
                             effect="partly_weakened")
    assert "alternatives_accept_everything" in problems_of(data)
    data = with_alternatives(alternative("not_weakened", acceptable_severities=["low"]), effect="partly_weakened")
    assert problems_of(data) == set()


# ---------------------------------------------------------------------- manifest


def manifest_data(tmp_path: Path) -> dict[str, Any]:
    for name in ("p1.json", "r1.json", "p2.json", "r2.json"):
        (tmp_path / name).write_text(name, encoding="utf-8")

    def case(pid: str, p: str, r: str) -> dict[str, Any]:
        return {"proposal_id": pid, "proposal_path": p, "proposal_sha256": file_sha256(tmp_path / p),
                "reference_path": r, "reference_sha256": file_sha256(tmp_path / r), "purpose": "test"}

    return {"schema_version": "1",
            "dev": {"version": 1, "note": "dev", "cases": [case("PRP-0001", "p1.json", "r1.json")]},
            "held_out": {"version": 1, "frozen_on": AS_OF, "note": "held out",
                         "cases": [case("PRP-0002", "p2.json", "r2.json")]},
            "changelog": [{"version": 1, "on": AS_OF, "note": "first"}]}


def test_a_valid_manifest_loads(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest_data(tmp_path)), encoding="utf-8")
    manifest = load_manifest(path)
    assert [split for split, _ in manifest.cases()] == ["dev", "held_out"]
    assert manifest.held_out.frozen_on == date(2026, 11, 13)


def test_manifest_rules(tmp_path: Path) -> None:
    data = manifest_data(tmp_path)

    def codes(d: dict[str, Any]) -> set[str]:
        return {p.code for p in manifest_problems(EvaluationManifest.model_validate(d), root=tmp_path)}

    assert codes(data) == set()
    both = copy.deepcopy(data)
    both["held_out"]["cases"][0]["proposal_id"] = "PRP-0001"
    assert "case_in_both_splits" in codes(both)
    twice = copy.deepcopy(data)
    twice["dev"]["cases"].append(copy.deepcopy(twice["dev"]["cases"][0]))
    assert "duplicate_case" in codes(twice)
    unfrozen = copy.deepcopy(data)
    unfrozen["held_out"]["frozen_on"] = None
    assert "held_out_not_frozen" in codes(unfrozen)
    (tmp_path / "r2.json").write_text("edited after freezing", encoding="utf-8")
    assert "manifest_hash_mismatch" in codes(data)
    (tmp_path / "r2.json").unlink()
    assert "manifest_file_missing" in codes(data)


# ---------------------------------------------------------------------- evaluation date and policy versions


def test_policy_versions_follow_effective_dates() -> None:
    november, january = policy_versions_in_force(KB, date(2026, 11, 13)), policy_versions_in_force(KB, date(2027, 1, 5))
    assert november["RCS-IDV"] == "2026.1" and january["RCS-IDV"] == "2027.1"  # biometrics allowed from 2027
    assert november["RCS-CLAIMS-INTAKE"] == "2026.1"
    assert policy_versions_in_force(KB, date(2026, 6, 15))["RCS-CLAIMS-INTAKE"] == "2025.1"
    assert "RCS-FRAUD-IND" not in policy_versions_in_force(KB, date(2026, 3, 1))  # in force from April


def test_a_reference_must_record_the_policy_versions_it_was_written_against() -> None:
    data = valid()
    data.pop("policy_versions")
    assert "policy_versions_missing" in problems_of(data)
    data["policy_versions"] = policy_versions_in_force(KB, date(2027, 1, 5))
    assert "policy_versions_mismatch" in problems_of(data)
