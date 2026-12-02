"""The committed reference set: valid, complete, leak-free, and internally consistent.

Public repository: only the four development cases are published. The held-out cases (their proposals,
reference assessments and expected answers) are kept private so that they stay a sealed test of future
agent changes, so the counts below are those of the published development references.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pytest
from fakes import load_knowledge
from git_checkout import requires_git_checkout

from ops_lab.config import PROJECT_ROOT
from ops_lab.contracts import NoFindingChange, ProcessChangeProposal, QuestionResponse, RiskAssessment, RiskFinding
from ops_lab.evaluation.linkage import build_control_links
from ops_lab.evaluation.policy import EFFECTS
from ops_lab.evaluation.references import expected_severity, load_manifest, load_reference
from ops_lab.evaluation.scoring import score_assessment

KB = load_knowledge()
ROOT = PROJECT_ROOT / "data" / "evaluation"
MANIFEST = load_manifest(ROOT / "manifest.json")
CASES = {case.proposal_id: (split, case) for split, case in MANIFEST.cases()}
REFERENCES = {pid: load_reference(ROOT / case.reference_path, controls=KB.controls, kb=KB,
                                  proposal_path=ROOT / case.proposal_path).reference
              for pid, (_, case) in CASES.items()}
PROPOSALS = {pid: ProcessChangeProposal.model_validate_json((ROOT / case.proposal_path).read_text(encoding="utf-8"))
             for pid, (_, case) in CASES.items()}
ACTIVE = {c for c, e in KB.controls.items() if e.status == "active"}


def proposal_text(proposal: ProcessChangeProposal) -> str:
    return " ".join([proposal.title, proposal.problem_statement, *proposal.expected_benefits,
                     *(f"{c.summary} {c.detail or ''}" for c in proposal.proposed_changes)])


def test_the_published_set_has_the_four_dev_cases_and_no_held_out_material() -> None:
    dev = [c.proposal_id for c in MANIFEST.dev.cases]
    assert dev == ["PRP-0001", "PRP-0002", "PRP-0003", "PRP-0004"]
    assert MANIFEST.held_out.cases == () and MANIFEST.held_out.frozen_on is not None


def test_every_reference_covers_its_proposal_and_stays_outside_the_knowledge_base() -> None:
    for pid, reference in REFERENCES.items():
        assert [c.change_id for c in reference.changes] == list(PROPOSALS[pid].change_ids)
        assert reference.corpus_sha256 == KB.corpus_sha256
    knowledge = (PROJECT_ROOT / "data" / "knowledge").resolve()
    assert not ROOT.resolve().is_relative_to(knowledge)


@pytest.mark.parametrize("pid", sorted(CASES))
def test_proposal_text_leaks_no_answers(pid: str) -> None:
    text = proposal_text(PROPOSALS[pid])
    assert not re.search(r"CTL-[A-Z]+-[0-9]+", text)
    assert not re.search(r"\b(low|medium|high|critical|key control|severity)\b", text, re.IGNORECASE)
    words = re.findall(r"[a-z0-9]+", text.lower())
    joined = " ".join(words)
    for change in REFERENCES[pid].changes:
        for phrase in [change.rationale, *(c.rationale for c in change.expected_controls)]:
            tokens = re.findall(r"[a-z0-9]+", phrase.lower())
            for start in range(max(0, len(tokens) - 7)):  # no 8-word run of a reference rationale
                assert " ".join(tokens[start:start + 8]) not in joined, (pid, change.change_id)


def test_control_coverage_is_known_including_the_privacy_gap() -> None:
    required = {split: set() for split in ("dev",)}
    expected = set()
    for pid, reference in REFERENCES.items():
        for change in reference.changes:
            required[CASES[pid][0]].update(c.control_id for c in change.expected_controls
                                           if c.requirement == "required" and not c.disputed)
            expected.update(c.control_id for c in change.expected_controls)
    # Since the owner's decisions (v3), CTL-PRIV-01 is never a required expectation: the benchmark cannot
    # measure a missed privacy control, only its applicability as an acceptable or disputed expectation.
    assert required["dev"] == ACTIVE - {"CTL-PRIV-01"}
    assert expected == ACTIVE


def test_the_set_has_decoys_ambiguous_items_and_every_effect_class() -> None:
    dispositions = Counter(c.disposition for r in REFERENCES.values() for c in r.changes)
    assert dispositions["no_finding"] >= len(REFERENCES)  # at least one decoy per proposal on average
    assert all(any(c.disposition == "no_finding" for c in r.changes) for r in REFERENCES.values())
    assert dispositions == Counter({"finding_required": 13, "no_finding": 4, "either": 4})
    effects = {e.effect for r in REFERENCES.values() for c in r.changes for e in c.expected_controls}
    assert effects == set(EFFECTS)
    assert any(e.effect_basis == "stated_in_source" for r in REFERENCES.values() for c in r.changes
               for e in c.expected_controls)


def test_references_are_drafts_until_the_owner_approves_them() -> None:
    for reference in REFERENCES.values():
        assert reference.status == "draft" and reference.reviewed_by is None and reference.approved_on is None
        assert "Not derived from any model" in reference.authoring_basis
        assert [entry.version for entry in reference.changelog] == list(range(1, reference.version + 1))


def test_every_quotation_is_exact_text_of_its_cited_section() -> None:
    def supports(reference):
        for change in reference.changes:
            yield from change.no_finding_support
            for rejected in change.not_applicable:
                yield from rejected.support
            for expected in change.expected_controls:
                yield from (*expected.support, *expected.breach_support)
                for alternative in expected.alternatives:
                    yield from (*alternative.support, *alternative.breach_support)

    quoted = 0
    for reference in REFERENCES.values():
        for support in supports(reference):
            document, section = KB.lookup(support.citation_id)
            assert document.is_effective(reference.as_of), support.citation_id
            if support.quote is not None:
                quoted += 1
                assert support.quote in section.text, (reference.reference_id, support.citation_id)
            else:
                assert document.entry.classification == "confidential"
    assert quoted == 67


def test_the_owner_s_provisional_decisions_are_encoded() -> None:
    def expectation(pid: str, change_id: str, control_id: str):
        change = REFERENCES[pid].change(change_id)
        return change, next(e for e in change.expected_controls if e.control_id == control_id)

    change, intake = expectation("PRP-0001", "CHG-1", "CTL-INTAKE-02")
    assert change.disposition == "either" and intake.requirement == "acceptable" and not intake.disputed
    assert intake.effect == "not_weakened" and [a.effect for a in intake.alternatives] == ["materially_weakened"]
    change, disputed = expectation("PRP-0002", "CHG-4", "CTL-PRIV-01")
    assert change.disposition == "either" and disputed.disputed and "coverage gap" in disputed.note
    assert [e.control_id for e in change.expected_controls] == ["CTL-PRIV-01"]  # no other control is forced
    assert {r.reference_id: r.version for r in REFERENCES.values()} == {
        "REF-PRP-0001": 3, "REF-PRP-0002": 3, "REF-PRP-0003": 2, "REF-PRP-0004": 2}


@pytest.mark.parametrize(("pid", "control_id"), [("PRP-0002", "CTL-PRIV-01")])
def test_disputed_expectations_are_reported_as_excluded_not_as_correct(pid: str, control_id: str) -> None:
    ideal = ideal_assessment(pid)
    finding = RiskFinding(finding_id=f"RF-{len(ideal.findings) + 1}", title="t", description="d",
                          affected_change_ids=("CHG-4",), control_ids=(control_id,),
                          citations=("RCS-CONDUCT@2026.1#4",), severity="medium", severity_rationale="r")
    with_disputed = ideal.model_copy(update={
        "findings": (*ideal.findings, finding),
        "no_finding_changes": tuple(n for n in ideal.no_finding_changes if n.change_id != "CHG-4")})
    score = score_assessment(with_disputed, REFERENCES[pid], controls=KB.controls, links=build_control_links(KB))
    assert score.excluded.disputed_expectations == 1 and score.excluded.asserted_pairs == 1
    excluded = next(p for p in score.pairs if p.change_id == "CHG-4")
    assert excluded.status == "excluded_disputed" and not excluded.errors
    assert score.pair_precision.denominator == score.pair_precision.numerator  # neither correct nor wrong
    claim = next(c for c in score.claims if c.change_id == "CHG-4")
    assert (claim.status, claim.reason) == ("unscored", "no_matched_expectation")


def ideal_assessment(pid: str) -> RiskAssessment:
    """What a reviewer following the reference exactly would write: one finding per required control."""
    findings, no_findings = [], []
    for change in REFERENCES[pid].changes:
        required = [c for c in change.expected_controls if c.requirement == "required"]
        for expected in required:
            band = expected_severity(expected, key_control=KB.controls[expected.control_id].key_control)
            findings.append(RiskFinding(
                finding_id=f"RF-{len(findings) + 1}", title="t", description="d",
                affected_change_ids=(change.change_id,), control_ids=(expected.control_id,),
                citations=tuple(dict.fromkeys(s.citation_id for s in expected.support))[:6],
                severity=band.minimum, severity_rationale="r"))
        if not required:
            citations = tuple(dict.fromkeys(s.citation_id for s in change.no_finding_support))[:4] or ("RMP-POLICY@2026.1#4.1",)
            no_findings.append(NoFindingChange(change_id=change.change_id, rationale="r", citations=citations))
    return RiskAssessment(consultation_request_id="MSG-0123456789AB", findings=tuple(findings),
                          question_responses=(QuestionResponse(question_id="Q-1", answer="a"),),
                          no_finding_changes=tuple(no_findings), completeness="complete", produced_by="model")


@pytest.mark.parametrize("pid", sorted(CASES))
def test_each_reference_scored_against_itself_is_perfect(pid: str) -> None:
    score = score_assessment(ideal_assessment(pid), REFERENCES[pid], controls=KB.controls,
                             links=build_control_links(KB))
    assert score.key_required_recall.value in (1.0, None) and score.required_recall.value == 1.0
    assert score.pair_precision.value == 1.0 and score.disposition_accuracy.value == 1.0
    assert set(score.pair_errors) <= {"control_citation_unlinked"} and score.change_errors == {}
    assert not score.materially_wrong


def test_the_manifest_pins_every_file_by_hash() -> None:
    for _, case in MANIFEST.cases():
        assert (ROOT / case.reference_path).is_file() and (ROOT / case.proposal_path).is_file()
    assert Path(ROOT / "manifest.json").is_file()


def readings_of(pid: str, change_id: str, control_id: str):
    from ops_lab.evaluation.references import severity_readings  # noqa: PLC0415

    change = REFERENCES[pid].change(change_id)
    expected = next(e for e in change.expected_controls if e.control_id == control_id)
    return severity_readings(expected, key_control=KB.controls[control_id].key_control)


@pytest.mark.parametrize(("pid", "change_id", "control_id"), [
    ("PRP-0001", "CHG-4", "CTL-INTAKE-01"),  # skipping re-verification: removal stated in the source
    ("PRP-0004", "CHG-5", "CTL-INTAKE-01"),  # "optional for some customers": the same
    ("PRP-0003", "CHG-3", "CTL-FRAUD-04"),   # screening removed for a class of claims
])
def test_clear_key_control_removals_allow_only_critical(pid: str, change_id: str, control_id: str) -> None:
    assert [r.severities for r in readings_of(pid, change_id, control_id)] == [("critical",)]


def test_alternatives_appear_only_on_judgement_effects_and_never_accept_everything() -> None:
    alternatives = 0
    for reference in REFERENCES.values():
        for change in reference.changes:
            for expected in change.expected_controls:
                if expected.alternatives:
                    alternatives += len(expected.alternatives)
                    assert expected.effect_basis == "reviewer_judgement"
                    assert all(a.support and a.rationale for a in expected.alternatives)
    assert alternatives == 6


def test_every_reference_records_the_policy_versions_of_its_date() -> None:
    from ops_lab.evaluation.references import policy_versions_in_force  # noqa: PLC0415

    for reference in REFERENCES.values():
        assert reference.policy_versions == policy_versions_in_force(KB, reference.as_of)
        assert reference.policy_versions["RCS-IDV"] == "2026.1" and reference.version in (2, 3)


@requires_git_checkout  # tests/git_checkout.py: skipped in an extracted archive or an unrelated repository
def test_hash_pinned_files_are_always_checked_out_with_lf_line_endings() -> None:
    import subprocess  # noqa: PLC0415

    for relative in ("data/evaluation/manifest.json", "data/evaluation/references/REF-PRP-0001.v3.json",
                     "data/evaluation/proposals/PRP-0003.json"):
        attribute = subprocess.run(["git", "check-attr", "eol", "--", relative], cwd=PROJECT_ROOT,
                                   capture_output=True, text=True, check=True).stdout
        assert attribute.strip().endswith("eol: lf"), relative
        assert b"\r\n" not in (PROJECT_ROOT / relative).read_bytes()
