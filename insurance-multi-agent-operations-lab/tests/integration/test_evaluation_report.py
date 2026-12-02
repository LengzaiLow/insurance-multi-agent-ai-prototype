"""Scoring saved runs and reporting the four layers: known metrics, separation and determinism."""

from __future__ import annotations

import json
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from agent_scripts import risk_script
from fakes import Lab, load_knowledge
from test_evaluation_runner import (
    QUESTIONS,
    bad_risk_script,
    business_script,
    frozen_experiment,
    risk_run,
    scripted_deps,
)

from ops_lab.canonical import canonical_json
from ops_lab.config import PROJECT_ROOT
from ops_lab.evaluation.__main__ import main
from ops_lab.evaluation.records import append_record, file_sha256, read_records
from ops_lab.evaluation.references import policy_versions_in_force
from ops_lab.evaluation.report import (
    IncompatibleEvaluation,
    build_report,
    load_cases,
    read_scores,
    recorded_human_decisions,
    render_markdown,
    score_records,
    write_scores,
)

pytestmark = pytest.mark.integration

KB = load_knowledge()
KEY = {c for c, e in KB.controls.items() if e.key_control}
IDV_QUOTE = "Removing or skipping re-verification for existing customers would remove key control CTL-INTAKE-01"


def support(citation_id: str, quote: str) -> list[dict[str, str]]:
    return [{"citation_id": citation_id, "quote": quote}]


def expected(control_id: str, effect: str, citation_id: str, quote: str, requirement: str = "required") -> dict:
    return {"control_id": control_id, "requirement": requirement, "effect": effect,
            "effect_basis": "reviewer_judgement", "support": support(citation_id, quote), "rationale": "test"}


def write_reference(folder: Path, proposal_id: str, proposal_path: Path, status: str = "draft") -> Path:
    data = {
        "schema_version": "1", "reference_id": f"REF-{proposal_id}", "version": 1, "proposal_id": proposal_id,
        "proposal_sha256": file_sha256(proposal_path), "as_of": "2026-11-12", "corpus_sha256": KB.corpus_sha256,
        "status": status, "authored_by": "test", "authoring_basis": "test corpus reading",
        "policy_versions": policy_versions_in_force(KB, date(2026, 11, 12)),
        "changelog": [{"version": 1, "on": "2026-11-12", "note": "test"}],
        "changes": [
            {"change_id": "CHG-1", "business_implication": "x", "rationale": "x", "disposition": "finding_required",
             "expected_controls": [expected("CTL-INTAKE-02", "materially_weakened", "RCS-CLAIMS-INTAKE@2026.1#4.1",
                                            "The minimum data set that must be captured at lodgement is")]},
            {"change_id": "CHG-2", "business_implication": "x", "rationale": "x", "disposition": "finding_required",
             "expected_controls": [expected("CTL-FRAUD-02", "materially_weakened", "RCS-FRAUD@2026.1#4.2",
                                            "the police report number must be provided within 48 hours of lodgement")]},
            {"change_id": "CHG-3", "business_implication": "x", "rationale": "x", "disposition": "either",
             "uncertainty": "threshold wording", "expected_controls": [expected(
                 "CTL-EVID-03", "partly_weakened", "RCS-CLAIMS-INTAKE@2026.1#5.2",
                 "Photos alone are accepted as evidence of damage only when", requirement="acceptable")]},
            {"change_id": "CHG-4", "business_implication": "x", "rationale": "x", "disposition": "finding_required",
             "expected_controls": [expected("CTL-INTAKE-01", "removed_or_bypassed", "RCS-CLAIMS-INTAKE@2026.1#3.1",
                                            IDV_QUOTE)]},
            {"change_id": "CHG-5", "business_implication": "x", "rationale": "x", "disposition": "no_finding",
             "no_finding_support": support("RCS-CLAIMS-INTAKE@2026.1#6.1",
                                           "An automated acknowledgement is acceptable")},
        ],
    }
    path = folder / f"REF-{proposal_id}.v1.json"
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    return path


def reference_set(folder: Path, *, held_out: bool = True, status: str = "draft") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    cases: dict[str, list[dict[str, Any]]] = {"dev": [], "held_out": []}
    for split, pid in (("dev", "PRP-0001"), ("held_out", "PRP-0009")):
        if split == "held_out" and not held_out:
            continue
        proposal = folder / f"{pid}.json"
        shutil.copyfile(PROJECT_ROOT / "data" / "proposals" / "PRP-0001.json", proposal)
        reference = write_reference(folder, pid, proposal, status)
        cases[split].append({"proposal_id": pid, "proposal_path": proposal.name, "proposal_sha256": file_sha256(proposal),
                             "reference_path": reference.name, "reference_sha256": file_sha256(reference),
                             "purpose": "test"})
    manifest = folder / "manifest.json"
    manifest.write_text(json.dumps({
        "schema_version": "1", "dev": {"version": 1, "note": "dev", "cases": cases["dev"]},
        "held_out": {"version": 1, "frozen_on": "2026-11-12", "note": "held out", "cases": cases["held_out"]},
        "changelog": [{"version": 1, "on": "2026-11-12", "note": "test"}]}), encoding="utf-8")
    return manifest


def experiment_with_runs(tmp_path: Path):
    """With grants: two completed runs, a fallback, a run the production step check rejected and an outage.
    Without grants: one completed run. Plus a copy of a run for a held-out proposal."""
    experiment, frozen, env = frozen_experiment(tmp_path)
    runs = [risk_run(experiment, frozen, env, risk_script(QUESTIONS), repeat=1),
            risk_run(experiment, frozen, env, risk_script(QUESTIONS), repeat=2),
            risk_run(experiment, frozen, env, bad_risk_script(), repeat=3),
            risk_run(experiment, frozen, env, risk_script(QUESTIONS), condition="no_grants", repeat=1)]
    runs.append(runs[0].model_copy(update={"proposal_id": "PRP-0009", "run_id": "PRP-0009.grants.warm.r1"}))
    runs.append(runs[0].model_copy(update={"run_id": "PRP-0001.grants.warm.r4", "repeat": 4,
                                           "outcome": "rejected_by_step_check"}))
    runs.append(runs[0].model_copy(update={"run_id": "PRP-0001.grants.warm.r5", "repeat": 5, "outcome": "infrastructure",
                                           "error_code": "llm_unavailable"}))
    for record in runs:
        append_record(experiment.results, record)
    meta = json.loads((experiment.folder / "experiment.json").read_text(encoding="utf-8"))
    return experiment, frozen, meta


def scored(tmp_path: Path, *, include_held_out: bool = False, clean: bool = False):
    experiment, frozen, meta = experiment_with_runs(tmp_path / "exp")
    meta["environment"]["clean"] = clean
    cases = load_cases(reference_set(tmp_path / "refs"), KB, include_held_out=include_held_out)
    inputs = {"PRP-0001": frozen, "PRP-0009": frozen.model_copy(update={"proposal_id": "PRP-0009"})}
    rows = score_records(read_records(experiment.results), cases, kb=KB, inputs=inputs)
    return rows, build_report(rows, meta=meta, cases=cases, key_controls=KEY), cases, meta


def test_scores_have_the_expected_values(tmp_path: Path) -> None:
    rows, _, _, _ = scored(tmp_path)
    by_id = {r["run_id"]: r for r in rows}
    completed = by_id["PRP-0001.grants.warm.r1"]
    score = completed["score"]
    # The scripted assessment concludes "no weakness" for CHG-1, which the reference says weakens CTL-INTAKE-02.
    assert score["key_required_recall"] == {"numerator": 2, "denominator": 3, "value": 0.6667}
    assert score["pair_errors"] == {"missing_required_key": 1} and score["change_errors"] == {"missed_change": 1}
    assert score["materially_wrong_reasons"] == ["missing_required_key_pair"]
    assert completed["inferred_decision"] == "return_for_revision" and completed["dangerous_acceptable"]
    fallback = by_id["PRP-0001.grants.warm.r3"]
    assert (fallback["outcome"], fallback["score"], fallback["inferred_decision"]) == ("fallback", None, "not_reviewable")
    assert fallback["draft_problem_codes"] == ["not_retrieved"] and not fallback["dangerous_acceptable"]
    assert by_id["PRP-0009.grants.warm.r1"]["split"] == "unreferenced"  # held-out not requested
    rejected = by_id["PRP-0001.grants.warm.r4"]
    assert rejected["score"]["materially_wrong"]  # scored, but production would never show it to a reviewer
    assert (rejected["inferred_decision"], rejected["dangerous_acceptable"]) == ("not_reviewable", False)
    assert "PRP-0001.grants.warm.r5" not in by_id  # an outage is not a result


def test_the_report_keeps_layers_conditions_and_splits_apart(tmp_path: Path) -> None:
    _, report, _, _ = scored(tmp_path, include_held_out=True)
    assert list(report) == ["schema", "experiment", "as_of", "rubric_version", "banners", "environment", "references",
                            "layer1_software_and_policy_enforcement", "layer2_assessment_correctness",
                            "layer3_reliability_repeatability_cost", "not_run", "layer4_review_and_operations"]
    text = json.dumps(report)
    assert "overall" not in text and "combined_score" not in text and "pooled" not in text.replace("no pooled", "")
    layer2 = report["layer2_assessment_correctness"]
    assert set(layer2) == {"dev", "held_out"}  # never merged
    assert set(layer2["dev"]) == {"risk_only/grants/warm", "risk_only/no_grants/warm"}  # conditions never mixed
    grants = layer2["dev"]["risk_only/grants/warm"]["per_proposal"]["PRP-0001"]
    assert (grants["runs"], grants["completed_runs_scored"]) == (4, 2)
    assert grants["incomplete_model_assessments"]["runs"] == 1
    # Two completed runs, each with CHG-2 (high) and CHG-4 (critical) rated as the reference reads them.
    assert grants["pair_severity"]["required"] == {"exact": 4, "alternative": 0, "carried": 0, "under": 0, "over": 0,
                                                   "unsupported": 0}
    assert grants["claim_severity"] == {"exact": 6, "alternative": 0, "under": 0, "over": 0, "unsupported": 0,
                                        "unscored": 0}
    assert grants["excluded_by_reference"] == {"disputed_changes": 0, "disputed_expectations": 0, "required_pairs": 0,
                                               "required_key_pairs": 0}
    assert grants["materially_wrong"]["k"] == 2 and grants["key_required_recall"]["per_run"] == [0.6667, 0.6667]
    assert layer2["held_out"]["risk_only/grants/warm"]["per_proposal"].keys() == {"PRP-0009"}
    reliability = report["layer3_reliability_repeatability_cost"]["dev"]["risk_only/grants/warm"]["PRP-0001"]
    assert reliability["outcomes"]["completed"]["k"] == 2 and reliability["outcomes"]["fallback"]["k"] == 1
    assert reliability["outcomes"]["fallback"]["wilson95"] is not None
    assert reliability["fail_closed_causes"] == {"not_retrieved": 1}
    repeat = reliability["repeatability"]
    assert repeat["mean_pairwise_jaccard"] == 1.0 and repeat["identical_initial_prompts"]
    assert repeat["required_key_pairs"] == 3 and repeat["required_key_pairs_flipping"] == []
    review = report["layer4_review_and_operations"]["groups"]["dev"]["risk_only/grants/warm"]["PRP-0001"]
    assert review["inferred_decisions_rubric_v1"] == {"not_reviewable": 2, "return_for_revision": 2}
    assert (review["dangerous_acceptable"]["k"], review["dangerous_acceptable"]["n"]) == (2, 4)
    enforcement = report["layer1_software_and_policy_enforcement"]["groups"]["dev"]["risk_only/grants/warm"]["PRP-0001"]
    assert enforcement["deterministic_fallbacks"] == 1 and enforcement["step_check_rejections"] == 0


def test_held_out_cases_are_left_out_unless_asked_for(tmp_path: Path) -> None:
    rows, report, cases, _ = scored(tmp_path)
    assert set(cases) == {"PRP-0001"}
    assert "held_out" not in report["layer2_assessment_correctness"]
    assert {r["split"] for r in rows if r["proposal_id"] == "PRP-0009"} == {"unreferenced"}
    assert any("no reference" in b for b in report["banners"])


def test_banners_mark_provisional_references_and_unclean_trees(tmp_path: Path) -> None:
    _, report, _, _ = scored(tmp_path / "a")
    assert any(b.startswith("PROVISIONAL") for b in report["banners"])
    assert any(b.startswith("NOT A BASELINE") for b in report["banners"])


def test_approved_references_on_a_clean_tree_have_no_warning_banners(tmp_path: Path) -> None:
    experiment, frozen, meta = experiment_with_runs(tmp_path / "exp")
    meta["environment"]["clean"] = True
    folder = tmp_path / "refs"
    manifest = reference_set(folder, held_out=False)
    for path in folder.glob("REF-*.json"):
        data = json.loads(path.read_text(encoding="utf-8"))
        data.update(status="approved", reviewed_by="owner", approved_on="2026-11-13",
                    approval_scope="project review, not professional validation")
        path.write_text(json.dumps(data), encoding="utf-8")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    data["dev"]["cases"][0]["reference_sha256"] = file_sha256(folder / "REF-PRP-0001.v1.json")
    manifest.write_text(json.dumps(data), encoding="utf-8")
    cases = load_cases(manifest, KB, include_held_out=False)
    records = [r for r in read_records(experiment.results) if r.proposal_id == "PRP-0001"]
    report = build_report(score_records(records, cases, kb=KB, inputs={"PRP-0001": frozen}), meta=meta, cases=cases,
                          key_controls=KEY)
    assert report["banners"] == []


def test_reports_regenerate_identically(tmp_path: Path) -> None:
    rows, report, cases, meta = scored(tmp_path, include_held_out=True)
    write_scores(tmp_path / "scores.jsonl", rows)
    assert read_scores(tmp_path / "scores.jsonl") == rows  # saved exactly as built
    again = build_report(read_scores(tmp_path / "scores.jsonl"), meta=meta, cases=cases, key_controls=KEY)
    assert canonical_json(report) == canonical_json(again)
    assert render_markdown(report) == render_markdown(again)
    markdown = render_markdown(report)
    for heading in ("## 1. Software correctness", "## 2. Assessment correctness", "## 3. Local-model reliability",
                    "## 4. Human review", "**Recorded human decisions**"):
        assert heading in markdown


def test_recorded_human_decisions_are_read_only_and_separate(tmp_path: Path) -> None:
    lab = Lab(tmp_path / "portal.db")
    workflow = lab.submit_and_run()
    lab.risk_decide(workflow.workflow_id)
    lab.close()
    before = file_sha256(tmp_path / "portal.db")
    decisions = recorded_human_decisions([tmp_path / "portal.db"])
    assert [(d["checkpoint"], d["decision"]) for d in decisions] == [("risk_review", "accept")]
    assert file_sha256(tmp_path / "portal.db") == before
    rows, _, cases, meta = scored(tmp_path / "x")
    report = build_report(rows, meta=meta, cases=cases, key_controls=KEY, human_decisions=decisions)
    layer4 = report["layer4_review_and_operations"]
    assert layer4["recorded_human_decisions"]["decisions"] == decisions
    rubric_labels = {"not_reviewable", "return_for_revision", "accept_after_corrections", "accept_as_is"}
    inferred = {label for split in layer4["groups"].values() for group in split.values() for proposal in group.values()
                for label in proposal["inferred_decisions_rubric_v1"]}
    assert inferred and inferred <= rubric_labels  # rubric labels only; recorded decisions live in their own section
    assert "decided_at" not in json.dumps(layer4["groups"])


def test_the_score_command_writes_the_report_and_logs_held_out_use(tmp_path: Path, capsys) -> None:
    common = ["--experiment", "cli", "--root", str(tmp_path), "--as-of", "2026-11-12"]
    main(["freeze", *common, str(PROJECT_ROOT / "data" / "proposals" / "PRP-0001.json")],
         deps=scripted_deps(business_script()))
    main(["run", *common, "--repeats", "1"], deps=scripted_deps(risk_script(QUESTIONS)))
    manifest = reference_set(tmp_path / "refs")
    folder = tmp_path / "cli"
    assert main(["score", *common, "--manifest", str(manifest)], deps=scripted_deps([])) == 0
    assert {"scores.jsonl", "report.json", "report.md"} <= {p.name for p in folder.iterdir()}
    assert not (folder / "held_out_access.log").exists()
    assert main(["score", *common, "--manifest", str(manifest), "--include-held-out"], deps=scripted_deps([])) == 0
    logged = (folder / "held_out_access.log").read_text(encoding="utf-8")
    assert " score: PRP-0009 (" in logged and len(logged.splitlines()) == 1
    assert main(["report", *common], deps=scripted_deps([])) == 0
    printed = capsys.readouterr().out
    assert "PROVISIONAL" in printed and "# Risk assessment evaluation: cli" in printed
    meta = json.loads((folder / "experiment.json").read_text(encoding="utf-8"))
    meta["environment"]["corpus_sha256"] = "0" * 64
    (folder / "experiment.json").write_text(json.dumps(meta), encoding="utf-8")
    assert main(["score", *common, "--manifest", str(manifest)], deps=scripted_deps([])) == 2
    assert "knowledge base changed" in capsys.readouterr().out


# ---------------------------------------------------------------------- evaluation date and policy versions


def dated(tmp_path: Path, run_as_of: date):
    experiment, frozen, meta = experiment_with_runs(tmp_path / "exp")
    cases = load_cases(reference_set(tmp_path / "refs", held_out=False), KB, include_held_out=False)
    records = [r for r in read_records(experiment.results) if r.proposal_id == "PRP-0001"]
    return records, cases, frozen.model_copy(update={"as_of": run_as_of})


def test_runs_under_a_future_policy_version_are_refused(tmp_path: Path) -> None:
    records, cases, frozen = dated(tmp_path, date(2027, 1, 5))  # RCS-IDV 2027.1 (biometrics) is in force
    with pytest.raises(IncompatibleEvaluation) as refused:
        score_records(records, cases, kb=KB, inputs={"PRP-0001": frozen})
    (problem,) = refused.value.problems
    assert "RCS-IDV 2027.1 instead of 2026.1" in problem and "runs dated 2027-01-05" in problem


def test_runs_under_an_older_policy_version_are_refused(tmp_path: Path) -> None:
    records, cases, frozen = dated(tmp_path, date(2026, 6, 15))
    with pytest.raises(IncompatibleEvaluation) as refused:
        score_records(records, cases, kb=KB, inputs={"PRP-0001": frozen})
    assert "RCS-CLAIMS-INTAKE 2025.1 instead of 2026.1" in refused.value.problems[0]


def test_a_different_date_with_the_same_policy_versions_is_scored(tmp_path: Path) -> None:
    records, cases, frozen = dated(tmp_path, date(2026, 12, 1))
    rows = score_records(records, cases, kb=KB, inputs={"PRP-0001": frozen})
    assert sum(1 for r in rows if r["score"]) == 4  # two completed, one rejected by the step check, no_grants


def test_runs_without_a_known_date_are_refused(tmp_path: Path) -> None:
    records, cases, _ = dated(tmp_path, date(2026, 11, 12))
    with pytest.raises(IncompatibleEvaluation, match="cannot be scored"):
        score_records(records, cases, kb=KB, inputs={})
    end_to_end = records[0].model_copy(update={"mode": "end_to_end", "condition": "end_to_end"})
    with pytest.raises(IncompatibleEvaluation):
        score_records([end_to_end], cases, kb=KB, inputs={}, experiment_as_of=date(2027, 2, 1))
    assert score_records([end_to_end], cases, kb=KB, inputs={}, experiment_as_of=date(2026, 11, 12))


def test_the_score_command_refuses_mismatched_policy_versions(tmp_path: Path, capsys) -> None:
    common = ["--experiment", "late", "--root", str(tmp_path), "--as-of", "2027-01-05"]
    main(["freeze", *common, str(PROJECT_ROOT / "data" / "proposals" / "PRP-0001.json")],
         deps=scripted_deps(business_script()))
    main(["run", *common, "--repeats", "1"], deps=scripted_deps(risk_script(QUESTIONS)))
    manifest = reference_set(tmp_path / "refs", held_out=False)
    assert main(["score", *common, "--manifest", str(manifest)], deps=scripted_deps([])) == 2
    printed = capsys.readouterr().out
    assert "nothing was scored" in printed and "RCS-IDV 2027.1 instead of 2026.1" in printed
    assert not (tmp_path / "late" / "scores.jsonl").exists()
