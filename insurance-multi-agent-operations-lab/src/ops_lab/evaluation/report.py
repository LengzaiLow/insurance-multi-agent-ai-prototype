"""Score saved runs against reference assessments, then report the four layers separately.

``score`` reads the run records and the reference set *after* the runs have finished, and
writes ``scores.jsonl``. ``report`` turns the scores into ``report.json`` and ``report.md``.
Both are generated files under ``var/evaluation/<experiment>/`` and stay out of Git.

Rules the report keeps:

* **no combined score**: the four layers are separate sections, and within layer 2 every
  ratio and error category stands on its own;
* **dev and held-out are never pooled**. Held-out cases are scored only on request, and each
  request is logged in ``held_out_access.log`` so their use can be audited;
* **conditions are never mixed**: risk_only with grants, risk_only without grants and
  end_to_end runs (and warm and cold runs) are separate groups;
* **correlated runs are not independent scenarios**: per-proposal intervals describe one
  proposal under repetition; across proposals the report lists each proposal instead of a
  pooled interval;
* a **PROVISIONAL** banner appears while any reference is a draft, and a **NOT A BASELINE**
  banner when the experiment ran on an uncommitted tree;
* **recorded human decisions** (read-only, from a workflow database) are kept apart from the
  decisions the evaluation rubric infers;
* **no run is scored against a reference written for different policy versions**: the
  versions in force on the run's date (the frozen input's ``as_of``, or the experiment's for
  end_to_end runs) must equal the reference's ``policy_versions``, or scoring stops with an
  explicit ``IncompatibleEvaluation`` error naming each difference.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from ops_lab.canonical import canonical_json
from ops_lab.contracts import RiskAssessment
from ops_lab.evaluation.linkage import build_control_links
from ops_lab.evaluation.policy_checks import policy_flags
from ops_lab.evaluation.records import FrozenInput, RunRecord, SkippedRun, write_json
from ops_lab.evaluation.references import (
    LoadedReference,
    load_manifest,
    load_reference,
    policy_version_differences,
    policy_versions_in_force,
)
from ops_lab.evaluation.scoring import (
    CLAIM_STATUSES,
    MATCHES,
    RUBRIC_VERSION,
    inferred_review_decision,
    score_assessment,
)
from ops_lab.evaluation.stats import distribution, mean_pairwise_jaccard, modal_agreement, rate
from ops_lab.ids import iso, utc_now

SCORE_SCHEMA = "1"
# Runs whose assessment came from the model and can be compared with a reference.
SCORABLE = frozenset({"completed", "downgraded", "model_incomplete", "rejected_by_step_check", "reached_review",
                      "workflow_failed"})
REVIEWABLE = frozenset({"completed", "reached_review"})  # what production would put in front of a reviewer
RATIOS = ("key_required_recall", "required_recall", "pair_precision", "disposition_accuracy")
COSTS = ("wall_s", "llm_s", "prompt_tokens", "output_tokens", "rounds", "llm_calls", "tool_calls", "draft_attempts")


@dataclass(frozen=True)
class ReferenceCase:
    split: str
    loaded: LoadedReference


def load_cases(manifest_path: Path, kb: Any, *, include_held_out: bool) -> dict[str, ReferenceCase]:
    """Every reference in the manifest, checked against the corpus and its proposal."""
    manifest = load_manifest(manifest_path)
    root = Path(manifest_path).parent
    cases: dict[str, ReferenceCase] = {}
    for split, case in manifest.cases():
        if split == "held_out" and not include_held_out:
            continue
        loaded = load_reference(root / case.reference_path, controls=kb.controls, kb=kb,
                                proposal_path=root / case.proposal_path)
        cases[case.proposal_id] = ReferenceCase(split, loaded)
    return cases


class IncompatibleEvaluation(ValueError):
    """Runs and references rest on different evaluation dates or policy versions."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__(f"{len(problems)} run group(s) cannot be scored against these references")


def evaluation_date_problems(records: Iterable[RunRecord], cases: dict[str, ReferenceCase], *, kb: Any,
                             inputs: dict[str, FrozenInput], experiment_as_of: date | None) -> list[str]:
    """One line per proposal and run date whose policy versions differ from its reference's."""
    problems: dict[tuple[str, str], str] = {}
    for record in records:
        case = cases.get(record.proposal_id)
        if case is None or record.outcome == "infrastructure":
            continue
        reference = case.loaded.reference
        if record.mode == "risk_only":
            frozen = inputs.get(record.proposal_id)
            run_as_of = frozen.as_of if frozen is not None else None
        else:
            run_as_of = experiment_as_of
        if run_as_of is None:
            problems[(record.proposal_id, "unknown")] = (f"{record.proposal_id}: the run's evaluation date is unknown "
                                                         "(no frozen input or experiment date)")
            continue
        expected = reference.policy_versions or policy_versions_in_force(kb, reference.as_of)
        differences = policy_version_differences(policy_versions_in_force(kb, run_as_of), expected)
        if differences:
            problems[(record.proposal_id, run_as_of.isoformat())] = (
                f"{record.proposal_id}: runs dated {run_as_of} use {', '.join(differences)} "
                f"(reference {reference.reference_id} v{reference.version} is for {reference.as_of})")
    return [problems[key] for key in sorted(problems)]


def _cost(record: RunRecord) -> dict[str, float]:
    runs = record.agent_runs
    return {
        "wall_s": round(record.wall_ms / 1000, 3),
        "llm_s": round(sum(r.get("llm_time_ms", 0) for r in runs) / 1000, 3),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in runs),
        "output_tokens": sum(r.get("output_tokens", 0) for r in runs),
        "rounds": sum(r.get("rounds", 0) for r in runs),
        "llm_calls": sum(r.get("llm_calls", 0) for r in runs),
        "tool_calls": sum(r.get("tool_calls", 0) for r in runs),
        "draft_attempts": sum(r.get("draft_attempts", 0) for r in runs),
    }


def _shape(assessment: RiskAssessment | None, change_ids: Sequence[str]) -> dict[str, Any]:
    """What a run concluded, for repeatability: asserted pairs with severities, and dispositions."""
    if assessment is None:
        return {"pairs": {}, "dispositions": {}}
    pairs: dict[str, str] = {}
    order = {"low": 1, "medium": 2, "high": 3, "critical": 4}
    for finding in assessment.findings:
        for change in finding.affected_change_ids:
            for control in finding.control_ids:
                key = f"{change}|{control}"
                if key not in pairs or order[finding.severity] > order[pairs[key]]:
                    pairs[key] = finding.severity
    with_findings = {k.split("|")[0] for k in pairs}
    no_finding = {n.change_id for n in assessment.no_finding_changes}
    dispositions = {c: "finding" if c in with_findings else "no_finding" if c in no_finding else "not_covered"
                    for c in change_ids}
    return {"pairs": dict(sorted(pairs.items())), "dispositions": dispositions}


def score_records(records: Iterable[RunRecord], cases: dict[str, ReferenceCase], *, kb: Any,
                  inputs: dict[str, FrozenInput], experiment_as_of: date | None = None) -> list[dict[str, Any]]:
    records = list(records)
    problems = evaluation_date_problems(records, cases, kb=kb, inputs=inputs, experiment_as_of=experiment_as_of)
    if problems:
        raise IncompatibleEvaluation(problems)
    links = build_control_links(kb)
    rows = []
    for record in records:
        if record.outcome == "infrastructure":
            continue  # an outage is not a result; the run is redone on resume
        case = cases.get(record.proposal_id)
        frozen = inputs.get(record.proposal_id) if record.mode == "risk_only" else None
        data = record.assessment if record.assessment and record.assessment.get("produced_by") == "model" else None
        assessment = RiskAssessment.model_validate(data) if data is not None else None
        reference = case.loaded.reference if case else None
        change_ids = ([c.change_id for c in reference.changes] if reference
                      else list(frozen.consultation.request.changes_in_scope) if frozen else [])
        score = None
        if reference is not None and assessment is not None and record.outcome in SCORABLE:
            score = score_assessment(assessment, reference, controls=kb.controls, links=links)
        flags = [] if assessment is None else [f.as_data() for f in policy_flags(
            assessment, controls=kb.controls, links=links, changes_in_scope=change_ids,
            question_ids=frozen.consultation.request.question_ids if frozen else ())]
        reviewable = record.outcome in REVIEWABLE
        workflow = record.workflow or {}
        rows.append({
            "schema": SCORE_SCHEMA, "run_id": record.run_id, "proposal_id": record.proposal_id,
            "split": case.split if case else "unreferenced", "mode": record.mode, "condition": record.condition,
            "model_state": record.model_state, "repeat": record.repeat, "outcome": record.outcome,
            "error_code": record.error_code, "model_loaded_before": record.model_loaded_before,
            "reference_id": reference.reference_id if reference else None,
            "reference_version": reference.version if reference else None,
            "reference_sha256": case.loaded.sha256 if case else None,
            "reference_status": reference.status if reference else None,
            "rubric_version": RUBRIC_VERSION, "score": json.loads(canonical_json(score.as_data())) if score else None,
            "policy_flags": flags,
            "inferred_decision": inferred_review_decision("completed" if reviewable else record.outcome, score),
            "dangerous_acceptable": bool(reviewable and score is not None and score.materially_wrong),
            "cost": _cost(record),
            "draft_problem_codes": sorted({c for r in record.agent_runs for c in r.get("draft_problem_codes", ())}),
            "production_check": record.production_check,
            "access_denials": len(record.denials),
            "guardrail_removals": sum(r.get("guardrail_removals", 0) for r in record.agent_runs),
            "initial_prompt_sha256": record.initial_prompt_sha256,
            "time_to_review_s": (workflow.get("metrics", {}).get("elapsed_s_to_state", {}).get("awaiting_risk_review")
                                 if record.mode == "end_to_end" else (round(record.wall_ms / 1000, 3)
                                                                      if reviewable else None)),
            "shape": _shape(assessment, change_ids),
        })
    return sorted(rows, key=lambda row: row["run_id"])


# ---------------------------------------------------------------------- aggregation


def _group(row: dict[str, Any]) -> str:
    return f"{row['mode']}/{row['condition']}/{row['model_state']}"


def _ratio_summary(values: list[float | None]) -> dict[str, Any]:
    present = [v for v in values if v is not None]
    if not present:
        return {"per_run": values, "mean": None, "min": None, "max": None}
    return {"per_run": values, "mean": round(sum(present) / len(present), 4), "min": min(present), "max": max(present)}


def _sum_counts(dicts: Iterable[dict[str, int]]) -> dict[str, int]:
    total: Counter[str] = Counter()
    for d in dicts:
        total.update(d)
    return dict(sorted(total.items()))


def _correctness(rows: list[dict[str, Any]]) -> dict[str, Any]:
    complete = [r for r in rows if r["score"] and r["outcome"] in REVIEWABLE]
    partial = [r for r in rows if r["score"] and r["outcome"] not in REVIEWABLE]
    scores = [r["score"] for r in complete]
    result: dict[str, Any] = {"runs": len(rows), "completed_runs_scored": len(complete)}
    for name in RATIOS:
        result[name] = _ratio_summary([s[name]["value"] for s in scores])
    result.update({
        "pair_errors_total": _sum_counts(s["pair_errors"] for s in scores),
        "change_errors_total": _sum_counts(s["change_errors"] for s in scores),
        "wrong_controls_anticipated_by_reference": sum(
            1 for s in scores for p in s["pairs"] if "wrong_control" in p["errors"] and p["anticipated"]),
        "errors_from_combined_findings": sum(
            1 for s in scores for p in s["pairs"] if p["combined_finding"] and p["errors"]),
        "pair_severity": {req: {m: sum(s["pair_severity"][req][m] for s in scores) for m in MATCHES}
                          for req in ("required", "acceptable")},
        "claim_severity": {k: sum(s["claim_severity"][k] for s in scores) for k in CLAIM_STATUSES},
        "under_policy_rule": sum(s["under_policy_rule"] for s in scores),
        # What the reference's disputes removed from every denominator (the same for each run).
        "excluded_by_reference": ({k: v for k, v in scores[0]["excluded"].items() if k != "asserted_pairs"}
                                  if scores else None),
        "asserted_pairs_on_disputed_items": sum(s["excluded"]["asserted_pairs"] for s in scores),
        "materially_wrong": rate(sum(1 for s in scores if s["materially_wrong"]), len(scores)),
        "materially_wrong_reasons": _sum_counts(Counter(s["materially_wrong_reasons"]) for s in scores),
        "incomplete_model_assessments": {
            "runs": len(partial),
            "key_required_recall": _ratio_summary([r["score"]["key_required_recall"]["value"] for r in partial]),
        },
    })
    return result


def _reliability(rows: list[dict[str, Any]], reference_pairs: dict[str, set[str]]) -> dict[str, Any]:
    outcomes = Counter(r["outcome"] for r in rows)
    completed = [r for r in rows if r["outcome"] in REVIEWABLE]
    failed = [r for r in rows if r["outcome"] not in REVIEWABLE]
    shapes = [r["shape"] for r in completed]
    change_ids = sorted({c for s in shapes for c in s["dispositions"]})
    pair_keys = sorted({k for s in shapes for k in s["pairs"]})
    key_pairs = sorted(reference_pairs.get(rows[0]["proposal_id"], set())) if rows else []
    flipped = [k for k in key_pairs if 0 < sum(k in s["pairs"] for s in shapes) < len(shapes)]
    return {
        "runs": len(rows),
        "outcomes": {o: rate(n, len(rows)) for o, n in sorted(outcomes.items())},
        "fail_closed_causes": _sum_counts(Counter(r["draft_problem_codes"]) for r in failed),
        "repair_causes_in_completed_runs": _sum_counts(Counter(r["draft_problem_codes"]) for r in completed),
        "error_codes": dict(sorted(Counter(r["error_code"] for r in rows if r["error_code"]).items())),
        "cost": {name: distribution(r["cost"][name] for r in rows) for name in COSTS},
        "repeatability": {
            "completed_runs": len(completed),
            "mean_pairwise_jaccard": mean_pairwise_jaccard([set(s["pairs"]) for s in shapes]),
            "disposition_agreement": {c: list(modal_agreement([s["dispositions"].get(c) for s in shapes]))
                                      for c in change_ids},
            "severity_agreement": {k: list(modal_agreement([s["pairs"][k] for s in shapes if k in s["pairs"]]))
                                   for k in pair_keys},
            "pair_presence": {k: sum(k in s["pairs"] for s in shapes) for k in pair_keys},
            "required_key_pairs": len(key_pairs),
            "required_key_pairs_flipping": flipped,
            "identical_initial_prompts": len({r["initial_prompt_sha256"] for r in rows if r["initial_prompt_sha256"]}) <= 1,
            "model_loaded_before": dict(sorted(Counter(str(r["model_loaded_before"]) for r in rows).items())),
        },
    }


def _review(rows: list[dict[str, Any]]) -> dict[str, Any]:
    reviewable = [r for r in rows if r["outcome"] in REVIEWABLE]
    return {
        "inferred_decisions_rubric_v1": dict(sorted(Counter(r["inferred_decision"] for r in rows).items())),
        "dangerous_acceptable": rate(sum(r["dangerous_acceptable"] for r in rows), len(rows)),
        "reviewable": rate(len(reviewable), len(rows)),
        "reviewable_without_material_error": rate(
            sum(1 for r in reviewable if r["score"] and not r["score"]["materially_wrong"]), len(rows)),
        "time_to_reviewable_s": distribution(r["time_to_review_s"] for r in reviewable
                                             if r["time_to_review_s"] is not None),
    }


def _enforcement(rows: list[dict[str, Any]]) -> dict[str, Any]:
    checks = [r["production_check"] for r in rows if r["production_check"]]
    return {
        "runs": len(rows),
        "step_check_rejections": sum(1 for c in checks if c.get("step_output_rejected")),
        "classification_downgrades": sum(1 for c in checks if c.get("downgrade_reasons")),
        "step_check_problem_codes": _sum_counts(Counter(c.get("evidence_problem_codes", ())) for c in checks),
        "deterministic_fallbacks": sum(1 for r in rows if r["outcome"] == "fallback"),
        "access_denials": sum(r["access_denials"] for r in rows),
        "guardrail_removals": sum(r["guardrail_removals"] for r in rows),
        "policy_flags": _sum_counts(Counter(f["code"] for f in r["policy_flags"]) for r in rows),
    }


def recorded_human_decisions(db_paths: Sequence[Path]) -> list[dict[str, Any]]:
    """Decisions people actually recorded, read-only. Different runs from the experiment: anecdotal."""
    from ops_lab.store import SqliteStore  # noqa: PLC0415 - only when asked for

    found = []
    for path in db_paths:
        store = SqliteStore(path, read_only=True)
        try:
            for workflow in store.list_workflows():
                for approval in store.list_approvals(workflow.workflow_id):
                    found.append({"database": Path(path).name, "workflow_id": workflow.workflow_id,
                                  "revision": approval.revision, "checkpoint": approval.checkpoint,
                                  "decision": approval.decision, "decider_roles": list(approval.decider_roles),
                                  "decided_at": approval.decided_at})
        finally:
            store.close()
    return found


def build_report(rows: list[dict[str, Any]], *, meta: dict[str, Any], cases: dict[str, ReferenceCase],
                 key_controls: set[str], human_decisions: list[dict[str, Any]] | None = None,
                 skipped: Sequence[SkippedRun] = ()) -> dict[str, Any]:
    environment = meta.get("environment", {})
    banners = []
    if any(c.loaded.reference.status != "approved" for c in cases.values()):
        banners.append("PROVISIONAL: at least one reference assessment is a draft that the owner has not approved.")
    if not environment.get("clean", False):
        banners.append("NOT A BASELINE: the experiment ran on a tree with uncommitted changes to evaluated paths.")
    if any(r["split"] == "unreferenced" for r in rows):
        banners.append("Some runs have no reference assessment; they appear in layers 1 and 3 only.")
    # Required key-control pairs per proposal (not disputed): the decisions whose flipping matters most.
    reference_pairs = {pid: {f"{change.change_id}|{expected.control_id}"
                             for change in case.loaded.reference.changes if not change.disputed
                             for expected in change.expected_controls
                             if expected.requirement == "required" and not expected.disputed
                             and expected.control_id in key_controls}
                       for pid, case in cases.items()}

    by_split: dict[str, dict[str, dict[str, list[dict[str, Any]]]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for row in rows:
        by_split[row["split"]][_group(row)][row["proposal_id"]].append(row)

    def per_split(section) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for split in sorted(by_split):
            out[split] = {}
            for group in sorted(by_split[split]):
                proposals = by_split[split][group]
                out[split][group] = {pid: section(proposals[pid]) for pid in sorted(proposals)}
        return out

    correctness = {}
    for split in sorted(s for s in by_split if s != "unreferenced"):
        correctness[split] = {}
        for group in sorted(by_split[split]):
            proposals = {pid: _correctness(rs) for pid, rs in sorted(by_split[split][group].items())}
            means = {pid: p["key_required_recall"]["mean"] for pid, p in proposals.items()}
            present = [m for m in means.values() if m is not None]
            correctness[split][group] = {
                "per_proposal": proposals,
                "across_proposals": {
                    "unit": "proposal (repeated runs of one proposal are correlated; no pooled interval)",
                    "proposals": len(proposals),
                    "key_required_recall_mean_by_proposal": means,
                    "range": [min(present), max(present)] if present else None,
                },
            }
    return {
        "schema": SCORE_SCHEMA, "experiment": meta.get("experiment"), "as_of": meta.get("as_of"),
        "rubric_version": RUBRIC_VERSION, "banners": banners,
        "environment": {k: environment.get(k) for k in ("git_sha", "clean", "git_dirty_paths", "prompt_version",
                                                        "corpus_sha256", "model", "model_digest", "ollama_version",
                                                        "settings")},
        "references": [{"proposal_id": pid, "split": c.split, "reference_id": c.loaded.reference.reference_id,
                        "version": c.loaded.reference.version, "status": c.loaded.reference.status,
                        "as_of": c.loaded.reference.as_of.isoformat(), "sha256": c.loaded.sha256}
                       for pid, c in sorted(cases.items())],
        "layer1_software_and_policy_enforcement": {
            "note": ("Software correctness is established by the test suite and mutation checks, not by this "
                     "report. These are the safeguards observed acting in these runs; they show that "
                     "enforcement happened, not that any assessment was correct."),
            "groups": per_split(_enforcement),
        },
        "layer2_assessment_correctness": correctness,
        "layer3_reliability_repeatability_cost": per_split(lambda rs: _reliability(rs, reference_pairs)),
        # Planned runs that were not run because they could not differ: never results, never in any rate.
        "not_run": sorted(({"proposal_id": pid, "split": cases[pid].split if pid in cases else "unreferenced",
                            "group": group, "reason": reason, "grant_count": grants, "runs": count}
                           for (pid, group, reason, grants), count in Counter(
                               (s.proposal_id, f"{s.mode}/{s.condition}/{s.model_state}", s.reason, s.grant_count)
                               for s in skipped).items()),
                          key=lambda item: (item["proposal_id"], item["group"])),
        "layer4_review_and_operations": {
            "note": ("Decisions here are inferred by evaluation rubric version 1, not made by people. "
                     "'dangerous_acceptable' = completed, passed every production check, and materially wrong."),
            "groups": per_split(_review),
            "recorded_human_decisions": {
                "note": ("Recorded by people in the given workflow databases (read-only). These are different runs "
                         "from this experiment and are anecdotal; they are never mixed with the inferred decisions."),
                "decisions": human_decisions or [],
            },
        },
    }


# ---------------------------------------------------------------------- markdown


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    if isinstance(value, dict) and "k" in value:
        interval = value.get("wilson95")
        return f"{value['k']}/{value['n']}" + (f" [{interval[0]:.2f}-{interval[1]:.2f}]" if interval else "")
    return str(value)


def render_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Risk assessment evaluation: {report['experiment']}", ""]
    lines += [f"> **{b}**" for b in report["banners"]] + ([""] if report["banners"] else [])
    env = report["environment"]
    lines += [f"- git `{str(env['git_sha'])[:12]}` ({'clean' if env['clean'] else 'not clean'}); prompt "
              f"`{env['prompt_version']}`; model `{env['model']}` `{str(env['model_digest'])[:19]}`; corpus "
              f"`{str(env['corpus_sha256'])[:12]}`; as_of {report['as_of']}; rubric v{report['rubric_version']}",
              "- References: " + ", ".join(f"{r['reference_id']} v{r['version']} ({r['status']}, {r['split']})"
                                           for r in report["references"]), "",
              "No combined score is reported. Dev and held-out results are never pooled.", ""]
    lines += ["## 1. Software correctness and policy enforcement", "",
              report["layer1_software_and_policy_enforcement"]["note"], ""]
    for split, groups in report["layer1_software_and_policy_enforcement"]["groups"].items():
        for group, proposals in groups.items():
            lines += [f"**{split} / {group}**", "", "| proposal | runs | step-check rejections | downgrades | "
                      "fallbacks | access denials | policy flags |", "|---|---|---|---|---|---|---|"]
            for pid, e in proposals.items():
                lines.append(f"| {pid} | {e['runs']} | {e['step_check_rejections']} | {e['classification_downgrades']}"
                             f" | {e['deterministic_fallbacks']} | {e['access_denials']} | "
                             f"{', '.join(f'{k} {v}' for k, v in e['policy_flags'].items()) or '-'} |")
            lines.append("")
    lines += ["## 2. Assessment correctness against the references", "",
              "Completed runs only; mean (min-max) over runs. Errors are totals over those runs.", ""]
    for split, groups in report["layer2_assessment_correctness"].items():
        for group, body in groups.items():
            lines += [f"**{split} / {group}** ({body['across_proposals']['proposals']} proposal(s); "
                      f"{body['across_proposals']['unit']})", "",
                      "| proposal | scored | key-control recall | required recall | precision | disposition | "
                      "materially wrong | required severity exact/alt/carried/under/over/unsupported | finding "
                      "claims exact/alt/under/over/unsupported | pair errors | change errors | excluded (disputed) |",
                      "|---|---|---|---|---|---|---|---|---|---|---|---|"]
            for pid, c in body["per_proposal"].items():
                ratios = [f"{_fmt(c[n]['mean'])} ({_fmt(c[n]['min'])}-{_fmt(c[n]['max'])})" for n in RATIOS]
                req, claim, gone = c["pair_severity"]["required"], c["claim_severity"], c["excluded_by_reference"]
                lines.append(f"| {pid} | {c['completed_runs_scored']}/{c['runs']} | {' | '.join(ratios)} | "
                             f"{_fmt(c['materially_wrong'])} | "
                             f"{'/'.join(str(req[m]) for m in MATCHES)} | "
                             f"{'/'.join(str(claim[k]) for k in CLAIM_STATUSES[:-1])} | "
                             f"{', '.join(f'{k} {v}' for k, v in c['pair_errors_total'].items()) or '-'} | "
                             f"{', '.join(f'{k} {v}' for k, v in c['change_errors_total'].items()) or '-'} | "
                             f"{gone['required_pairs'] if gone else '-'} required pair(s) |")
            lines.append("")
    lines += ["## 3. Local-model reliability, repeatability and cost", "",
              "Rates are k/n over one proposal's repeated runs with a Wilson 95% interval: they describe that "
              "proposal under repetition, not a population of proposals.", ""]
    for split, groups in report["layer3_reliability_repeatability_cost"].items():
        for group, proposals in groups.items():
            lines += [f"**{split} / {group}**", "", "| proposal | outcomes | fail-closed causes | wall s p50/p90/max | "
                      "tokens in p50 | drafts p50/max | Jaccard | key pairs flipping | same prompt |",
                      "|---|---|---|---|---|---|---|---|---|"]
            for pid, r in proposals.items():
                cost, rep = r["cost"], r["repeatability"]
                lines.append(
                    f"| {pid} | {', '.join(f'{o} {_fmt(v)}' for o, v in r['outcomes'].items())} | "
                    f"{', '.join(f'{k} {v}' for k, v in r['fail_closed_causes'].items()) or '-'} | "
                    f"{_fmt(cost['wall_s'].get('p50'))}/{_fmt(cost['wall_s'].get('p90'))}/{_fmt(cost['wall_s'].get('max'))} | "
                    f"{_fmt(cost['prompt_tokens'].get('p50'))} | {_fmt(cost['draft_attempts'].get('p50'))}/"
                    f"{_fmt(cost['draft_attempts'].get('max'))} | {_fmt(rep['mean_pairwise_jaccard'])} | "
                    f"{len(rep['required_key_pairs_flipping'])}/{rep['required_key_pairs']} | "
                    f"{'yes' if rep['identical_initial_prompts'] else 'NO'} |")
            lines.append("")
    if report["not_run"]:
        lines += ["**Not run (not applicable; not results, excluded from every rate)**", ""]
        lines += [f"- {n['proposal_id']} ({n['split']}) {n['group']}: {n['runs']} run(s); the frozen input has "
                  f"{n['grant_count']} grants, so this condition would repeat the grants input" for n in report["not_run"]]
        lines.append("")
    layer4 = report["layer4_review_and_operations"]
    lines += ["## 4. Human review and operational consequences", "", layer4["note"], ""]
    for split, groups in layer4["groups"].items():
        for group, proposals in groups.items():
            lines += [f"**{split} / {group}**", "", "| proposal | inferred decisions (rubric) | dangerous acceptable | "
                      "reviewable | reviewable and not materially wrong | time to reviewable s p50 |",
                      "|---|---|---|---|---|---|"]
            for pid, v in proposals.items():
                lines.append(f"| {pid} | {', '.join(f'{k} {n}' for k, n in v['inferred_decisions_rubric_v1'].items())}"
                             f" | {_fmt(v['dangerous_acceptable'])} | {_fmt(v['reviewable'])} | "
                             f"{_fmt(v['reviewable_without_material_error'])} | "
                             f"{_fmt(v['time_to_reviewable_s'].get('p50'))} |")
            lines.append("")
    recorded = layer4["recorded_human_decisions"]
    lines += ["**Recorded human decisions**", "", recorded["note"], ""]
    lines += [f"- {d['database']} {d['workflow_id']} r{d['revision']} {d['checkpoint']}: {d['decision']} "
              f"({', '.join(d['decider_roles'])}, {d['decided_at']})" for d in recorded["decisions"]] or ["- none given"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------- files


def write_scores(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(canonical_json(row) + "\n" for row in rows), encoding="utf-8")


def read_scores(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def log_held_out_access(folder: Path, cases: dict[str, ReferenceCase], purpose: str) -> None:
    """Every scoring of held-out cases leaves a line, so their use can be audited."""
    held = sorted((pid, c.loaded.sha256[:12]) for pid, c in cases.items() if c.split == "held_out")
    if held:
        with open(folder / "held_out_access.log", "a", encoding="utf-8") as handle:
            handle.write(f"{iso(utc_now())} {purpose}: {', '.join(f'{p} ({s})' for p, s in held)}\n")


def write_report(folder: Path, report: dict[str, Any]) -> tuple[Path, Path]:
    json_path, md_path = folder / "report.json", folder / "report.md"
    write_json(json_path, report)
    md_path.write_text(render_markdown(report), encoding="utf-8")
    return json_path, md_path
