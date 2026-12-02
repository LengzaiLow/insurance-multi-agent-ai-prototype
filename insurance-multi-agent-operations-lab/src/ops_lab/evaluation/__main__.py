"""Risk assessment evaluation commands (M7). Everything is written under var/evaluation/.

    python -m ops_lab.evaluation freeze --experiment NAME PROPOSAL.json [...]
    python -m ops_lab.evaluation run --experiment NAME --mode risk_only --condition grants [--condition no_grants]
                                     --repeats N [--proposal PRP-0001 ...] [--model-state warm|cold] [--max-runs N]
    python -m ops_lab.evaluation run --experiment NAME --mode end_to_end --repeats N PROPOSAL.json [...]
    python -m ops_lab.evaluation status --experiment NAME
    python -m ops_lab.evaluation score --experiment NAME [--manifest data/evaluation/manifest.json]
                                       [--include-held-out] [--decisions-db PATH ...]
    python -m ops_lab.evaluation report --experiment NAME

``freeze`` and ``run`` need the local Ollama server and model; nothing is simulated. ``run``
resumes: completed runs are skipped. ``--model-state cold`` runs only while Ollama reports the
model as unloaded; this tool never stops or unloads a model.

``score`` runs only after the runs: it reads the saved records and the reference set, and
writes scores.jsonl, report.json and report.md. Held-out cases are scored only with
``--include-held-out``, and every such use is logged in held_out_access.log.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any

from ops_lab.agents.base import AgentLimits
from ops_lab.config import PROJECT_ROOT, Settings
from ops_lab.evaluation.records import (
    Environment,
    FrozenInput,
    RunRecord,
    capture_environment,
    read_records,
    read_skips,
)
from ops_lab.evaluation.report import (
    IncompatibleEvaluation,
    build_report,
    load_cases,
    log_held_out_access,
    recorded_human_decisions,
    score_records,
    write_report,
    write_scores,
)
from ops_lab.evaluation.runner import (
    DEFAULT_ROOT,
    EvaluationError,
    Experiment,
    ModelInspector,
    OllamaInspector,
    end_to_end_runner,
    execute_plan,
    freeze_input,
    plan_runs,
    proposal_id_of,
    refuse_reference_path,
    risk_only_runner,
    skip_identical_no_grants,
)
from ops_lab.knowledge import KnowledgeBase
from ops_lab.llm import check_ollama
from ops_lab.llm.client import ChatClient, OllamaChatClient
from ops_lab.staff import StaffDirectory


def out(text: str = "") -> None:
    print(str(text).encode("ascii", "replace").decode("ascii"))


@dataclass
class Dependencies:
    """What the commands need from the outside world (replaced by scripted versions in tests)."""

    settings: Settings
    client: Callable[[Settings], ChatClient] = OllamaChatClient
    inspector: Callable[[Settings], ModelInspector] = OllamaInspector
    model_ready: Callable[[Settings], Any] = check_ollama
    project_root: Path = PROJECT_ROOT


def _open(args: argparse.Namespace, deps: Dependencies) -> tuple[Experiment, KnowledgeBase, Any, dict[str, Any]]:
    kb = KnowledgeBase.from_directory(deps.settings.knowledge_dir)
    inspector = deps.inspector(deps.settings)
    described = inspector.describe()
    environment = capture_environment(root=deps.project_root, settings=deps.settings, corpus_sha256=kb.corpus_sha256,
                                      model_digest=described.digest, ollama_version=described.server_version)
    experiment = Experiment(Path(args.root), args.experiment)
    meta = experiment.open(environment, as_of=args.as_of or date.today())
    out(f"Experiment {args.experiment} in {experiment.folder}")
    tree = "clean" if environment.clean else "NOT CLEAN: " + ", ".join(environment.git_dirty_paths[:5])
    out(f"  git {environment.git_sha[:12]} ({tree})"
        f"; prompt {environment.prompt_version}; model {environment.model} {str(environment.model_digest)[:12]}"
        f"; corpus {environment.corpus_sha256[:12]}; as_of {meta['as_of']}")
    return experiment, kb, inspector, meta


def _ready(deps: Dependencies) -> bool:
    status = deps.model_ready(deps.settings)
    if not status.ready:
        out(f"The local model is not available ({status.problem or 'not ready'}). Nothing was run.")
    return bool(status.ready)


def _line(record: RunRecord) -> str:
    run = record.agent_runs[-1] if record.agent_runs else {}
    tokens = f"{run.get('prompt_tokens', 0)}/{run.get('output_tokens', 0)}" if run else "-"
    return (f"  {record.run_id:<36} {record.outcome:<22} {record.wall_ms / 1000:7.1f} s  tokens {tokens:<13} "
            f"drafts {run.get('draft_attempts', '-')}  codes {','.join(run.get('draft_problem_codes', ())) or '-'}")


def cmd_freeze(args: argparse.Namespace, deps: Dependencies) -> int:
    if not _ready(deps):
        return 2
    experiment, kb, _, meta = _open(args, deps)
    staff = StaffDirectory.from_json_file(deps.settings.staff_path)
    client = deps.client(deps.settings)
    environment = Environment.model_validate(meta["environment"])
    with experiment.lock():
        for path in args.proposals:
            frozen = freeze_input(experiment, Path(path), settings=deps.settings, kb=kb, staff=staff, client=client,
                                  environment=environment, as_of=date.fromisoformat(meta["as_of"]))
            out(f"  froze {frozen.proposal_id}: {len(frozen.consultation.request.questions)} question(s), "
                f"{len(frozen.grants)} grant(s) {[g.citation_id for g in frozen.grants]}, analysis "
                f"{frozen.source.analysis_produced_by}, input {frozen.sha256[:12]}")
    return 0


def cmd_run(args: argparse.Namespace, deps: Dependencies) -> int:
    if not _ready(deps):
        return 2
    experiment, kb, inspector, meta = _open(args, deps)
    client = deps.client(deps.settings)
    environment_sha = meta["environment_sha256"]
    if args.mode == "risk_only":
        proposals = args.proposal or sorted(p.stem for p in (experiment.folder / "inputs").glob("PRP-*.json"))
        if not proposals:
            raise EvaluationError("no frozen inputs: run 'freeze' first")
        plan = plan_runs(proposals, mode="risk_only", conditions=args.condition or ["grants"], repeats=args.repeats,
                         model_state=args.model_state)
        run = risk_only_runner(experiment, kb=kb, client=client, limits=AgentLimits.from_settings(deps.settings),
                               environment_sha256=environment_sha)
        skip = skip_identical_no_grants(experiment)
    else:
        skip = None
        paths = {proposal_id_of(Path(p)): refuse_reference_path(Path(p)) for p in args.proposals}
        plan = plan_runs(sorted(paths), mode="end_to_end", conditions=["end_to_end"], repeats=args.repeats,
                         model_state=args.model_state, proposal_paths=paths)
        run = end_to_end_runner(experiment, settings=deps.settings, kb=kb,
                                staff=StaffDirectory.from_json_file(deps.settings.staff_path), client=client,
                                as_of=date.fromisoformat(meta["as_of"]), environment_sha256=environment_sha)
    out(f"  plan: {len(plan)} run(s)")
    report = execute_plan(experiment, plan, run=run, inspector=inspector, max_runs=args.max_runs,
                          on_record=lambda r: out(_line(r)), skip=skip)
    for skipped in report.not_applicable:
        out(f"  {skipped.run_id:<36} not run: the frozen input has {skipped.grant_count} grants, so no_grants "
            "would repeat the grants input")
    out(f"  executed {len(report.executed)}, skipped {len(report.skipped)} already complete, "
        f"{len(report.not_applicable)} not applicable"
        + (f", stopped: {report.stopped}" if report.stopped else ""))
    if report.stopped == "needs_model_unloaded":
        out("  The next run is a cold run, but Ollama reports the model as loaded. This tool never unloads a model.")
    return 3 if report.stopped == "infrastructure" else 0


def cmd_status(args: argparse.Namespace, deps: Dependencies) -> int:
    experiment = Experiment(Path(args.root), args.experiment)
    records = read_records(experiment.results)
    out(f"Experiment {args.experiment}: {len(records)} record(s) in {experiment.results}")
    for record in records:
        out(_line(record))
    outcomes = Counter(r.outcome for r in records)
    out(f"  outcomes: {dict(sorted(outcomes.items()))}")
    skips = read_skips(experiment.skipped)
    if skips:
        groups = Counter(f"{s.proposal_id} {s.condition} ({s.reason}, {s.grant_count} grants)" for s in skips)
        out(f"  not run (not applicable, not results): {len(skips)} {dict(sorted(groups.items()))}")
    if records:
        runs = [r.agent_runs[-1] for r in records if r.agent_runs]
        out(f"  total wall time {sum(r.wall_ms for r in records) / 1000:.1f} s; model time "
            f"{sum(x.get('llm_time_ms', 0) for x in runs) / 1000:.1f} s; tokens "
            f"{sum(x.get('prompt_tokens', 0) for x in runs)}/{sum(x.get('output_tokens', 0) for x in runs)}")
    return 0


def cmd_score(args: argparse.Namespace, deps: Dependencies) -> int:
    experiment = Experiment(Path(args.root), args.experiment)
    meta_path = experiment.folder / "experiment.json"
    if not meta_path.exists():
        raise EvaluationError(f"no experiment named {args.experiment} in {args.root}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    kb = KnowledgeBase.from_directory(deps.settings.knowledge_dir)
    if meta["environment"]["corpus_sha256"] != kb.corpus_sha256:
        raise EvaluationError("the knowledge base changed since this experiment ran; its runs cannot be scored "
                              "against the current references")
    cases = load_cases(Path(args.manifest), kb, include_held_out=args.include_held_out)
    if args.include_held_out:
        log_held_out_access(experiment.folder, cases, "score")
    inputs = {p.stem: FrozenInput.model_validate_json(p.read_text(encoding="utf-8"))
              for p in sorted((experiment.folder / "inputs").glob("PRP-*.json"))}
    try:
        rows = score_records(read_records(experiment.results), cases, kb=kb, inputs=inputs,
                             experiment_as_of=date.fromisoformat(meta["as_of"]))
    except IncompatibleEvaluation as exc:
        out("Refused: these runs rest on different policy versions from the references; nothing was scored.")
        for problem in exc.problems:
            out(f"  {problem}")
        return 2
    write_scores(experiment.folder / "scores.jsonl", rows)
    report = build_report(rows, meta=meta, cases=cases, skipped=read_skips(experiment.skipped),
                          key_controls={c for c, entry in kb.controls.items() if entry.key_control},
                          human_decisions=recorded_human_decisions([Path(p) for p in args.decisions_db or ()]))
    json_path, md_path = write_report(experiment.folder, report)
    for banner in report["banners"]:
        out(f"  {banner}")
    out(f"  scored {sum(1 for r in rows if r['score'])} of {len(rows)} run(s); wrote {json_path.name} and {md_path.name}"
        f" in {experiment.folder}")
    return 0


def cmd_report(args: argparse.Namespace, deps: Dependencies) -> int:
    path = Experiment(Path(args.root), args.experiment).folder / "report.md"
    if not path.exists():
        raise EvaluationError("no report yet: run 'score' first")
    out(path.read_text(encoding="utf-8"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m ops_lab.evaluation", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--experiment", required=True, help="experiment name (a folder under --root)")
        p.add_argument("--root", default=str(DEFAULT_ROOT), help="default: var/evaluation")
        p.add_argument("--as-of", type=date.fromisoformat, default=None,
                       help="the proposal date for a new experiment (default: today); fixed once created")

    freeze = sub.add_parser("freeze", help="run the production Business step and freeze the Risk input")
    common(freeze)
    freeze.add_argument("proposals", nargs="+", help="proposal files (PRP-NNNN.json)")
    run = sub.add_parser("run", help="run (or resume) repeated consultations")
    common(run)
    run.add_argument("--mode", choices=("risk_only", "end_to_end"), default="risk_only")
    run.add_argument("--condition", action="append", choices=("grants", "no_grants"))
    run.add_argument("--proposal", action="append", help="risk_only: limit to these frozen proposals")
    run.add_argument("--repeats", type=int, required=True)
    run.add_argument("--model-state", choices=("warm", "cold"), default="warm")
    run.add_argument("--max-runs", type=int, default=None)
    run.add_argument("proposals", nargs="*", help="end_to_end: proposal files")
    status = sub.add_parser("status", help="list the runs recorded so far")
    common(status)
    score = sub.add_parser("score", help="score finished runs against the reference set and write the report")
    common(score)
    score.add_argument("--manifest", default=str(PROJECT_ROOT / "data" / "evaluation" / "manifest.json"))
    score.add_argument("--include-held-out", action="store_true", help="also score held-out cases (logged)")
    score.add_argument("--decisions-db", action="append", help="a workflow database with recorded human decisions "
                                                                "(opened read-only)")
    report = sub.add_parser("report", help="print the last report")
    common(report)
    return parser


COMMANDS = {"freeze": cmd_freeze, "run": cmd_run, "status": cmd_status, "score": cmd_score, "report": cmd_report}


def main(argv: list[str] | None = None, *, deps: Dependencies | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "run" and args.mode == "end_to_end" and not args.proposals:
        out("end_to_end needs proposal files")
        return 2
    try:
        return COMMANDS[args.command](args, deps or Dependencies(settings=Settings.from_env()))
    except EvaluationError as exc:
        out(f"Refused: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
