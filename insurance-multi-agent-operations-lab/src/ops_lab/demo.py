"""M3 demonstration: PRP-0001 through the real local agents, up to the Human Risk Review.

    python -m ops_lab.demo [--db var/demo/m3-demo.db]

* It checks the local model first. If Ollama or the model is unavailable, it says so and
  stops. Nothing is simulated.
* Everything printed is read back from the workflow store: messages, the agents' tool calls,
  verified citations and quotes, findings, the revised recommendation and measured metrics.
* It stops where the workflow stops: at a human checkpoint, or at a failure state. No
  approval is ever made by this script.
* A JSON transcript is written next to the database (``var/`` is git-ignored).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from ops_lab.agents.runtime import build_ollama_ports
from ops_lab.config import PROJECT_ROOT, Settings
from ops_lab.contracts import ProcessChangeProposal, human
from ops_lab.knowledge import KnowledgeBase
from ops_lab.llm import check_ollama
from ops_lab.metrics import workflow_metrics
from ops_lab.staff import StaffDirectory
from ops_lab.store import SqliteStore
from ops_lab.workflows import (
    PROCESS_CHANGE_DEFINITION,
    ApprovalService,
    SqliteWorkflowEngine,
    WorkflowService,
    build_steps,
)

PROPOSAL = PROJECT_ROOT / "data" / "proposals" / "PRP-0001.json"


def out(text: str = "") -> None:
    print(str(text).encode("ascii", "replace").decode("ascii"))


def principal(p) -> str:
    data = p.model_dump()
    return f"{data['kind']}:{data.get('agent_id') or data.get('component') or data.get('staff_id') or data.get('role')}"


def run(db_path: Path) -> int:
    settings = Settings.from_env()
    status = check_ollama(settings)
    if not status.ready:
        out(f"The local model is not available ({status.problem or 'not ready'}). No demonstration was run.")
        return 2
    out(f"Local model: {settings.ollama_model} on Ollama {status.server_version} (inference stays local)")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    store = SqliteStore(db_path)
    staff = StaffDirectory.from_json_file(settings.staff_path)
    knowledge = KnowledgeBase.from_directory(settings.knowledge_dir)
    engine = SqliteWorkflowEngine(store, PROCESS_CHANGE_DEFINITION,
                                  build_steps(build_ollama_ports(settings), knowledge), staff,
                                  max_attempts=settings.max_step_attempts)
    proposal = ProcessChangeProposal.model_validate_json(PROPOSAL.read_text(encoding="utf-8"))
    engine.recover()
    workflow = WorkflowService(store, PROCESS_CHANGE_DEFINITION, staff).submit(
        proposal, actor=human(proposal.submitted_by))
    started = time.perf_counter()
    workflow = engine.run_workflow(workflow.workflow_id)
    elapsed = time.perf_counter() - started
    wid = workflow.workflow_id

    out(f"\n=== {wid}: '{proposal.title}' -> {workflow.state} after {elapsed:.1f} s of agent work")
    out("\n--- Inter-agent message history (Business -> Orchestrator -> Risk -> Orchestrator -> Business)")
    for message in store.list_messages(wid):
        e, p = message.envelope, message.envelope.payload
        detail = ""
        if e.message_type == "consultation_request":
            detail = f"questions={list(p.question_ids)} scope={list(p.changes_in_scope)}"
        elif e.message_type == "consultation_response":
            detail = f"outcome={p.outcome}" + (f" reason={p.reason}" if p.reason else "")
        elif e.message_type in ("task_assignment",):
            detail = f"task={p.task} attempt={p.attempt}"
        elif e.message_type == "approval_request":
            detail = f"checkpoint={p.checkpoint} package_sha256={p.package_ref.sha256[:16]}..."
        out(f"  {message.seq:>3} {e.message_type:<22} {principal(e.sender):<28} -> {principal(e.recipient):<28} {detail}")

    out("\n--- Tool calls chosen by the model (from the audit trail)")
    for event in store.list_events(wid):
        if event.event_type == "agent.tool_call":
            d = event.data
            arg = d.get("query") or d.get("citation_id") or d.get("control_id") or ""
            out(f"  {event.actor:<27} {d['tool']:<24} {d['code']:<16} {arg}")
        elif event.event_type == "agent.run":
            d = event.data
            out(f"  >> {d['agent_id']} {d['task']}: {d['outcome']} ({d['tool_calls']} tool calls, {d['rounds']} model "
                f"rounds, {d['llm_time_ms'] / 1000:.1f} s inference, {d['prompt_tokens']}/{d['output_tokens']} tokens)")

    artifacts = {a.artifact_kind: a.content for a in store.list_artifacts(wid)}
    analysis = artifacts.get("business_analysis")
    if analysis:
        out(f"\n--- Business analysis (produced_by={analysis.produced_by})\n  {analysis.summary}")
        for item in analysis.intended_benefits:
            out(f"  + {item.statement} {list(item.citations)}")
        for item in analysis.drawbacks:
            out(f"  - {item.statement} {list(item.citations)}")
    assessment = artifacts.get("risk_assessment")
    if assessment:
        out(f"\n--- Risk assessment (produced_by={assessment.produced_by}, completeness={assessment.completeness})")
        for f in assessment.findings:
            out(f"  {f.finding_id} [{f.severity}] {f.title}  changes={list(f.affected_change_ids)} "
                f"controls={list(f.control_ids)}")
            out(f"      citations (verified retrieved): {list(f.citations)}")
            for q in f.evidence:
                out(f"      quote (verified verbatim) {q.citation_id}: \"{q.quote[:160]}\"")
        for n in assessment.no_finding_changes:
            out(f"  no weakness for {n.change_id}: {n.rationale[:120]} {list(n.citations)}")
        for s in assessment.model_suggestions:
            out(f"  model suggestion (not evidence): {s[:160]}")
    recommendation = artifacts.get("consolidated_recommendation")
    if recommendation:
        out(f"\n--- Revised business recommendation (produced_by={recommendation.produced_by})\n  {recommendation.summary}")
        for c in recommendation.change_recommendations:
            out(f"  {c.change_id}: {c.position:<24} findings={list(c.finding_ids)}  {c.rationale[:120]}")
        out(f"  Decision requested from the human Business Approver: {recommendation.decision_requested}")

    checkpoint = ApprovalService(store, PROCESS_CHANGE_DEFINITION, staff).open_checkpoint(wid)
    out("\n--- Where the workflow stopped")
    if checkpoint:
        out(f"  Waiting for a human with role '{checkpoint.required_role}' to review package "
            f"{checkpoint.package_sha256[:16]}... No agent can pass this checkpoint.")
    else:
        out(f"  {workflow.state}: no approval path is open.")
    metrics = workflow_metrics(store, wid)
    out(f"\n--- Measured metrics\n  {json.dumps(metrics['totals'])}\n  elapsed seconds to state: "
        f"{json.dumps(metrics['elapsed_s_to_state'])}")
    transcript = db_path.with_suffix(".json")
    transcript.write_text(json.dumps({
        "workflow_id": wid, "state": workflow.state, "elapsed_s": round(elapsed, 1), "model": settings.ollama_model,
        "metrics": metrics, "artifacts": {k: v.model_dump(mode="json") for k, v in artifacts.items()},
        "events": [{"seq": e.seq, "type": e.event_type, "actor": e.actor, "data": e.data}
                   for e in store.list_events(wid)],
    }, indent=1, default=str), encoding="utf-8")
    out(f"\nTranscript: {transcript}")
    store.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ops_lab.demo", description=__doc__.split("\n")[0])
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    parser.add_argument("--db", type=Path, default=PROJECT_ROOT / "var" / "demo" / f"m3-demo-{stamp}.db")
    return run(parser.parse_args(argv).db)


if __name__ == "__main__":
    sys.exit(main())
