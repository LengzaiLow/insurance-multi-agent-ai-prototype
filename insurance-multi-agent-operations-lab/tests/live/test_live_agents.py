"""Opt-in tests against the real local model:  pytest -m ollama -s

These need Ollama running with the configured model (default qwen3:8b). They skip, rather
than fail, when the server or model is unavailable. A *fallback* result is a FAILURE here:
these tests exist to prove genuine model reasoning, and a deterministic fallback must never
pass for it. Each test prints its measured outcome and timings (run with -s to see them).
"""

from __future__ import annotations

import time
from datetime import date

import pytest
from fakes import Lab, load_knowledge, sample_analysis, sample_proposal

from ops_lab.agents.base import AgentLimits
from ops_lab.agents.business import OllamaBusinessAgent
from ops_lab.agents.ports import (
    AnalysisInput,
    ConsolidationInput,
    ConsultationInput,
    RiskConsultationCompleted,
)
from ops_lab.agents.risk import OllamaRiskAgent
from ops_lab.agents.runtime import build_ollama_ports
from ops_lab.agents.telemetry import RecordingTelemetry
from ops_lab.config import Settings
from ops_lab.contracts import BUSINESS_AGENT, RISK_AGENT, ArtifactRef, ConsultationQuestionDraft
from ops_lab.knowledge import collect_citations
from ops_lab.knowledge.evidence import evidence_problems
from ops_lab.llm import OllamaChatClient, check_ollama
from ops_lab.metrics import workflow_metrics
from ops_lab.workflows import PROCESS_CHANGE_DEFINITION, SqliteWorkflowEngine, build_steps
from ops_lab.workflows.rules import build_consultation_request

pytestmark = pytest.mark.ollama

TODAY = date(2026, 11, 12)
SETTINGS = Settings.from_env()
REF = {kind: ArtifactRef(artifact_id=f"ART-00000000000{i}", artifact_kind=kind, sha256=str(i) * 64)
       for i, kind in enumerate(("proposal", "business_analysis", "risk_assessment"), start=1)}


@pytest.fixture(scope="module")
def client():
    status = check_ollama(SETTINGS)
    if not status.ready:
        pytest.skip(f"local model not available: {status.problem}")
    return OllamaChatClient(SETTINGS)


def session(agent, step, grants=()):
    return load_knowledge().open_session(agent, as_of=TODAY, workflow_id="WF-0001", revision=1, step_state=step,
                                         grants=grants)


def report(label: str, telemetry: RecordingTelemetry, started: float) -> None:
    run = telemetry.runs[-1]
    print(f"\n[live] {label}: outcome={run.outcome} reason={run.reason_code} rounds={run.rounds} "
          f"tool_calls={run.tool_calls} refusals={run.tool_refusals} drafts={run.draft_attempts} "
          f"llm_ms={run.llm_time_ms} tokens={run.prompt_tokens}/{run.output_tokens} wall_s={time.perf_counter() - started:.1f}"
          f" problems={run.draft_problem_codes}")


def require_model_reasoning(telemetry: RecordingTelemetry) -> None:
    run = telemetry.runs[-1]
    if run.outcome == "fallback":
        pytest.fail(f"DETERMINISTIC FALLBACK, not model reasoning (reason {run.reason_code}, problems "
                    f"{run.draft_problem_codes})")


@pytest.fixture(scope="module")
def risk_result(client):
    request = build_consultation_request(
        proposal=sample_proposal(), proposal_ref=REF["proposal"], analysis_ref=REF["business_analysis"],
        agent_questions=[ConsultationQuestionDraft(question="Does deferring the police report weaken theft controls?")])
    telemetry, started = RecordingTelemetry(), time.perf_counter()
    result = OllamaRiskAgent(client, AgentLimits.from_settings(SETTINGS)).assess(
        ConsultationInput(workflow_id="WF-0001", revision=1, request_message_id="MSG-0000000000AA", request=request,
                          proposal=sample_proposal()),
        session(RISK_AGENT, "risk_consultation"), telemetry)
    report("risk consultation", telemetry, started)
    return result, telemetry


def test_live_business_analysis(client) -> None:
    telemetry, started, knowledge = RecordingTelemetry(), time.perf_counter(), session(BUSINESS_AGENT, "business_analysis")
    analysis = OllamaBusinessAgent(client, AgentLimits.from_settings(SETTINGS)).analyse_proposal(
        AnalysisInput(workflow_id="WF-0001", revision=1, proposal=sample_proposal()), knowledge, telemetry)
    report("business analysis", telemetry, started)
    require_model_reasoning(telemetry)
    assert analysis.produced_by == "model" and telemetry.tool_calls
    assert evidence_problems(knowledge, analysis) == []  # every citation was really retrieved


def test_live_risk_consultation_uses_real_tool_calls(risk_result) -> None:
    result, telemetry = risk_result
    require_model_reasoning(telemetry)
    assert sum(1 for e in telemetry.tool_calls if e.ok) >= 2, "the model made no successful tool calls"
    partial = getattr(result, "assessment", None) or getattr(result, "partial_assessment", None)
    assert partial is not None and partial.produced_by == "model"
    print(f"[live] risk result: {result.outcome}; findings="
          f"{[(f.finding_id, f.severity, f.affected_change_ids, f.control_ids) for f in partial.findings]}")


def test_live_consolidation_incorporates_the_findings(client, risk_result) -> None:
    result, _ = risk_result
    if not isinstance(result, RiskConsultationCompleted):
        pytest.skip(f"the live risk consultation was {result.outcome}; consolidation needs a completed one")
    assessment = result.assessment
    grants = load_knowledge().issue_grants(BUSINESS_AGENT, collect_citations(assessment), as_of=TODAY,
                                           reason="cited in risk assessment").grants
    telemetry, started = RecordingTelemetry(), time.perf_counter()
    recommendation = OllamaBusinessAgent(client, AgentLimits.from_settings(SETTINGS)).consolidate(
        ConsolidationInput(workflow_id="WF-0001", revision=1, proposal=sample_proposal(), analysis=sample_analysis(),
                           assessment=assessment, assessment_ref=REF["risk_assessment"]),
        session(BUSINESS_AGENT, "business_consolidation", grants), telemetry)
    report("consolidation", telemetry, started)
    require_model_reasoning(telemetry)
    assert recommendation.risk_finding_ids == assessment.finding_ids
    assert {m.finding_id for m in recommendation.mitigation_proposals} == set(assessment.finding_ids)


def test_live_end_to_end_pauses_at_the_human_risk_review(client, tmp_path) -> None:
    lab = Lab(tmp_path / "live.db")
    lab.engine = SqliteWorkflowEngine(lab.store, PROCESS_CHANGE_DEFINITION,
                                      build_steps(build_ollama_ports(SETTINGS, client=client), lab.knowledge), lab.staff)
    started = time.perf_counter()
    wid = lab.submit(sample_proposal()).workflow_id
    state = lab.engine.run_workflow(wid).state
    metrics = workflow_metrics(lab.store, wid)
    outcomes = [(e.data["task"], e.data["outcome"]) for e in lab.store.list_events(wid) if e.event_type == "agent.run"]
    print(f"\n[live] end-to-end: state={state} wall_s={time.perf_counter() - started:.1f} outcomes={outcomes}\n"
          f"[live] totals={metrics['totals']}")
    assert state == "awaiting_risk_review", f"the live workflow stopped at {state}: {outcomes}"
    assert all(outcome == "model" for _, outcome in outcomes), f"fallback or incomplete result: {outcomes}"
    lab.close()
