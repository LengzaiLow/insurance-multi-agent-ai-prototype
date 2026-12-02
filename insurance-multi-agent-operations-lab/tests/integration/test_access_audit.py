"""Refused document access stays in the audit trail whatever happens to the agent step."""

from __future__ import annotations

import pytest
from fakes import (
    DEFAULT_FINDINGS,
    Crash,
    ScriptedBusinessAgent,
    ScriptedRiskAgent,
    assessment_for,
    faithful_consolidation,
    load_knowledge,
    sample_analysis,
)

from ops_lab.agents.ports import RiskConsultationCompleted
from ops_lab.contracts import EvidencedStatement, RiskFinding
from ops_lab.knowledge import AccessDenied, KnowledgeError
from ops_lab.store import StoreTransaction
from ops_lab.workflows import PROCESS_CHANGE_DEFINITION, verify_workflow

pytestmark = pytest.mark.integration

CONFIDENTIAL = "RCS-FRAUD-IND@2026.1#2.1"
SECRET_TEXT = load_knowledge().lookup(CONFIDENTIAL)[1].text
SECRET_MARKERS = ("65 or more", "40 to 64", "enhanced desk review")


def denials(lab, wid):
    return [e for e in lab.store.list_events(wid) if e.event_type == "knowledge.access_denied"]


def assert_no_secret_anywhere(lab, wid) -> None:
    """Nothing a Business reader or AI operations can see may contain the confidential text."""
    events = " ".join(str(e.data) for e in lab.store.list_events(wid))
    readable = " ".join(a.content.model_dump_json() for a in lab.store.list_artifacts(wid))
    for marker in SECRET_MARKERS:
        assert marker not in events and marker not in readable, marker


def probe_then(output_factory):
    """An agent that tries the confidential section, swallows the refusal, then carries on."""
    def agent(request, knowledge):
        try:
            knowledge.get_section(CONFIDENTIAL)
        except AccessDenied:
            pass
        return output_factory(request)
    return agent


fabricated = lambda request: sample_analysis(intended_benefits=(  # noqa: E731
    EvidencedStatement(statement="Made-up evidence.", citations=("BOP-METRICS@2026.1#9.9",)),))


def test_refusals_survive_rejected_outputs(make_lab) -> None:
    lab = make_lab(business=ScriptedBusinessAgent(analyses=[probe_then(fabricated)] * 3))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "business_analysis_failed"
    assert "retrieval_record" not in lab.artifact_kinds(wid)  # no attempt succeeded, so no ledger was committed

    confidential = [e for e in denials(lab, wid) if e.data["target"] == CONFIDENTIAL]
    failed_runs = [r for r in lab.store.list_step_runs(wid) if r.state == "business_analysis"]
    assert [e.data["attempt"] for e in confidential] == [1, 2, 3]
    assert [e.data["run_id"] for e in confidential] == [r.run_id for r in failed_runs]
    assert {(e.actor, e.data["code"]) for e in confidential} == {("agent:business-operations", "confidential")}
    # Each refusal is recorded before the rejection of the same attempt.
    rejections = [e for e in lab.store.list_events(wid) if e.event_type == "step.output_rejected"]
    assert all(d.seq < r.seq for d, r in zip(confidential, rejections, strict=True))
    assert_no_secret_anywhere(lab, wid)
    assert verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid).ok


def test_refusals_survive_agent_failures(make_lab) -> None:
    def explodes(request):
        raise RuntimeError("model server returned 500")

    lab = make_lab(business=ScriptedBusinessAgent(analyses=[probe_then(explodes)] * 3))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "business_analysis_failed"
    assert lab.event_types(wid).count("step.failed") == 3
    assert [e.data["attempt"] for e in denials(lab, wid)] == [1, 2, 3]


def test_refusals_survive_a_crash_and_restart(make_lab) -> None:
    def crashes(request):
        raise Crash()

    lab = make_lab(business=ScriptedBusinessAgent(analyses=[probe_then(crashes)]))
    wid = lab.submit().workflow_id
    with pytest.raises(Crash):
        lab.engine.run_workflow(wid)

    lab = lab.restart()
    assert [(e.data["attempt"], e.data["target"]) for e in denials(lab, wid)] == [(1, CONFIDENTIAL)]
    lab.engine.recover()
    assert lab.engine.run_workflow(wid).state == "awaiting_risk_review"
    crashed_run = denials(lab, wid)[0].data["run_id"]
    assert {r.run_id: r.status for r in lab.store.list_step_runs(wid)}[crashed_run] == "abandoned"
    assert lab.store.verify_chain().ok
    assert verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid).ok


def test_refusals_in_successful_steps_match_the_retrieval_record(make_lab) -> None:
    lab = make_lab(business=ScriptedBusinessAgent(consolidations=[probe_then(faithful_consolidation)]))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "awaiting_risk_review"
    events = [(e.data["target"], e.data["code"]) for e in denials(lab, wid) if e.data["state"] == "business_consolidation"]
    record = lab.evidence_records(wid)["business_consolidation"]
    agent_refusals = [(d.target, d.code) for d in record.denials if d.code != "not_grantable"]
    assert events == agent_refusals == [(CONFIDENTIAL, "confidential")]


def test_requests_carrying_confidential_text_are_redacted(make_lab) -> None:
    def smuggler(request, knowledge):
        secret = knowledge.get_section(CONFIDENTIAL).text  # Risk may read it
        for attempt in (secret, f"{CONFIDENTIAL} {secret}"):
            try:
                knowledge.get_section(attempt)
            except KnowledgeError:
                pass
        try:
            knowledge.get_control(secret)
        except KnowledgeError:
            pass
        return RiskConsultationCompleted(assessment=assessment_for(request))

    lab = make_lab(risk=ScriptedRiskAgent([smuggler]))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "awaiting_risk_review"
    targets = [e.data["target"] for e in denials(lab, wid)]
    assert len(targets) == 3 and all(t.startswith("(unrecognised request") for t in targets)
    assert_no_secret_anywhere(lab, wid)


def test_rejected_outputs_never_echo_their_content_into_the_log(make_lab) -> None:
    def invalid_output(request, knowledge):
        secret = knowledge.get_section(CONFIDENTIAL).text
        # An invalid field value: Pydantic's default message would quote it in full.
        RiskFinding(**{**DEFAULT_FINDINGS[0].model_dump(), "severity": secret})

    lab = make_lab(risk=ScriptedRiskAgent([invalid_output] * 3))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "risk_consultation_failed"
    errors = [e.data["error"] for e in lab.store.list_events(wid) if e.event_type == "step.output_rejected"]
    assert len(errors) == 3 and all(e.startswith("ValidationError (RiskFinding") and "severity" in e for e in errors)
    assert_no_secret_anywhere(lab, wid)


def test_an_unrecordable_refusal_fails_the_step_closed(make_lab, monkeypatch) -> None:
    original = StoreTransaction.append_event

    def refuses_denials(self, event_type, **kwargs):
        if event_type == "knowledge.access_denied":
            raise OSError("audit store unavailable")
        return original(self, event_type, **kwargs)

    monkeypatch.setattr(StoreTransaction, "append_event", refuses_denials)
    lab = make_lab(business=ScriptedBusinessAgent(analyses=[probe_then(lambda r: sample_analysis())] * 3))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "business_analysis_failed"  # never silently succeeds without its audit record
    failures = [e.data["error"] for e in lab.store.list_events(wid) if e.event_type == "step.failed"]
    assert len(failures) == 3 and all(f.startswith("OSError (details withheld") for f in failures)


def test_refusal_events_leave_permissions_and_approvals_unchanged(make_lab) -> None:
    lab = make_lab(business=ScriptedBusinessAgent(analyses=[probe_then(lambda r: sample_analysis())]))
    wid = lab.submit_and_run().workflow_id
    assert len(denials(lab, wid)) == 1
    assert lab.evidence_records(wid)["business_analysis"].cited_citation_ids == ("BOP-METRICS@2026.1#2.1",)
    lab.risk_decide(wid)
    assert lab.business_decide(wid).workflow.state == "approved_for_planning"
    assert verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid).ok
