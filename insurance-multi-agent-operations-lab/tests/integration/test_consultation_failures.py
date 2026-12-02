"""A failed or incomplete Risk consultation can never pass for a successful one."""

from __future__ import annotations

import pytest
from fakes import (
    AI_OPERATOR,
    APPROVER,
    RISK_OFFICER,
    SUBMITTER,
    ScriptedBusinessAgent,
    ScriptedRiskAgent,
    assessment_for,
    failed,
    incomplete,
)

from ops_lab.agents.ports import RiskConsultationCompleted
from ops_lab.contracts import ORCHESTRATOR, RISK_AGENT, ArtifactRef, ReviewPackage, human
from ops_lab.ids import new_id
from ops_lab.workflows import PROCESS_CHANGE_DEFINITION, ApprovalRefused, TransitionRefused, verify_workflow

pytestmark = pytest.mark.integration


def assert_stopped_before_review(lab, wid) -> None:
    assert lab.state(wid) == "risk_consultation_failed"
    assert lab.business.consolidation_inputs == []  # consolidation never ran
    assert "review_package" not in lab.artifact_kinds(wid)
    assert lab.store.list_messages(wid, message_type="approval_request") == []
    assert lab.approvals.open_checkpoint(wid) is None
    for _ in range(3):
        lab.engine.run_pending()
    assert lab.state(wid) == "risk_consultation_failed"
    with pytest.raises(ApprovalRefused) as refusal:
        lab.approvals.decide(wid, "risk_review", actor=human(RISK_OFFICER), decision="accept",
                             rationale="Accepting whatever there is.", reviewed_artifact_sha256="0" * 64)
    assert refusal.value.code == "wrong_state"
    assert verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid).ok


def last_response(lab, wid):
    return lab.store.list_messages(wid, message_type="consultation_response")[-1]


def test_incomplete_consultation_stops_the_workflow(make_lab) -> None:
    lab = make_lab(risk=ScriptedRiskAgent([incomplete]))
    wid = lab.submit_and_run().workflow_id
    assert_stopped_before_review(lab, wid)
    response = last_response(lab, wid).payload
    assert response.outcome == "incomplete" and not response.is_successful
    assert response.unanswered_question_ids == ("Q-2", "Q-3")
    partial = lab.store.get_artifact(response.assessment_ref.artifact_id).content
    assert partial.completeness == "incomplete" and partial.status == "Pending Human Risk Review"


def test_failed_consultation_stops_the_workflow(make_lab) -> None:
    lab = make_lab(risk=ScriptedRiskAgent([failed]))
    wid = lab.submit_and_run().workflow_id
    assert_stopped_before_review(lab, wid)
    response = last_response(lab, wid)
    assert response.payload.outcome == "failed" and response.payload.assessment_ref is None
    assert response.envelope.sender == RISK_AGENT
    assert "risk_assessment" not in lab.artifact_kinds(wid)


def test_a_falsely_completed_consultation_is_downgraded(make_lab) -> None:
    def overclaims(request):  # says "completed" but skips question Q-3
        return RiskConsultationCompleted(assessment=assessment_for(request, answer=("Q-1", "Q-2")))

    lab = make_lab(risk=ScriptedRiskAgent([overclaims]))
    wid = lab.submit_and_run().workflow_id
    assert_stopped_before_review(lab, wid)
    response = last_response(lab, wid).payload
    assert response.outcome == "incomplete" and response.unanswered_question_ids == ("Q-3",)
    stored = lab.store.get_artifact(response.assessment_ref.artifact_id).content
    assert stored.completeness == "incomplete"
    downgrade = [e for e in lab.store.list_events(wid) if e.event_type == "consultation.downgraded"][0]
    assert downgrade.data["claimed_outcome"] == "completed" and downgrade.data["final_outcome"] == "incomplete"


def test_a_completed_consultation_that_skips_a_change_is_downgraded(make_lab) -> None:
    def skips_changes(request):  # findings cover CHG-2 and CHG-4 only; nothing is said about the rest
        return RiskConsultationCompleted(assessment=assessment_for(request, cover_all=False))

    lab = make_lab(risk=ScriptedRiskAgent([skips_changes]))
    wid = lab.submit_and_run().workflow_id
    assert_stopped_before_review(lab, wid)
    response = last_response(lab, wid).payload
    assert response.outcome == "incomplete"
    downgrade = [e for e in lab.store.list_events(wid) if e.event_type == "consultation.downgraded"][0]
    assert any("changes in scope were not assessed" in r for r in downgrade.data["reasons"])


def test_an_assessment_of_a_different_request_is_a_failure(make_lab) -> None:
    def wrong_request(request):
        return RiskConsultationCompleted(assessment=assessment_for(request, request_message_id="MSG-0000000000BB"))

    lab = make_lab(risk=ScriptedRiskAgent([wrong_request]))
    wid = lab.submit_and_run().workflow_id
    assert_stopped_before_review(lab, wid)
    assert last_response(lab, wid).payload.outcome == "failed"


def test_repeated_errors_are_recorded_as_an_explicit_failed_consultation(make_lab) -> None:
    lab = make_lab(risk=ScriptedRiskAgent([TimeoutError("qwen3:8b timed out")] * 3))
    wid = lab.submit_and_run().workflow_id
    assert_stopped_before_review(lab, wid)
    runs = [r for r in lab.store.list_step_runs(wid) if r.state == "risk_consultation"]
    assert [(r.attempt, r.status) for r in runs] == [(1, "failed"), (2, "failed"), (3, "failed")]
    response = last_response(lab, wid)
    assert response.envelope.sender == ORCHESTRATOR  # the system can only ever record a failure
    assert response.payload.outcome == "failed" and "TimeoutError (details withheld" in response.payload.reason
    assert "qwen3:8b timed out" not in response.payload.reason  # third-party text never reaches the log
    assert "step.exhausted" in lab.event_types(wid)


def test_a_human_retry_reruns_the_consultation(make_lab) -> None:
    lab = make_lab(risk=ScriptedRiskAgent([incomplete]))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "risk_consultation_failed"
    workflow = lab.workflows.retry(wid, actor=human(AI_OPERATOR), reason="Guidance index rebuilt.")
    assert (workflow.state, workflow.retry_epoch) == ("risk_consultation", 1)
    assert lab.engine.run_workflow(wid).state == "awaiting_risk_review"
    package = lab.approvals.open_checkpoint(wid).package.content
    assert isinstance(package, ReviewPackage)
    response = lab.store.get_message(package.consultation_response_id).payload
    assert response.outcome == "completed"  # the package rests on the successful second attempt
    lab.risk_decide(wid)
    lab.business_decide(wid)
    assert lab.state(wid) == "approved_for_planning"


def test_retry_resets_the_attempt_budget(make_lab) -> None:
    lab = make_lab(risk=ScriptedRiskAgent([RuntimeError("down")] * 3))
    wid = lab.submit_and_run().workflow_id
    lab.workflows.retry(wid, actor=human(RISK_OFFICER), reason="Model server restarted.")
    assert lab.engine.run_workflow(wid).state == "awaiting_risk_review"


@pytest.mark.parametrize(("staff_id", "code"), [(SUBMITTER, "missing_role"), (APPROVER, "missing_role"),
                                                ("STF-999", "unknown_staff")])
def test_who_may_retry_a_consultation(make_lab, staff_id, code) -> None:
    lab = make_lab(risk=ScriptedRiskAgent([failed]))
    wid = lab.submit_and_run().workflow_id
    with pytest.raises(TransitionRefused) as refusal:
        lab.workflows.retry(wid, actor=human(staff_id), reason="please")
    assert refusal.value.code == code
    with pytest.raises(TransitionRefused) as refusal:
        lab.workflows.retry(wid, actor=RISK_AGENT, reason="I'd like another go")
    assert refusal.value.code == "agent_cannot_change_state"
    assert lab.state(wid) == "risk_consultation_failed"


def test_only_the_submitter_may_withdraw(make_lab) -> None:
    lab = make_lab(risk=ScriptedRiskAgent([failed]))
    wid = lab.submit_and_run().workflow_id
    with pytest.raises(TransitionRefused) as refusal:
        lab.workflows.withdraw(wid, actor=human("STF-006"), reason="not mine")
    assert refusal.value.code == "submitter_only"
    assert lab.workflows.withdraw(wid, actor=human(SUBMITTER), reason="Will rethink.").state == "withdrawn"


def test_failed_business_analysis_needs_a_human(make_lab) -> None:
    lab = make_lab(business=ScriptedBusinessAgent(analyses=[ConnectionError("Ollama is not running")] * 3))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "business_analysis_failed"
    assert lab.risk.inputs == []  # no consultation without an analysis
    notice = lab.store.list_messages(wid, message_type="status_notice")[-1]
    assert notice.payload.notice == "step_failed" and "ConnectionError (details withheld" in notice.payload.detail
    assert "Ollama is not running" not in notice.payload.detail
    with pytest.raises(TransitionRefused):
        lab.workflows.retry(wid, actor=human(RISK_OFFICER), reason="not my area")
    lab.workflows.retry(wid, actor=human(AI_OPERATOR), reason="Ollama restarted.")
    assert lab.engine.run_workflow(wid).state == "awaiting_risk_review"


def test_the_approval_service_reverifies_the_consultation_behind_a_package(make_lab) -> None:
    """Defence in depth: even a package pointing at an incomplete consultation is refused."""
    lab = make_lab(risk=ScriptedRiskAgent([incomplete]))
    wid = lab.submit_and_run().workflow_id
    response = last_response(lab, wid)
    proposal = lab.store.list_artifacts(wid, kind="proposal")[0]
    analysis = lab.store.list_artifacts(wid, kind="business_analysis")[0]
    fake_recommendation = ArtifactRef(artifact_id="ART-0000000000DD", artifact_kind="consolidated_recommendation",
                                      sha256="d" * 64)
    package = ReviewPackage(
        workflow_id=wid, revision=1, proposal_ref=proposal.ref, analysis_ref=analysis.ref,
        risk_assessment_ref=response.payload.assessment_ref, recommendation_ref=fake_recommendation,
        consultation_response_id=response.message_id,
    )
    with lab.store.transaction() as tx:
        stored = tx.insert_artifact(artifact_id=new_id("ART"), workflow_id=wid, revision=1, content=package,
                                    producer=ORCHESTRATOR)
    with pytest.raises(ApprovalRefused) as refusal:
        lab.approvals._require_completed_consultation(stored)
    assert refusal.value.code == "consultation_not_completed"
