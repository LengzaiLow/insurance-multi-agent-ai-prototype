"""End-to-end Business -> Risk -> Business -> Risk Officer -> Business Approver paths."""

from __future__ import annotations

import pytest
from fakes import APPROVER, DUAL_ROLE, RISK_OFFICER, SUBMITTER, sample_proposal

from ops_lab.contracts import (
    AgentPrincipal,
    ConsultationRequest,
    DecisionPackage,
    HumanPrincipal,
    ReviewPackage,
    RoleQueue,
    human,
)
from ops_lab.workflows import PROCESS_CHANGE_DEFINITION, ApprovalRefused, verify_workflow

pytestmark = pytest.mark.integration


def test_full_path_to_approved_for_planning(lab) -> None:
    workflow = lab.submit_and_run()
    wid = workflow.workflow_id
    assert workflow.state == "awaiting_risk_review"

    # The automated part: three agent steps, each assigned by the orchestrator.
    assert lab.message_types(wid) == [
        "task_assignment", "consultation_request",
        "task_assignment", "consultation_response",
        "task_assignment", "approval_request",
    ]
    assert lab.artifact_kinds(wid) == [
        "proposal",
        "business_analysis", "retrieval_record",  # analysis + the Business Agent's evidence record
        "risk_assessment", "retrieval_record",  # assessment + the Risk Agent's evidence record
        "consolidated_recommendation", "retrieval_record", "review_package",
    ]
    request = lab.store.list_messages(wid, message_type="consultation_request")[0]
    assert isinstance(request.payload, ConsultationRequest)
    assert (request.envelope.sender.agent_id, request.envelope.recipient.agent_id) == (
        "business-operations", "risk-compliance")
    response = lab.store.list_messages(wid, message_type="consultation_response")[0]
    assert response.payload.outcome == "completed" and response.envelope.correlation_id == request.message_id

    package = lab.approvals.open_checkpoint(wid)
    assert package.checkpoint == "risk_review" and package.required_role == "risk_reviewer"
    assert isinstance(package.package.content, ReviewPackage)
    assert package.package.content.highest_severity == "critical"
    assert package.request.envelope.recipient == RoleQueue(role="risk_reviewer")

    # Human checkpoint 1.
    result = lab.risk_decide(wid, decision="accept_with_conditions",
                             conditions=["Police report number required within 48 hours"])
    assert result.workflow.state == "awaiting_business_decision"
    decision_package = lab.approvals.open_checkpoint(wid).package.content
    assert isinstance(decision_package, DecisionPackage)
    assert decision_package.risk_conditions == ("Police report number required within 48 hours",)
    assert decision_package.risk_reviewer_id == RISK_OFFICER

    # Human checkpoint 2.
    result = lab.business_decide(wid, decision="approve")
    assert result.workflow.state == "approved_for_planning"
    assert lab.approvals.open_checkpoint(wid) is None

    approvals = lab.store.list_approvals(wid)
    assert [(a.checkpoint, a.decision, a.decider_id) for a in approvals] == [
        ("risk_review", "accept_with_conditions", RISK_OFFICER), ("business_decision", "approve", APPROVER)]
    assert all(a.staff_directory_sha256 == lab.staff.sha256 for a in approvals)
    decisions = lab.store.list_messages(wid, message_type="approval_decision")
    assert all(isinstance(m.envelope.sender, HumanPrincipal) for m in decisions)
    assert lab.message_types(wid)[-1] == "status_notice"

    report = verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid)
    assert report.ok, report.problems


def test_no_agent_ever_authors_a_decision_or_changes_state(lab) -> None:
    wid = lab.submit_and_run().workflow_id
    lab.risk_decide(wid)
    lab.business_decide(wid)
    for event in lab.store.list_events(wid):
        if event.event_type in ("state.changed", "approval.recorded"):
            assert not event.actor.startswith("agent:"), event
    for message in lab.store.list_messages(wid):
        if isinstance(message.envelope.sender, AgentPrincipal):
            assert message.envelope.message_type in ("consultation_request", "consultation_response")


def test_agents_only_ever_see_input_contracts_and_their_own_session(lab) -> None:
    lab.submit_and_run()
    for recorded in (*lab.business.analysis_inputs, *lab.business.consolidation_inputs, *lab.risk.inputs):
        fields = type(recorded).model_fields
        assert set(fields) <= {"workflow_id", "revision", "proposal", "analysis", "assessment", "assessment_ref",
                               "request", "request_message_id"}
    # Each call got a fresh knowledge session scoped to that agent and step, nothing else.
    assert [s.agent.agent_id for s in lab.business.sessions] == ["business-operations"] * 2
    assert [s.step_state for s in lab.business.sessions] == ["business_analysis", "business_consolidation"]
    assert [(s.agent.agent_id, s.step_state) for s in lab.risk.sessions] == [("risk-compliance", "risk_consultation")]


def test_business_rejection(lab) -> None:
    wid = lab.submit_and_run().workflow_id
    lab.risk_decide(wid)
    assert lab.business_decide(wid, decision="reject").workflow.state == "rejected"


def test_return_for_revision_and_resubmit_starts_a_new_revision(lab) -> None:
    wid = lab.submit_and_run().workflow_id
    first_package = lab.package_sha(wid)
    assert lab.risk_decide(wid, decision="return_for_revision",
                           rationale="Identity checks must stay; please revise CHG-4.").workflow.state == "returned_for_revision"
    notice = lab.store.list_messages(wid, message_type="status_notice")[-1]
    assert notice.envelope.recipient == human(SUBMITTER) and notice.payload.notice == "returned_for_revision"

    revised = sample_proposal(title="Simplify motor claims intake (revised)")
    workflow = lab.workflows.resubmit(wid, revised, actor=human(SUBMITTER))
    assert (workflow.state, workflow.revision) == ("business_analysis", 2)
    assert lab.engine.run_workflow(wid).state == "awaiting_risk_review"

    # The revision-1 package cannot be used to approve revision 2.
    with pytest.raises(ApprovalRefused) as refusal:
        lab.approvals.decide(wid, "risk_review", actor=human(RISK_OFFICER), decision="accept",
                             rationale="Approving the old package.", reviewed_artifact_sha256=first_package)
    assert refusal.value.code == "stale_package"
    lab.risk_decide(wid)
    lab.business_decide(wid)
    assert lab.state(wid) == "approved_for_planning"
    assert {a.revision for a in lab.store.list_approvals(wid)} == {1, 2}
    assert verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid).ok


def test_business_return_then_withdraw(lab) -> None:
    wid = lab.submit_and_run().workflow_id
    lab.risk_decide(wid)
    lab.business_decide(wid, decision="return_for_revision")
    workflow = lab.workflows.withdraw(wid, actor=human(SUBMITTER), reason="Superseded by a wider programme.")
    assert workflow.state == "withdrawn"
    assert verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid).ok


def test_dual_role_person_may_sign_one_checkpoint_but_not_both(lab) -> None:
    wid = lab.submit_and_run().workflow_id
    lab.risk_decide(wid, by=DUAL_ROLE)
    with pytest.raises(ApprovalRefused) as refusal:
        lab.business_decide(wid, by=DUAL_ROLE)
    assert refusal.value.code == "same_reviewer_conflict"
    assert lab.business_decide(wid, by=APPROVER).workflow.state == "approved_for_planning"


def test_the_runner_leaves_human_checkpoints_alone(lab) -> None:
    wid = lab.submit_and_run().workflow_id
    runs_before = len(lab.store.list_step_runs(wid))
    for _ in range(5):
        lab.engine.run_pending()
        lab.engine.run_workflow(wid)
    assert lab.state(wid) == "awaiting_risk_review"
    assert len(lab.store.list_step_runs(wid)) == runs_before
    lab.risk_decide(wid)
    for _ in range(3):
        lab.engine.run_pending()
    assert lab.state(wid) == "awaiting_business_decision"
