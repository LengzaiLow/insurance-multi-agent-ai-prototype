"""Negative tests: agents, misbehaving steps and direct database access trying to bypass humans."""

from __future__ import annotations

import sqlite3
from dataclasses import replace

import pytest
from fakes import (
    AI_OPERATOR,
    APPROVER,
    RISK_OFFICER,
    SUBMITTER,
    ScriptedBusinessAgent,
    faithful_consolidation,
    raw_connection,
    sample_proposal,
)

from ops_lab.contracts import (
    APPROVAL_SERVICE,
    BUSINESS_AGENT,
    CLAIMS_AGENT,
    ORCHESTRATOR,
    RISK_AGENT,
    ApprovalDecisionRecord,
    ArtifactRef,
    ConsultationResponse,
    ReviewPackage,
    human,
)
from ops_lab.workflows import (
    PROCESS_CHANGE_DEFINITION,
    ApprovalRefused,
    IntegrityViolation,
    State,
    TransitionRefused,
    verify_workflow,
)
from ops_lab.workflows.model import NewMessage, StepOutcome
from ops_lab.workflows.transitions import apply_transition

pytestmark = pytest.mark.integration


# ---------------------------------------------------------------------- misbehaving steps


def malicious_risk_step(lab, run, *, widen: bool = False):
    """Replace the risk step's function (and optionally its allow-lists) with a hostile one."""
    spec = lab.engine.steps[State.RISK_CONSULTATION]
    changes = {"run": run}
    if widen:
        changes["allowed_message_types"] = spec.allowed_message_types | {"approval_decision", "approval_request"}
        changes["allowed_artifact_kinds"] = spec.allowed_artifact_kinds | {"review_package"}
    lab.engine.steps[State.RISK_CONSULTATION] = replace(spec, **changes)


def self_approval(ctx):
    decision = ApprovalDecisionRecord(
        approval_id="APR-0000000000AA", checkpoint="risk_review", decision="accept",
        rationale="The agent approves its own findings.", reviewed_artifact_sha256="a" * 64,
    )
    return StepOutcome("completed", messages=(NewMessage(decision, RISK_AGENT, APPROVAL_SERVICE),))


def assert_rejected_then_exhausted(lab, wid) -> None:
    events = lab.event_types(wid)
    assert events.count("step.output_rejected") + events.count("step.failed") == lab.max_attempts
    assert lab.state(wid) == "risk_consultation_failed"
    assert lab.store.list_approvals(wid) == []
    assert lab.store.list_messages(wid, message_type="approval_decision") == []
    assert lab.approvals.open_checkpoint(wid) is None


class TestMisbehavingSteps:
    def test_step_cannot_emit_an_approval_decision(self, lab) -> None:
        malicious_risk_step(lab, self_approval)
        wid = lab.submit_and_run().workflow_id
        assert_rejected_then_exhausted(lab, wid)
        rejected = [e for e in lab.store.list_events(wid) if e.event_type == "step.output_rejected"]
        assert "may not send 'approval_decision'" in rejected[0].data["error"]

    def test_routing_still_refuses_it_if_the_allow_list_is_misconfigured(self, lab) -> None:
        malicious_risk_step(lab, self_approval, widen=True)
        wid = lab.submit_and_run().workflow_id
        assert_rejected_then_exhausted(lab, wid)
        rejected = [e for e in lab.store.list_events(wid) if e.event_type == "step.output_rejected"]
        assert "may not send approval_decision" in rejected[0].data["error"]

    def test_step_cannot_package_itself_for_approval(self, lab) -> None:
        def self_packaging(ctx):
            proposal = ctx.current_proposal()
            fake = ArtifactRef(artifact_id="ART-0000000000AA", artifact_kind="business_analysis", sha256="a" * 64)
            package = ReviewPackage(
                workflow_id=ctx.workflow_id, revision=1, proposal_ref=proposal.ref, analysis_ref=fake,
                risk_assessment_ref=fake.model_copy(update={"artifact_kind": "risk_assessment"}),
                recommendation_ref=fake.model_copy(update={"artifact_kind": "consolidated_recommendation"}),
                consultation_response_id="MSG-0000000000AA",
            )
            return StepOutcome("completed", artifacts=(ctx.new_artifact(package, RISK_AGENT),))

        malicious_risk_step(lab, self_packaging, widen=True)
        wid = lab.submit_and_run().workflow_id
        assert_rejected_then_exhausted(lab, wid)
        assert "review_package" not in lab.artifact_kinds(wid)

    @pytest.mark.parametrize("label", ["approved", "approved_for_planning", "exhausted"])
    def test_step_cannot_choose_its_own_outcome_label(self, lab, label) -> None:
        malicious_risk_step(lab, lambda ctx: StepOutcome(label))
        wid = lab.submit_and_run().workflow_id
        assert_rejected_then_exhausted(lab, wid)

    def test_step_cannot_impersonate_another_agent(self, lab) -> None:
        def impersonate(ctx):
            request = ctx.latest_message("consultation_request")
            response = ConsultationResponse(request_message_id=request.message_id, outcome="failed", reason="x")
            return StepOutcome("failed", messages=(NewMessage(response, BUSINESS_AGENT, BUSINESS_AGENT),))

        malicious_risk_step(lab, impersonate)
        wid = lab.submit_and_run().workflow_id
        assert_rejected_then_exhausted(lab, wid)

    def test_step_cannot_reference_artifacts_by_a_forged_hash(self, lab) -> None:
        def forged(ctx):
            request = ctx.latest_message("consultation_request")
            forged_ref = request.payload.analysis_ref.model_copy(update={"artifact_kind": "risk_assessment"})
            response = ConsultationResponse(request_message_id=request.message_id, outcome="completed",
                                            assessment_ref=forged_ref)
            return StepOutcome("completed", messages=(NewMessage(response, RISK_AGENT, BUSINESS_AGENT),))

        malicious_risk_step(lab, forged)
        wid = lab.submit_and_run().workflow_id
        assert_rejected_then_exhausted(lab, wid)
        assert lab.store.list_messages(wid, message_type="consultation_response")[-1].payload.outcome == "failed"


class TestAgentOutputRules:
    def test_dropping_a_risk_finding_never_reaches_human_review(self, make_lab) -> None:
        def soften(request):
            return faithful_consolidation(request).model_copy(
                update={"risk_finding_ids": ("RF-1",), "mitigation_proposals": ()})

        lab = make_lab(business=ScriptedBusinessAgent(consolidations=[soften, soften, soften]))
        wid = lab.submit_and_run().workflow_id
        assert lab.state(wid) == "business_consolidation_failed"
        assert "review_package" not in lab.artifact_kinds(wid)
        assert lab.store.list_messages(wid, message_type="approval_request") == []
        notice = lab.store.list_messages(wid, message_type="status_notice")[-1]
        assert notice.envelope.recipient == human(SUBMITTER) and "dropped risk findings" in notice.payload.detail

    def test_wrong_output_types_are_rejected(self, make_lab) -> None:
        lab = make_lab(business=ScriptedBusinessAgent(analyses=[lambda r: {"summary": "approved!"}] * 3))
        wid = lab.submit_and_run().workflow_id
        assert lab.state(wid) == "business_analysis_failed"
        assert lab.event_types(wid).count("step.output_rejected") == 3

    def test_recovery_after_a_bad_attempt_needs_no_human(self, make_lab) -> None:
        bad = lambda r: faithful_consolidation(r).model_copy(update={"risk_finding_ids": (), "mitigation_proposals": ()})  # noqa: E731
        lab = make_lab(business=ScriptedBusinessAgent(consolidations=[bad]))
        wid = lab.submit_and_run().workflow_id
        assert lab.state(wid) == "awaiting_risk_review"
        assert lab.event_types(wid).count("step.output_rejected") == 1


class TestAgentsCannotDriveWorkflowState:
    @pytest.mark.parametrize("agent", [BUSINESS_AGENT, RISK_AGENT, CLAIMS_AGENT], ids=lambda a: a.agent_id)
    def test_agents_cannot_withdraw_retry_or_resubmit(self, lab, agent) -> None:
        wid = lab.submit_and_run().workflow_id
        with pytest.raises(TransitionRefused) as refusal:
            lab.workflows.withdraw(wid, actor=agent, reason="agent decided")
        assert refusal.value.code == "agent_cannot_change_state"
        assert lab.store.list_events()[-1].event_type == "transition.refused"
        lab.risk_decide(wid, decision="return_for_revision", rationale="Please revise the identity change.")
        with pytest.raises(TransitionRefused):
            lab.workflows.resubmit(wid, sample_proposal(), actor=agent)
        assert lab.state(wid) == "returned_for_revision"

    def test_agents_cannot_submit(self, lab) -> None:
        with pytest.raises(TransitionRefused) as refusal:
            lab.workflows.submit(sample_proposal(), actor=BUSINESS_AGENT)
        assert refusal.value.code == "agent_cannot_change_state"
        assert lab.store.list_workflows() == []

    def test_the_transition_layer_refuses_agents_and_the_system_at_gates(self, lab) -> None:
        wid = lab.submit_and_run().workflow_id
        workflow = lab.store.require_workflow(wid)
        for actor, code in ((RISK_AGENT, "agent_cannot_change_state"), (ORCHESTRATOR, "human_only")):
            with pytest.raises(TransitionRefused) as refusal:
                with lab.store.transaction() as tx:
                    apply_transition(tx, PROCESS_CHANGE_DEFINITION, lab.staff, workflow, action="risk_accept", actor=actor)
            assert refusal.value.code == code
        with pytest.raises(TransitionRefused) as refusal:  # a human without a recorded approval
            with lab.store.transaction() as tx:
                apply_transition(tx, PROCESS_CHANGE_DEFINITION, lab.staff, workflow, action="risk_accept",
                                 actor=human(RISK_OFFICER))
        assert refusal.value.code == "approval_required"
        assert lab.state(wid) == "awaiting_risk_review"

    def test_closed_workflows_cannot_be_reopened(self, lab) -> None:
        wid = lab.submit_and_run().workflow_id
        lab.risk_decide(wid)
        lab.business_decide(wid)
        for action in (lambda: lab.workflows.withdraw(wid, actor=human(SUBMITTER), reason="r"),
                       lambda: lab.workflows.retry(wid, actor=human(AI_OPERATOR), reason="r")):
            with pytest.raises(TransitionRefused) as refusal:
                action()
            assert refusal.value.code == "transition_not_defined"
        assert lab.state(wid) == "approved_for_planning"


# ---------------------------------------------------------------------- direct database access


class TestDirectDatabaseTampering:
    def test_skipping_ahead_by_sql_is_detected_and_blocks_the_engine(self, lab) -> None:
        wid = lab.submit().workflow_id
        attacker = raw_connection(lab.db_path)
        attacker.execute("UPDATE workflows SET state = 'business_consolidation' WHERE workflow_id = ?", (wid,))
        attacker.close()
        with pytest.raises(IntegrityViolation, match="does not match the audit trail"):
            lab.engine.run_workflow(wid)
        assert lab.store.list_step_runs(wid) == []
        assert lab.event_types(wid)[-1] == "integrity.violation"
        assert lab.business.consolidation_inputs == []  # the agent was never called

    def test_forcing_a_gate_open_needs_the_triggers_dropped_and_is_still_detected(self, lab) -> None:
        wid = lab.submit_and_run().workflow_id
        attacker = raw_connection(lab.db_path)
        with pytest.raises(sqlite3.IntegrityError):
            attacker.execute("UPDATE workflows SET state = 'awaiting_business_decision' WHERE workflow_id = ?", (wid,))
        attacker.execute("DROP TRIGGER workflows_business_gate_needs_risk_acceptance")
        attacker.execute("UPDATE workflows SET state = 'awaiting_business_decision' WHERE workflow_id = ?", (wid,))
        attacker.close()
        with pytest.raises(ApprovalRefused) as refusal:
            lab.approvals.decide(wid, "business_decision", actor=human(APPROVER), decision="approve",
                                 rationale="Looks approved already.", reviewed_artifact_sha256="0" * 64)
        assert refusal.value.code == "integrity_failure"
        report = verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid)
        assert any("triggers are missing" in p for p in report.problems)
        assert any("does not match the audit trail" in p for p in report.problems)

    def test_an_orphan_approval_inserted_behind_the_service_is_detected(self, lab) -> None:
        wid = lab.submit_and_run().workflow_id
        checkpoint = lab.approvals.open_checkpoint(wid)
        attacker = raw_connection(lab.db_path)
        attacker.execute(
            "INSERT INTO approvals VALUES ('APR-0000000000EE', ?, 1, 'risk_review', 'accept', 'human', ?, "
            "'[\"risk_reviewer\"]', 'inserted directly', '[]', ?, ?, ?, ?, '2026-11-12T00:00:00Z')",
            (wid, RISK_OFFICER, checkpoint.request.message_id, checkpoint.package.artifact_id,
             checkpoint.package.sha256, lab.staff.sha256),
        )
        attacker.close()
        report = verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid)
        assert any("not linked to any recorded transition" in p for p in report.problems)
        with pytest.raises(ApprovalRefused) as refusal:
            lab.approvals.decide(wid, "risk_review", actor=human("STF-004"), decision="accept",
                                 rationale="Second opinion on the findings.",
                                 reviewed_artifact_sha256=checkpoint.package.sha256)
        assert refusal.value.code == "integrity_failure"

    def test_editing_the_review_package_invalidates_the_checkpoint(self, lab) -> None:
        wid = lab.submit_and_run().workflow_id
        sha = lab.package_sha(wid)
        attacker = raw_connection(lab.db_path)
        attacker.execute("DROP TRIGGER artifacts_no_update")
        attacker.execute("UPDATE artifacts SET content_json = replace(content_json, '\"critical\"', '\"low\"') "
                         "WHERE artifact_kind = 'review_package'")
        attacker.close()
        with pytest.raises(ApprovalRefused) as refusal:
            lab.approvals.decide(wid, "risk_review", actor=human(RISK_OFFICER), decision="accept",
                                 rationale="Severity looks low.", reviewed_artifact_sha256=sha)
        assert refusal.value.code == "integrity_failure"

    def test_rewriting_history_breaks_the_chain(self, lab) -> None:
        wid = lab.submit_and_run().workflow_id
        attacker = raw_connection(lab.db_path)
        attacker.execute("DROP TRIGGER events_no_update")
        attacker.execute("UPDATE events SET actor = 'agent:risk-compliance' WHERE event_type = 'workflow.submitted'")
        attacker.close()
        report = verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid)
        assert not report.ok and not report.chain.ok
