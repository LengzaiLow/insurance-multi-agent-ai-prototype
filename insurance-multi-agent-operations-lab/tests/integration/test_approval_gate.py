"""Every refusal rule of the Human Approval Service, plus the database backstop behind it."""

from __future__ import annotations

import pytest
from fakes import (
    AI_OPERATOR,
    APPROVER,
    INACTIVE_RISK,
    MANAGER_APPROVER,
    RISK_OFFICER,
    SUBMITTER,
)

from ops_lab.contracts import (
    APPROVAL_SERVICE,
    BUSINESS_AGENT,
    CLAIMS_AGENT,
    ORCHESTRATOR,
    RISK_AGENT,
    WORKFLOW_SERVICE,
    human,
)
from ops_lab.store import ConstraintViolation
from ops_lab.workflows import ApprovalRefused

pytestmark = pytest.mark.integration

RATIONALE = "Reviewed the package and the evidence."


def attempt(lab, wid, checkpoint="risk_review", *, actor=None, decision="accept", rationale=RATIONALE,
            sha=None, conditions=()):
    return lab.approvals.decide(
        wid, checkpoint, actor=actor if actor is not None else human(RISK_OFFICER), decision=decision,
        rationale=rationale, reviewed_artifact_sha256=sha if sha is not None else lab.package_sha(wid),
        conditions=conditions,
    )


def refused(lab, wid, code, **kwargs):
    state_before = lab.state(wid) if wid.startswith("WF-") and lab.store.get_workflow(wid) else None
    approvals_before = len(lab.store.list_approvals(wid)) if state_before else 0
    with pytest.raises(ApprovalRefused) as refusal:
        attempt(lab, wid, **kwargs)
    assert refusal.value.code == code, refusal.value
    if state_before:
        assert lab.state(wid) == state_before
        assert len(lab.store.list_approvals(wid)) == approvals_before
    last = lab.store.list_events()[-1]
    assert last.event_type == "approval.refused" and last.data["code"] == code
    return refusal.value


@pytest.fixture
def at_risk_review(lab):
    return lab.submit_and_run().workflow_id


@pytest.fixture
def at_business_decision(lab):
    wid = lab.submit_and_run().workflow_id
    lab.risk_decide(wid)
    return wid


class TestOnlyKnownActiveHumansDecide:
    @pytest.mark.parametrize("agent", [BUSINESS_AGENT, RISK_AGENT, CLAIMS_AGENT], ids=lambda a: a.agent_id)
    def test_agents_cannot_approve_risk(self, lab, at_risk_review, agent) -> None:
        refused(lab, at_risk_review, "not_human", actor=agent)
        assert lab.store.list_events()[-1].actor == f"agent:{agent.agent_id}"

    @pytest.mark.parametrize("agent", [BUSINESS_AGENT, RISK_AGENT, CLAIMS_AGENT], ids=lambda a: a.agent_id)
    def test_agents_cannot_make_the_business_decision(self, lab, at_business_decision, agent) -> None:
        refused(lab, at_business_decision, "not_human", checkpoint="business_decision", actor=agent, decision="approve")

    @pytest.mark.parametrize("system", [ORCHESTRATOR, APPROVAL_SERVICE, WORKFLOW_SERVICE], ids=lambda s: s.component)
    def test_system_components_cannot_decide(self, lab, at_risk_review, system) -> None:
        refused(lab, at_risk_review, "not_human", actor=system)

    def test_a_bare_staff_id_string_is_not_an_identity(self, lab, at_risk_review) -> None:
        refused(lab, at_risk_review, "not_human", actor=RISK_OFFICER)

    def test_unknown_staff(self, lab, at_risk_review) -> None:
        refused(lab, at_risk_review, "unknown_staff", actor=human("STF-999"))

    def test_inactive_staff(self, lab, at_risk_review) -> None:
        refused(lab, at_risk_review, "inactive_staff", actor=human(INACTIVE_RISK))


class TestRolesAndSegregationOfDuties:
    @pytest.mark.parametrize("staff_id", [APPROVER, AI_OPERATOR, SUBMITTER])
    def test_risk_review_needs_the_risk_reviewer_role(self, lab, at_risk_review, staff_id) -> None:
        refused(lab, at_risk_review, "missing_role", actor=human(staff_id))

    @pytest.mark.parametrize("staff_id", [RISK_OFFICER, AI_OPERATOR])
    def test_business_decision_needs_the_business_approver_role(self, lab, at_business_decision, staff_id) -> None:
        refused(lab, at_business_decision, "missing_role", checkpoint="business_decision", actor=human(staff_id),
                decision="approve")

    def test_submitter_cannot_approve_their_own_proposal(self, lab) -> None:
        wid = lab.submit_and_run(by=MANAGER_APPROVER).workflow_id  # holds business_approver too
        lab.risk_decide(wid)
        refused(lab, wid, "submitter_conflict", checkpoint="business_decision", actor=human(MANAGER_APPROVER),
                decision="approve")
        assert lab.business_decide(wid, by=APPROVER).workflow.state == "approved_for_planning"


class TestCheckpointOrderAndState:
    def test_business_decision_cannot_come_first(self, lab, at_risk_review) -> None:
        risk_package = lab.package_sha(at_risk_review)  # the only package that exists yet
        refused(lab, at_risk_review, "wrong_state", checkpoint="business_decision", actor=human(APPROVER),
                decision="approve", sha=risk_package)

    def test_no_decision_before_the_workflow_reaches_a_gate(self, lab) -> None:
        wid = lab.submit().workflow_id  # not run yet: business_analysis
        refused(lab, wid, "wrong_state", sha="0" * 64)

    def test_a_checkpoint_is_decided_once(self, lab, at_risk_review) -> None:
        sha = lab.package_sha(at_risk_review)
        attempt(lab, at_risk_review, sha=sha)
        refused(lab, at_risk_review, "already_decided", sha=sha, decision="return_for_revision")

    def test_closed_workflows_take_no_decisions(self, lab, at_business_decision) -> None:
        sha = lab.package_sha(at_business_decision)
        lab.business_decide(at_business_decision)
        refused(lab, at_business_decision, "already_decided", checkpoint="business_decision",
                actor=human(APPROVER), decision="reject", sha=sha)

    def test_unknown_workflow_and_checkpoint(self, lab, at_risk_review) -> None:
        with pytest.raises(ApprovalRefused) as refusal:
            attempt(lab, "WF-9999", sha="0" * 64)
        assert refusal.value.code == "unknown_workflow"
        assert lab.store.list_events()[-1].data["requested_workflow_id"] == "WF-9999"
        refused(lab, at_risk_review, "invalid_checkpoint", checkpoint="final_signoff")


class TestDecisionContent:
    @pytest.mark.parametrize("decision", ["approve", "waive_control", "accept_risk", "implement"])
    def test_risk_decision_vocabulary(self, lab, at_risk_review, decision) -> None:
        refused(lab, at_risk_review, "invalid_decision", decision=decision)

    @pytest.mark.parametrize("decision", ["accept", "accept_with_conditions", "implement"])
    def test_business_decision_vocabulary(self, lab, at_business_decision, decision) -> None:
        refused(lab, at_business_decision, "invalid_decision", checkpoint="business_decision",
                actor=human(APPROVER), decision=decision)

    @pytest.mark.parametrize("rationale", ["", "   ", "ok", "fine."])
    def test_rationale_is_required(self, lab, at_risk_review, rationale) -> None:
        refused(lab, at_risk_review, "missing_rationale", rationale=rationale)

    def test_conditions_are_required_with_accept_with_conditions(self, lab, at_risk_review) -> None:
        refused(lab, at_risk_review, "missing_conditions", decision="accept_with_conditions", conditions=["  "])

    def test_conditions_are_refused_with_plain_accept(self, lab, at_risk_review) -> None:
        refused(lab, at_risk_review, "unexpected_conditions", conditions=["Do X first"])


class TestTheHumanApprovesExactlyWhatTheySaw:
    def test_wrong_hash(self, lab, at_risk_review) -> None:
        refused(lab, at_risk_review, "stale_package", sha="f" * 64)

    def test_hash_of_another_artifact(self, lab, at_risk_review) -> None:
        analysis = lab.store.list_artifacts(at_risk_review, kind="business_analysis")[0]
        refused(lab, at_risk_review, "stale_package", sha=analysis.sha256)

    def test_business_approver_must_review_the_decision_package_not_the_risk_package(self, lab, at_risk_review) -> None:
        risk_package = lab.package_sha(at_risk_review)
        lab.risk_decide(at_risk_review)
        refused(lab, at_risk_review, "stale_package", checkpoint="business_decision", actor=human(APPROVER),
                decision="approve", sha=risk_package)


class TestDatabaseBackstop:
    """Even code that bypasses ApprovalService entirely is stopped by the database."""

    def _insert(self, lab, wid, *, checkpoint="risk_review", decision="accept", decider=None):
        open_checkpoint = lab.approvals.open_checkpoint(wid)
        with lab.store.transaction() as tx:
            tx.insert_approval(
                workflow_id=wid, revision=1, checkpoint=checkpoint, decision=decision,
                decider=decider or human(RISK_OFFICER), decider_roles=("risk_reviewer",), rationale=RATIONALE,
                conditions=(), request_message_id=open_checkpoint.request.message_id,
                reviewed_artifact_id=open_checkpoint.package.artifact_id,
                reviewed_artifact_sha256=open_checkpoint.package.sha256, staff_directory_sha256=lab.staff.sha256,
            )

    def test_agent_decider_is_rejected_by_the_schema(self, lab, at_risk_review) -> None:
        with pytest.raises(ConstraintViolation, match="CHECK"):
            self._insert(lab, at_risk_review, decider=RISK_AGENT)

    def test_submitter_decider_is_rejected_by_a_trigger(self, lab, at_risk_review) -> None:
        with pytest.raises(ConstraintViolation, match="segregation of duties"):
            self._insert(lab, at_risk_review, decider=human(SUBMITTER))

    def test_business_decision_without_risk_acceptance_is_rejected(self, lab, at_risk_review) -> None:
        with pytest.raises(ConstraintViolation):
            self._insert(lab, at_risk_review, checkpoint="business_decision", decision="approve",
                         decider=human(APPROVER))

    def test_decision_outside_the_checkpoint_vocabulary_is_rejected(self, lab, at_risk_review) -> None:
        with pytest.raises(ConstraintViolation, match="CHECK"):
            self._insert(lab, at_risk_review, decision="approve")
