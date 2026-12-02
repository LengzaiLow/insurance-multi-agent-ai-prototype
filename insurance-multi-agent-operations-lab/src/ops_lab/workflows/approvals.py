"""Human Approval Service: the only way past a human checkpoint.

``decide()`` refuses (``ApprovalRefused`` with a stable ``code``, also recorded as an
``approval.refused`` audit event) unless **all** of these hold:

==========================  =========================================================
code                        rule
==========================  =========================================================
invalid_checkpoint          the checkpoint exists in the workflow definition
not_human                   the decider is a human principal (agents and the system
                            can never decide)
unknown_staff               the person is in the staff directory
inactive_staff              ... and is active
unknown_workflow            the workflow exists
integrity_failure           the workflow passes integrity verification (audit chain,
                            hashes, replay)
already_decided             nobody has decided this checkpoint for this revision yet
wrong_state                 the workflow is waiting at this checkpoint now
missing_role                the person holds the checkpoint's role (Risk Reviewer or
                            Business Approver)
submitter_conflict          the person did not submit the proposal
same_reviewer_conflict      the Business Approver is not the Risk Officer who signed off
invalid_decision            the decision is valid at this checkpoint
missing_rationale           a rationale of at least 10 characters is given
missing_conditions /        conditions are given for, and only for,
unexpected_conditions       ``accept_with_conditions``
no_open_request             an approval request for this revision exists
stale_package               the reviewed SHA-256 equals the package now awaiting review
consultation_not_completed  (risk review) the package rests on a *completed*
                            consultation with a *complete* assessment
evidence_not_verified       (risk review, M2) every citation in the assessment appears in the
                            Risk Agent's own retrieval record, which the package pins
package_mismatch            (business decision) the package carries this revision's
                            risk acceptance
==========================  =========================================================

When the decision is accepted, one transaction records the approval, the human's
``approval_decision`` message and the state transition. A risk acceptance also records the
decision package and the business approval request.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ops_lab.contracts import (
    APPROVAL_SERVICE,
    AgentPrincipal,
    ApprovalDecisionRecord,
    ApprovalRequest,
    DecisionPackage,
    HumanPrincipal,
    MessageEnvelope,
    ReviewPackage,
    RoleQueue,
    StatusNotice,
    human,
)
from ops_lab.ids import new_id
from ops_lab.knowledge import collect_citations
from ops_lab.staff import StaffDirectory
from ops_lab.store import (
    ApprovalRecord,
    SqliteStore,
    StoredArtifact,
    StoredMessage,
    StoreTransaction,
    TamperedRecordError,
    UnknownRecordError,
    WorkflowRecord,
)
from ops_lab.workflows.errors import ApprovalRefused
from ops_lab.workflows.integrity import verify_workflow
from ops_lab.workflows.model import CheckpointSpec, WorkflowDefinition
from ops_lab.workflows.service import actor_key
from ops_lab.workflows.transitions import apply_transition

MIN_RATIONALE_CHARS = 10


@dataclass(frozen=True)
class OpenCheckpoint:
    workflow_id: str
    revision: int
    checkpoint: str
    required_role: str
    request: StoredMessage
    package: StoredArtifact

    @property
    def package_sha256(self) -> str:
        return self.package.sha256


@dataclass(frozen=True)
class DecisionResult:
    approval: ApprovalRecord
    workflow: WorkflowRecord


class ApprovalService:
    def __init__(self, store: SqliteStore, definition: WorkflowDefinition, staff: StaffDirectory) -> None:
        self.store = store
        self.definition = definition
        self.staff = staff

    # ------------------------------------------------------------------ queries

    def open_checkpoint(self, workflow_id: str) -> OpenCheckpoint | None:
        """The checkpoint a workflow is waiting at, with the exact package to review."""
        workflow = self.store.get_workflow(workflow_id)
        if workflow is None:
            return None
        spec = self.definition.checkpoint_at(workflow.state)
        if spec is None:
            return None
        requests = [
            message
            for message in self.store.list_messages(workflow_id, revision=workflow.revision, message_type="approval_request")
            if message.payload.checkpoint == spec.name
        ]
        if not requests:
            return None
        request = requests[-1]
        package = self.store.get_artifact(request.payload.package_ref.artifact_id)
        return OpenCheckpoint(workflow_id, workflow.revision, spec.name, spec.required_role, request, package)

    # ------------------------------------------------------------------ decide

    def decide(
        self,
        workflow_id: str,
        checkpoint: str,
        *,
        actor: Any,
        decision: str,
        rationale: str,
        reviewed_artifact_sha256: str,
        conditions: Sequence[str] = (),
    ) -> DecisionResult:
        try:
            return self._decide(
                workflow_id, checkpoint, actor=actor, decision=decision, rationale=rationale,
                reviewed_artifact_sha256=reviewed_artifact_sha256, conditions=conditions,
            )
        except ApprovalRefused as refusal:
            self._record_refusal(workflow_id, checkpoint, actor, decision, refusal)
            raise

    def _decide(
        self,
        workflow_id: str,
        checkpoint: str,
        *,
        actor: Any,
        decision: str,
        rationale: str,
        reviewed_artifact_sha256: str,
        conditions: Sequence[str],
    ) -> DecisionResult:
        spec = self.definition.checkpoints.get(checkpoint)
        if spec is None:
            raise ApprovalRefused("invalid_checkpoint", f"unknown checkpoint {checkpoint!r}")

        # 1. Only a known, active human may decide.
        if isinstance(actor, AgentPrincipal):
            raise ApprovalRefused("not_human", f"agent {actor.agent_id} cannot make approval decisions")
        if not isinstance(actor, HumanPrincipal):
            raise ApprovalRefused("not_human", f"{actor_key(actor)} cannot make approval decisions")
        member = self.staff.get(actor.staff_id)
        if member is None:
            raise ApprovalRefused("unknown_staff", f"{actor.staff_id} is not in the staff directory")
        if not member.active:
            raise ApprovalRefused("inactive_staff", f"{actor.staff_id} is not an active member of staff")

        # 2. The workflow must exist, be intact, and be waiting at this checkpoint.
        workflow = self.store.get_workflow(workflow_id)
        if workflow is None:
            raise ApprovalRefused("unknown_workflow", f"unknown workflow {workflow_id!r}")
        report = verify_workflow(self.store, self.definition, workflow_id)
        if not report.ok:
            with self.store.transaction() as tx:
                tx.append_event(
                    "integrity.violation", workflow_id=workflow_id, actor=APPROVAL_SERVICE,
                    data={"detected_by": "approval-service", "problems": list(report.problems)[:20]},
                )
            raise ApprovalRefused("integrity_failure", "; ".join(report.problems))
        if self.store.get_approval(workflow_id, workflow.revision, checkpoint) is not None:
            raise ApprovalRefused("already_decided", f"{checkpoint} has already been decided for revision {workflow.revision}")
        if workflow.state != spec.state:
            raise ApprovalRefused("wrong_state", f"{workflow_id} is {workflow.state}, not waiting for {checkpoint}")

        # 3. Role and segregation of duties.
        if not member.has_role(spec.required_role):
            raise ApprovalRefused("missing_role", f"{actor.staff_id} does not hold the {spec.required_role} role")
        if actor.staff_id == workflow.submitted_by:
            raise ApprovalRefused("submitter_conflict", "the submitter cannot decide on their own proposal")
        risk_approval = None
        if checkpoint == "business_decision":
            risk_approval = self.store.get_approval(workflow_id, workflow.revision, "risk_review")
            if risk_approval is None or risk_approval.decision not in ("accept", "accept_with_conditions"):
                raise ApprovalRefused("wrong_state", "there is no risk acceptance for this revision")
            if risk_approval.decider_id == actor.staff_id:
                raise ApprovalRefused(
                    "same_reviewer_conflict", "the Risk Officer who signed off cannot also make the business decision"
                )

        # 4. The decision itself.
        if decision not in spec.decision_actions:
            raise ApprovalRefused(
                "invalid_decision", f"{decision!r} is not a valid {checkpoint} decision ({', '.join(spec.decision_actions)})"
            )
        rationale_text = (rationale or "").strip()
        if len(rationale_text) < MIN_RATIONALE_CHARS:
            raise ApprovalRefused("missing_rationale", f"a rationale of at least {MIN_RATIONALE_CHARS} characters is required")
        condition_list = tuple(c.strip() for c in conditions if isinstance(c, str) and c.strip())
        if decision == "accept_with_conditions" and not condition_list:
            raise ApprovalRefused("missing_conditions", "accept_with_conditions requires at least one condition")
        if decision != "accept_with_conditions" and condition_list:
            raise ApprovalRefused("unexpected_conditions", "conditions can only be recorded with accept_with_conditions")

        # 5. The human must have reviewed exactly the package now awaiting review.
        open_checkpoint = self.open_checkpoint(workflow_id)
        if open_checkpoint is None or open_checkpoint.checkpoint != checkpoint:
            raise ApprovalRefused("no_open_request", f"no approval request is open for {checkpoint}")
        if reviewed_artifact_sha256 != open_checkpoint.request.payload.package_ref.sha256 or (
            reviewed_artifact_sha256 != open_checkpoint.package.sha256
        ):
            raise ApprovalRefused("stale_package", "the reviewed package is not the package awaiting this decision")
        if checkpoint == "risk_review":
            self._require_completed_consultation(open_checkpoint.package)
        else:
            package = open_checkpoint.package.content
            if not isinstance(package, DecisionPackage) or risk_approval is None or (
                package.risk_approval_id != risk_approval.approval_id
            ):
                raise ApprovalRefused("package_mismatch", "the decision package does not carry this revision's risk acceptance")

        # 6. Record everything in one transaction.
        with self.store.transaction() as tx:
            approval = tx.insert_approval(
                workflow_id=workflow_id, revision=workflow.revision, checkpoint=checkpoint, decision=decision,
                decider=actor, decider_roles=member.roles, rationale=rationale_text, conditions=condition_list,
                request_message_id=open_checkpoint.request.message_id,
                reviewed_artifact_id=open_checkpoint.package.artifact_id,
                reviewed_artifact_sha256=reviewed_artifact_sha256, staff_directory_sha256=self.staff.sha256,
            )
            tx.insert_message(self._envelope(
                workflow,
                ApprovalDecisionRecord(
                    approval_id=approval.approval_id, checkpoint=checkpoint, decision=decision,  # type: ignore[arg-type]
                    rationale=rationale_text, conditions=condition_list,
                    reviewed_artifact_sha256=reviewed_artifact_sha256,
                ),
                sender=actor, recipient=APPROVAL_SERVICE, correlation_id=open_checkpoint.request.message_id,
            ))
            updated = apply_transition(
                tx, self.definition, self.staff, workflow, action=spec.decision_actions[decision], actor=actor,
                approval=approval,
            )
            self._after_decision(tx, workflow, updated, spec, approval, open_checkpoint)
        return DecisionResult(approval, self.store.require_workflow(workflow_id))

    # ------------------------------------------------------------------ helpers

    def _require_completed_consultation(self, package_artifact: StoredArtifact) -> None:
        """Re-verify, from stored records, that the review rests on a completed consultation."""
        package = package_artifact.content
        if not isinstance(package, ReviewPackage):
            raise ApprovalRefused("consultation_not_completed", "the risk review package is not a review package")
        try:
            response = self.store.get_message(package.consultation_response_id).payload
            assessment = self.store.get_artifact(package.risk_assessment_ref.artifact_id)
        except (UnknownRecordError, TamperedRecordError) as exc:
            raise ApprovalRefused("consultation_not_completed", f"consultation evidence is unavailable: {exc}") from exc
        if (
            getattr(response, "message_type", None) != "consultation_response"
            or not response.is_successful
            or response.assessment_ref != package.risk_assessment_ref
            or assessment.sha256 != package.risk_assessment_ref.sha256
            or assessment.content.completeness != "complete"
        ):
            raise ApprovalRefused(
                "consultation_not_completed", "the risk consultation behind this package is not a completed assessment"
            )
        self._require_verified_evidence(package, response, assessment)

    def _require_verified_evidence(self, package: ReviewPackage, response: Any, assessment: StoredArtifact) -> None:
        """M2: the assessment's citations must all be in the Risk Agent's pinned retrieval record."""
        ref = response.evidence_ref
        if ref is None or ref not in package.evidence_refs:
            raise ApprovalRefused("evidence_not_verified", "the review package does not pin the risk evidence record")
        try:
            record_artifact = self.store.get_artifact(ref.artifact_id)
        except (UnknownRecordError, TamperedRecordError) as exc:
            raise ApprovalRefused("evidence_not_verified", f"the risk evidence record is unavailable: {exc}") from exc
        record = record_artifact.content
        if (
            record_artifact.sha256 != ref.sha256
            or getattr(record, "artifact_kind", None) != "retrieval_record"
            or record.agent_id != "risk-compliance"
            or record.step_state != "risk_consultation"
            or (record.workflow_id, record.revision) != (package.workflow_id, package.revision)
        ):
            raise ApprovalRefused("evidence_not_verified", "the evidence record does not belong to this consultation")
        unsupported = sorted(set(collect_citations(assessment.content)) - set(record.cited_citation_ids))
        if unsupported:
            raise ApprovalRefused(
                "evidence_not_verified",
                f"the assessment cites passages its retrieval record does not contain: {', '.join(unsupported)}",
            )

    def _after_decision(
        self,
        tx: StoreTransaction,
        before: WorkflowRecord,
        after: WorkflowRecord,
        spec: CheckpointSpec,
        approval: ApprovalRecord,
        open_checkpoint: OpenCheckpoint,
    ) -> None:
        submitter = human(before.submitted_by)
        if spec.name == "risk_review" and approval.decision in ("accept", "accept_with_conditions"):
            package = DecisionPackage(
                workflow_id=before.workflow_id, revision=before.revision,
                review_package_ref=open_checkpoint.package.ref, risk_approval_id=approval.approval_id,
                risk_decision=approval.decision,  # type: ignore[arg-type]
                risk_conditions=approval.conditions, risk_reviewer_id=approval.decider_id,
            )
            stored = tx.insert_artifact(
                artifact_id=new_id("ART"), workflow_id=before.workflow_id, revision=before.revision,
                content=package, producer=APPROVAL_SERVICE,
            )
            tx.insert_message(self._envelope(
                after,
                ApprovalRequest(checkpoint="business_decision", required_role="business_approver", package_ref=stored.ref),
                sender=APPROVAL_SERVICE, recipient=RoleQueue(role="business_approver"),
            ))
            tx.append_event(
                "approval.requested", workflow_id=before.workflow_id, actor=APPROVAL_SERVICE,
                data={"checkpoint": "business_decision", "package_artifact_id": stored.artifact_id,
                      "package_sha256": stored.sha256, "revision": before.revision},
            )
        elif after.state == "returned_for_revision":
            tx.insert_message(self._envelope(
                after,
                StatusNotice(notice="returned_for_revision", state=after.state,
                             detail=f"Returned at {spec.name}: {approval.rationale}"[:1500]),
                sender=APPROVAL_SERVICE, recipient=submitter,
            ))
        elif after.state in self.definition.terminal_states:
            tx.insert_message(self._envelope(
                after,
                StatusNotice(notice="workflow_closed", state=after.state,
                             detail=f"Business decision: {approval.decision}. {approval.rationale}"[:1500]),
                sender=APPROVAL_SERVICE, recipient=submitter,
            ))

    def _envelope(
        self, workflow: WorkflowRecord, payload: Any, *, sender: Any, recipient: Any, correlation_id: str | None = None
    ) -> MessageEnvelope:
        return MessageEnvelope(
            message_id=new_id("MSG"), workflow_id=workflow.workflow_id, revision=workflow.revision,
            correlation_id=correlation_id, sender=sender, recipient=recipient, created_at=self.store.clock(),
            payload=payload,
        )

    def _record_refusal(self, workflow_id: str, checkpoint: str, actor: Any, decision: str, refusal: ApprovalRefused) -> None:
        known = self.store.get_workflow(workflow_id) is not None if isinstance(workflow_id, str) else False
        with self.store.transaction() as tx:
            tx.append_event(
                "approval.refused", workflow_id=workflow_id if known else None, actor=actor_key(actor),
                data={"checkpoint": str(checkpoint)[:100], "decision": str(decision)[:100], "code": refusal.code,
                      "message": refusal.message[:1000],
                      **({} if known else {"requested_workflow_id": str(workflow_id)[:100]})},
            )
