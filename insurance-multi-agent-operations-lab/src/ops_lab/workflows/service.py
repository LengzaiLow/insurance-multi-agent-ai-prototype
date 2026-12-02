"""Human workflow actions other than approvals: submit, resubmit, withdraw, retry.

Each action is authorised by the workflow definition (role, submitter-only, human-only)
through ``apply_transition``. A refused action raises ``TransitionRefused`` *and* is
recorded as a ``transition.refused`` audit event, so attempted bypasses leave a trace.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from ops_lab.contracts import ProcessChangeProposal, principal_key
from ops_lab.ids import new_id
from ops_lab.staff import StaffDirectory
from ops_lab.store import SqliteStore, StoreTransaction, WorkflowRecord
from ops_lab.workflows.errors import IntegrityViolation, TransitionRefused
from ops_lab.workflows.integrity import verify_workflow
from ops_lab.workflows.model import WorkflowDefinition, authorise_transition
from ops_lab.workflows.transitions import apply_transition, create_workflow


def actor_key(actor: object) -> str:
    try:
        return principal_key(actor)  # type: ignore[arg-type]
    except TypeError:
        return f"invalid:{type(actor).__name__}"


class WorkflowService:
    def __init__(self, store: SqliteStore, definition: WorkflowDefinition, staff: StaffDirectory) -> None:
        self.store = store
        self.definition = definition
        self.staff = staff

    # ------------------------------------------------------------------ actions

    def submit(self, proposal: ProcessChangeProposal, *, actor: Any) -> WorkflowRecord:
        if not isinstance(proposal, ProcessChangeProposal):
            raise TypeError("submit() needs a ProcessChangeProposal")
        try:
            authorise_transition(
                self.definition, source=None, action="submit", actor=actor, staff=self.staff,
                submitted_by=proposal.submitted_by,
            )
        except TransitionRefused as refusal:
            self._record_refusal(None, "submit", actor, refusal)
            raise
        with self.store.transaction() as tx:
            workflow = create_workflow(tx, self.definition, self.staff, actor=actor, submitted_by=proposal.submitted_by)
            tx.append_event(
                "workflow.submitted", workflow_id=workflow.workflow_id, actor=actor,
                data={"workflow_type": self.definition.workflow_type, "title": proposal.title},
            )
            tx.insert_artifact(
                artifact_id=new_id("ART"), workflow_id=workflow.workflow_id, revision=1, content=proposal, producer=actor
            )
        return self.store.require_workflow(workflow.workflow_id)

    def resubmit(self, workflow_id: str, proposal: ProcessChangeProposal, *, actor: Any) -> WorkflowRecord:
        if not isinstance(proposal, ProcessChangeProposal):
            raise TypeError("resubmit() needs a ProcessChangeProposal")

        def change(tx: StoreTransaction, workflow: WorkflowRecord) -> WorkflowRecord:
            if proposal.submitted_by != workflow.submitted_by:
                raise TransitionRefused("submitter_mismatch", "a revised proposal must name the original submitter")
            updated = apply_transition(
                tx, self.definition, self.staff, workflow, action="resubmit", actor=actor,
                new_revision=workflow.revision + 1,
            )
            tx.insert_artifact(
                artifact_id=new_id("ART"), workflow_id=workflow_id, revision=updated.revision, content=proposal,
                producer=actor,
            )
            tx.append_event(
                "workflow.resubmitted", workflow_id=workflow_id, actor=actor,
                data={"revision": updated.revision, "title": proposal.title},
            )
            return updated

        return self._guarded(workflow_id, "resubmit", actor, change)

    def withdraw(self, workflow_id: str, *, actor: Any, reason: str) -> WorkflowRecord:
        def change(tx: StoreTransaction, workflow: WorkflowRecord) -> WorkflowRecord:
            updated = apply_transition(tx, self.definition, self.staff, workflow, action="withdraw", actor=actor)
            tx.append_event(
                "workflow.withdrawn", workflow_id=workflow_id, actor=actor,
                data={"from": workflow.state, "reason": reason[:1000]},
            )
            return updated

        return self._guarded(workflow_id, "withdraw", actor, change)

    def retry(self, workflow_id: str, *, actor: Any, reason: str) -> WorkflowRecord:
        """A human asks for a failed step to be tried again (attempt counter restarts)."""

        def change(tx: StoreTransaction, workflow: WorkflowRecord) -> WorkflowRecord:
            updated = apply_transition(
                tx, self.definition, self.staff, workflow, action="retry", actor=actor, bump_retry_epoch=True
            )
            tx.append_event(
                "retry.requested", workflow_id=workflow_id, actor=actor,
                data={"from": workflow.state, "to": updated.state, "reason": reason[:1000],
                      "retry_epoch": updated.retry_epoch},
            )
            return updated

        return self._guarded(workflow_id, "retry", actor, change)

    # ------------------------------------------------------------------ helpers

    def _guarded(
        self,
        workflow_id: str,
        action: str,
        actor: Any,
        change: Callable[[StoreTransaction, WorkflowRecord], WorkflowRecord],
    ) -> WorkflowRecord:
        workflow = self.store.get_workflow(workflow_id)
        if workflow is None:
            refusal = TransitionRefused("unknown_workflow", f"unknown workflow {workflow_id!r}")
            self._record_refusal(None, action, actor, refusal)
            raise refusal
        report = verify_workflow(self.store, self.definition, workflow_id)
        if not report.ok:
            with self.store.transaction() as tx:
                tx.append_event(
                    "integrity.violation", workflow_id=workflow_id, actor="system:workflow-service",
                    data={"detected_by": "workflow-service", "problems": list(report.problems)[:20]},
                )
            raise IntegrityViolation(workflow_id, list(report.problems))
        try:
            with self.store.transaction() as tx:
                change(tx, workflow)
        except TransitionRefused as refusal:
            self._record_refusal(workflow_id, action, actor, refusal)
            raise
        return self.store.require_workflow(workflow_id)

    def _record_refusal(self, workflow_id: str | None, action: str, actor: Any, refusal: TransitionRefused) -> None:
        with self.store.transaction() as tx:
            tx.append_event(
                "transition.refused", workflow_id=workflow_id, actor=actor_key(actor),
                data={"action": action, "code": refusal.code, "message": refusal.message[:1000]},
            )
