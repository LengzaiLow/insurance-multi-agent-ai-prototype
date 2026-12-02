"""Apply an authorised state transition inside a store transaction.

This is the **only** code that changes ``workflows.state``. The runner, the workflow
service and the approval service all go through it, so every change is authorised by
``authorise_transition`` and recorded as a ``state.changed`` audit event in the same
transaction.
"""

from __future__ import annotations

from typing import Any

from ops_lab.staff import StaffDirectory
from ops_lab.store import StoreTransaction, WorkflowRecord
from ops_lab.workflows.model import WorkflowDefinition, authorise_transition


def apply_transition(
    tx: StoreTransaction,
    definition: WorkflowDefinition,
    staff: StaffDirectory,
    workflow: WorkflowRecord,
    *,
    action: str,
    actor: Any,
    approval: Any | None = None,
    new_revision: int | None = None,
    bump_retry_epoch: bool = False,
) -> WorkflowRecord:
    transition = authorise_transition(
        definition, source=workflow.state, action=action, actor=actor, staff=staff,
        submitted_by=workflow.submitted_by, approval=approval, revision=workflow.revision,
    )
    updated = tx.update_workflow(
        workflow,
        state=str(transition.target),
        revision=new_revision,
        retry_epoch=workflow.retry_epoch + 1 if bump_retry_epoch else None,
    )
    tx.append_event(
        "state.changed", workflow_id=workflow.workflow_id, actor=actor,
        data={
            "from": str(workflow.state), "to": str(transition.target), "action": action,
            "revision": updated.revision, "approval_id": getattr(approval, "approval_id", None),
        },
    )
    return updated


def create_workflow(
    tx: StoreTransaction, definition: WorkflowDefinition, staff: StaffDirectory, *, actor: Any, submitted_by: str
) -> WorkflowRecord:
    transition = authorise_transition(
        definition, source=None, action="submit", actor=actor, staff=staff, submitted_by=submitted_by
    )
    workflow = tx.insert_workflow(
        workflow_type=definition.workflow_type, state=str(transition.target), submitted_by=submitted_by
    )
    tx.append_event(
        "state.changed", workflow_id=workflow.workflow_id, actor=actor,
        data={"from": None, "to": str(transition.target), "action": "submit", "revision": 1, "approval_id": None},
    )
    return workflow
