"""Workflow integrity verification: replay the audit trail and compare it with stored state.

The engine and the approval service call ``verify_workflow`` before acting, and refuse to
act on a workflow that fails. The checks:

1. the global event hash chain is intact (no edited, deleted or reordered events);
2. every governance trigger is still installed;
3. every artifact and message still matches its stored hash and still validates (including
   message routing rules);
4. **replay**: starting from nothing, each ``state.changed`` event is a defined
   transition, from the previous replayed state, taken by a permitted kind of actor, and
   the final replayed state and revision equal the stored ones. A direct
   ``UPDATE workflows SET state = ...`` is therefore detected;
5. every gate transition is backed by a recorded human approval for the same
   checkpoint, decision, revision and person, and every approval is linked to exactly one
   transition (no orphan approvals inserted behind the service's back);
6. segregation of duties holds on the recorded approvals, and each approval's reviewed
   hash matches the stored package.
"""

from __future__ import annotations

from dataclasses import dataclass

from ops_lab.store import ChainReport, SqliteStore, TamperedRecordError
from ops_lab.store.schema import EXPECTED_TRIGGERS
from ops_lab.workflows.model import WorkflowDefinition


@dataclass(frozen=True)
class IntegrityReport:
    workflow_id: str
    ok: bool
    problems: tuple[str, ...]
    chain: ChainReport | None = None


def verify_workflow(
    store: SqliteStore, definition: WorkflowDefinition, workflow_id: str, *, check_chain: bool = True
) -> IntegrityReport:
    problems: list[str] = []
    workflow = store.get_workflow(workflow_id)
    if workflow is None:
        return IntegrityReport(workflow_id, False, ("unknown workflow",))

    chain = None
    if check_chain:
        chain = store.verify_chain()
        if not chain.ok:
            problems.append(f"audit chain: {chain.problem}")

    missing_triggers = EXPECTED_TRIGGERS - store.trigger_names()
    if missing_triggers:
        problems.append(f"governance triggers are missing: {', '.join(sorted(missing_triggers))}")

    artifact_hashes: dict[str, str] = {}
    try:
        for artifact in store.list_artifacts(workflow_id):
            artifact_hashes[artifact.artifact_id] = artifact.sha256
    except TamperedRecordError as exc:
        problems.append(str(exc))
    try:
        store.list_messages(workflow_id)
    except TamperedRecordError as exc:
        problems.append(str(exc))

    approvals = store.list_approvals(workflow_id)
    approvals_by_id = {approval.approval_id: approval for approval in approvals}
    linked: set[str] = set()

    state: str | None = None
    revision: int | None = None
    for event in store.list_events(workflow_id):
        if event.event_type != "state.changed":
            continue
        data = event.data
        source, target, action, new_revision = data.get("from"), data.get("to"), data.get("action"), data.get("revision")
        where = f"event {event.seq} ({source} -> {target})"
        if source != state:
            problems.append(f"{where}: starts from {source!r} but the replayed state is {state!r}")
        transition = definition.find(source, str(action))
        if transition is None or transition.target != target:
            problems.append(f"{where}: {action!r} is not a defined transition")
        else:
            if transition.actor == "system" and event.actor != f"system:{transition.system_component}":
                problems.append(f"{where}: taken by {event.actor}, but only system:{transition.system_component} may")
            if transition.actor == "human" and not event.actor.startswith("human:"):
                problems.append(f"{where}: taken by {event.actor}, but only a human may")
            if transition.submitter_only and event.actor != f"human:{workflow.submitted_by}":
                problems.append(f"{where}: taken by {event.actor}, but only the submitter may")
            if transition.checkpoint is not None:
                approval = approvals_by_id.get(str(data.get("approval_id")))
                if approval is None:
                    problems.append(f"{where}: gate transition without a recorded human approval")
                else:
                    linked.add(approval.approval_id)
                    spec = definition.checkpoints[transition.checkpoint]
                    if (
                        approval.checkpoint != transition.checkpoint
                        or spec.decision_actions.get(approval.decision) != action
                        or approval.revision != new_revision
                        or event.actor != f"human:{approval.decider_id}"
                    ):
                        problems.append(f"{where}: approval {approval.approval_id} does not authorise this transition")
        if state is None:
            expected_revision = 1
        elif action == "resubmit":
            expected_revision = (revision or 0) + 1
        else:
            expected_revision = revision
        if new_revision != expected_revision:
            problems.append(f"{where}: revision {new_revision} where {expected_revision} was expected")
        state, revision = target, new_revision

    if state is None:
        problems.append("no state transitions are recorded")
    if state != workflow.state:
        problems.append(f"stored state {workflow.state!r} does not match the audit trail ({state!r})")
    if revision != workflow.revision:
        problems.append(f"stored revision {workflow.revision} does not match the audit trail ({revision})")

    risk_deciders: dict[int, str] = {}
    for approval in approvals:
        if approval.checkpoint == "risk_review" and approval.decision in ("accept", "accept_with_conditions"):
            risk_deciders[approval.revision] = approval.decider_id
    for approval in approvals:
        if approval.approval_id not in linked:
            problems.append(f"approval {approval.approval_id} is not linked to any recorded transition")
        if approval.decider_id == workflow.submitted_by:
            problems.append(f"approval {approval.approval_id} was made by the submitter")
        if approval.checkpoint == "business_decision" and risk_deciders.get(approval.revision) in (
            None, approval.decider_id
        ):
            problems.append(f"approval {approval.approval_id} lacks an independent risk acceptance")
        stored_hash = artifact_hashes.get(approval.reviewed_artifact_id)
        if stored_hash is not None and stored_hash != approval.reviewed_artifact_sha256:
            problems.append(f"approval {approval.approval_id} reviewed a package that has since changed")

    return IntegrityReport(workflow_id, not problems, tuple(problems), chain)
