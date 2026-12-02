"""Human actions: submit, resubmit, withdraw, retry and approval decisions.

Each function checks its *input* (format, length, files) and then calls the M1 service that
owns the rule: ``WorkflowService`` or ``ApprovalService``. Nothing here decides whether an
action is allowed. Roles, segregation of duties, states and package hashes are checked
by the services, which raise ``TransitionRefused`` or ``ApprovalRefused`` with a stable code
and record every refusal in the audit log.

Input errors (a malformed ID or hash, an unreadable file) raise ``InputError`` before any
service is called, so a typo is not recorded as an attempted action.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from ops_lab.app.context import LabApp
from ops_lab.app.errors import InputError
from ops_lab.app.identity import ActingAs
from ops_lab.app.proposals import load_proposal, parse_proposal, withheld_text_notes
from ops_lab.contracts import ProcessChangeProposal
from ops_lab.store import WorkflowRecord
from ops_lab.workflows import DecisionResult
from ops_lab.workflows.approvals import MIN_RATIONALE_CHARS  # noqa: F401 - re-exported for front ends

WORKFLOW_ID_RE = re.compile(r"^WF-[0-9]{4,6}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
MAX_TEXT = 1500  # MediumText: rationale, each condition
MAX_REASON = 1000
MAX_CONDITIONS = 10


def workflow_id(value: str) -> str:
    normalised = (value or "").strip().upper()
    if not WORKFLOW_ID_RE.fullmatch(normalised):
        raise InputError(f"{value!r} is not a workflow ID; workflow IDs look like WF-0001",
                         hint="run 'opslab list' to see the workflow IDs")
    return normalised


def package_sha256(value: str | None) -> str:
    normalised = (value or "").strip().lower()
    if not SHA256_RE.fullmatch(normalised):
        raise InputError(
            "--package-sha256 must be the full 64-character SHA-256 of the package you reviewed",
            hint="run 'opslab review <workflow>' and copy the 'Package SHA-256' line",
        )
    return normalised


def _text(value: str | None, what: str, limit: int) -> str:
    text = (value or "").strip()
    if len(text) > limit:
        raise InputError(f"{what} is {len(text)} characters long; at most {limit} are allowed")
    return text


@dataclass(frozen=True)
class SubmitResult:
    workflow: WorkflowRecord
    proposal: ProcessChangeProposal
    withheld: tuple[str, ...]  # where the safety filter will withhold text from the agents


def submit(app: LabApp, path: str | Path, actor: ActingAs) -> SubmitResult:
    proposal = load_proposal(path, submitted_by=actor.staff_id)
    workflow = app.workflows.submit(proposal, actor=actor.principal)
    return SubmitResult(workflow, proposal, tuple(withheld_text_notes(proposal)))


def resubmit(app: LabApp, workflow: str, path: str | Path, actor: ActingAs) -> SubmitResult:
    wid = workflow_id(workflow)
    proposal = load_proposal(path, submitted_by=actor.staff_id)
    record = app.workflows.resubmit(wid, proposal, actor=actor.principal)
    return SubmitResult(record, proposal, tuple(withheld_text_notes(proposal)))


def submit_data(app: LabApp, data: dict, actor: ActingAs) -> SubmitResult:
    """Submit a proposal entered in a form. The acting person is always the submitter."""
    proposal = parse_proposal({**data, "submitted_by": actor.staff_id}, source="the proposal form")
    workflow = app.workflows.submit(proposal, actor=actor.principal)
    return SubmitResult(workflow, proposal, tuple(withheld_text_notes(proposal)))


def resubmit_data(app: LabApp, workflow: str, data: dict, actor: ActingAs) -> SubmitResult:
    """Resubmit a revised proposal entered in a form (the service checks it is the original submitter)."""
    wid = workflow_id(workflow)
    proposal = parse_proposal({**data, "submitted_by": actor.staff_id}, source="the revised proposal")
    record = app.workflows.resubmit(wid, proposal, actor=actor.principal)
    return SubmitResult(record, proposal, tuple(withheld_text_notes(proposal)))


def withdraw(app: LabApp, workflow: str, actor: ActingAs, reason: str) -> WorkflowRecord:
    wid = workflow_id(workflow)
    text = _text(reason, "the reason", MAX_REASON)
    if not text:
        raise InputError("give a --reason for the withdrawal; it is recorded in the audit log")
    return app.workflows.withdraw(wid, actor=actor.principal, reason=text)


def retry(app: LabApp, workflow: str, actor: ActingAs, reason: str) -> WorkflowRecord:
    wid = workflow_id(workflow)
    text = _text(reason, "the reason", MAX_REASON)
    if not text:
        raise InputError("give a --reason for the retry; it is recorded in the audit log")
    return app.workflows.retry(wid, actor=actor.principal, reason=text)


@dataclass(frozen=True)
class DecisionRequest:
    """A validated decision, ready to be confirmed by the person and passed to the Approval Service."""

    workflow_id: str
    checkpoint: str
    decision: str
    rationale: str
    conditions: tuple[str, ...]
    package_sha256: str
    actor: ActingAs


def prepare_decision(
    app: LabApp,
    workflow: str,
    *,
    actor: ActingAs,
    checkpoint: str,
    decision: str,
    rationale: str,
    package: str | None,
    conditions: Sequence[str] = (),
) -> DecisionRequest:
    if checkpoint not in app.definition.checkpoints:
        raise InputError(f"unknown checkpoint {checkpoint!r}; use one of {', '.join(app.definition.checkpoints)}")
    if len(conditions) > MAX_CONDITIONS:
        raise InputError(f"at most {MAX_CONDITIONS} conditions can be recorded")
    return DecisionRequest(
        workflow_id=workflow_id(workflow), checkpoint=checkpoint, decision=(decision or "").strip(),
        rationale=_text(rationale, "the rationale", MAX_TEXT),
        conditions=tuple(_text(c, "a condition", MAX_TEXT) for c in conditions),
        package_sha256=package_sha256(package), actor=actor,
    )


def decide(app: LabApp, request: DecisionRequest) -> DecisionResult:
    """Record the decision through the Approval Service, which checks every rule again."""
    return app.approvals.decide(
        request.workflow_id, request.checkpoint, actor=request.actor.principal, decision=request.decision,
        rationale=request.rationale, reviewed_artifact_sha256=request.package_sha256, conditions=request.conditions,
    )
