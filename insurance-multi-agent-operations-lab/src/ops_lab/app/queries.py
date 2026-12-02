"""Read models: what a front end shows about workflows. Read-only; nothing here writes.

Every value is read back from the workflow store (artifacts, messages, approvals, step runs
and the audit log), so what a person sees is what was recorded. Nothing is re-generated, and
no model is called. The CLI renders these objects as text; the M5 portals will render the
same objects with Streamlit.

Provenance is explicit. Each agent output says whether it was written by the model or is a
labelled deterministic fallback, which model wrote it, and in which step attempt.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from ops_lab.app.access import CitationLabel, label_citation
from ops_lab.app.context import LabApp
from ops_lab.app.errors import NotFoundError
from ops_lab.app.identity import ActingAs
from ops_lab.contracts import (
    ArtifactRef,
    ConsultationRequest,
    ConsultationResponse,
    DecisionPackage,
    ProcessChangeProposal,
    ReviewPackage,
    principal_key,
)
from ops_lab.knowledge import collect_citations
from ops_lab.store import ApprovalRecord, AuditEvent, StoredArtifact, StoredMessage, WorkflowRecord
from ops_lab.workflows import IntegrityReport, OpenCheckpoint, verify_workflow
from ops_lab.workflows.model import WorkflowDefinition

AGENT_NAMES = {
    "business-operations": "Business Operations Agent",
    "risk-compliance": "Risk & Compliance Agent",
    "claims-review": "Claims Review Agent",
}
ROLE_NAMES = {
    "business_manager": "Business Manager",
    "business_approver": "Business Approver",
    "risk_reviewer": "Risk Reviewer",
    "ai_operator": "AI Operator",
}
STEP_AGENTS = {
    "business_analysis": "business-operations",
    "risk_consultation": "risk-compliance",
    "business_consolidation": "business-operations",
}
STEP_OUTPUTS = {
    "business_analysis": "Business analysis",
    "risk_consultation": "Risk assessment",
    "business_consolidation": "Consolidated recommendation",
}


def _at(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def state_category(definition: WorkflowDefinition, state: str) -> str:
    if state in definition.automated_states:
        return "automated"
    if state in definition.gate_states:
        return "human gate"
    if state in definition.attention_states:
        return "needs attention"
    if state in definition.terminal_states:
        return "closed"
    return "unknown"


# ---------------------------------------------------------------------- next actions


@dataclass(frozen=True)
class NextAction:
    action: str
    who: str
    command: str


def _who(roles: Iterable[str], *, submitter_only: bool, submitted_by: str) -> str:
    names = " or ".join(ROLE_NAMES.get(role, role) for role in sorted(roles))
    return f"the submitter ({submitted_by})" if submitter_only else (names or "a human")


def next_actions(definition: WorkflowDefinition, workflow: WorkflowRecord) -> list[NextAction]:
    """Who can move the workflow on from where it is now, and the command to do it."""
    wid, state = workflow.workflow_id, workflow.state
    if state in definition.automated_states:
        agent = AGENT_NAMES[STEP_AGENTS.get(state, "")] if state in STEP_AGENTS else "an agent"
        return [NextAction("run", f"the runner ({agent} does the work)", f"opslab run {wid}")]
    actions: list[NextAction] = []
    checkpoints_seen: set[str] = set()
    for transition in definition.transitions_from(state):
        if transition.actor != "human":
            continue
        if transition.checkpoint is not None:
            if transition.checkpoint in checkpoints_seen:
                continue
            checkpoints_seen.add(transition.checkpoint)
            spec = definition.checkpoints[transition.checkpoint]
            extra = " (not the submitter" + (", and not the Risk Officer who accepted it)"
                                             if spec.name == "business_decision" else ")")
            actions.append(NextAction(
                f"decide {spec.name}: {' | '.join(spec.decision_actions)}",
                ROLE_NAMES.get(spec.required_role, spec.required_role) + extra,
                f"opslab review {wid} --as STF-xxx   then   opslab decide {wid} --checkpoint {spec.name} ...",
            ))
            continue
        who = _who(transition.roles, submitter_only=transition.submitter_only, submitted_by=workflow.submitted_by)
        as_hint = workflow.submitted_by if transition.submitter_only else "STF-xxx"
        command = {
            "retry": f'opslab retry {wid} --as {as_hint} --reason "..."',
            "withdraw": f'opslab withdraw {wid} --as {as_hint} --reason "..."',
            "resubmit": f"opslab resubmit {wid} <revised-proposal.json> --as {as_hint}",
        }.get(transition.action, f"opslab {transition.action} {wid} --as {as_hint}")
        actions.append(NextAction(transition.action, who, command))
    return actions


def waiting_for(definition: WorkflowDefinition, workflow: WorkflowRecord) -> str:
    state = workflow.state
    if state in definition.automated_states:
        return f"runner: {AGENT_NAMES.get(STEP_AGENTS.get(state, ''), 'agent')}"
    spec = definition.checkpoint_at(state)
    if spec is not None:
        return f"human: {ROLE_NAMES.get(spec.required_role, spec.required_role)}"
    if state in definition.attention_states:
        return "human: retry, resubmit or withdraw"
    return "nobody (closed)"


# ---------------------------------------------------------------------- workflow list


@dataclass(frozen=True)
class WorkflowSummary:
    workflow_id: str
    revision: int
    state: str
    category: str
    title: str
    submitted_by: str
    created_at: str
    updated_at: str
    waiting_for: str


def _current_proposal(app: LabApp, workflow: WorkflowRecord) -> StoredArtifact | None:
    proposals = app.store.list_artifacts(workflow.workflow_id, revision=workflow.revision, kind="proposal")
    return proposals[-1] if proposals else None


def summarise(app: LabApp, workflow: WorkflowRecord) -> WorkflowSummary:
    proposal = _current_proposal(app, workflow)
    title = proposal.content.title if proposal is not None else "(no proposal recorded)"
    return WorkflowSummary(
        workflow.workflow_id, workflow.revision, workflow.state, state_category(app.definition, workflow.state),
        title, workflow.submitted_by, workflow.created_at, workflow.updated_at, waiting_for(app.definition, workflow),
    )


def list_workflows(app: LabApp, *, states: Iterable[str] | None = None) -> list[WorkflowSummary]:
    return [summarise(app, workflow) for workflow in app.store.list_workflows(states=states)]


def require_workflow(app: LabApp, workflow_id: str) -> WorkflowRecord:
    workflow = app.store.get_workflow(workflow_id)
    if workflow is None:
        raise NotFoundError(f"there is no workflow {workflow_id}", hint="run 'opslab list' to see the workflow IDs")
    return workflow


# ---------------------------------------------------------------------- provenance


@dataclass(frozen=True)
class AgentRunInfo:
    """From the ``agent.run`` audit event of one step attempt (metadata only)."""

    run_id: str
    agent_id: str
    task: str
    outcome: str  # model | model_incomplete | fallback | error
    reason_code: str | None
    model: str | None
    attempt: int | None
    rounds: int | None
    llm_calls: int | None
    tool_calls: int | None
    draft_attempts: int | None
    guardrail_removals: int | None
    llm_time_ms: float | None


@dataclass(frozen=True)
class Provenance:
    produced_by: str | None  # "model" | "deterministic_fallback" | None (not an agent output)
    run: AgentRunInfo | None = None

    @property
    def is_fallback(self) -> bool:
        return self.produced_by == "deterministic_fallback"

    @property
    def label(self) -> str:
        if self.produced_by is None:
            return "recorded by the system"
        model = f" by {self.run.model}" if self.run and self.run.model else ""
        if self.is_fallback:
            reason = f"; reason: {self.run.reason_code}" if self.run and self.run.reason_code else ""
            return f"DETERMINISTIC FALLBACK - rules-only text, NOT written by the model{reason}"
        if self.run is not None and self.run.outcome == "model_incomplete":
            return f"MODEL OUTPUT{model} - the model itself reported the work as incomplete"
        return f"MODEL OUTPUT{model}"


def agent_runs(events: Iterable[AuditEvent]) -> dict[str, AgentRunInfo]:
    runs = {}
    for event in events:
        if event.event_type != "agent.run" or not event.data.get("run_id"):
            continue
        d = event.data
        runs[d["run_id"]] = AgentRunInfo(
            d["run_id"], d.get("agent_id", "?"), d.get("task", "?"), d.get("outcome", "?"), d.get("reason_code"),
            d.get("model"), d.get("attempt"), d.get("rounds"), d.get("llm_calls"), d.get("tool_calls"),
            d.get("draft_attempts"), d.get("guardrail_removals"), d.get("llm_time_ms"),
        )
    return runs


def artifact_run_ids(events: Iterable[AuditEvent]) -> dict[str, str]:
    """Which step run committed each artifact.

    The engine commits a step's artifacts and its ``step.succeeded`` event in one
    transaction, so ``artifact.recorded`` events are followed by that step's success event.
    Artifacts committed in any other way (a submission, a decision package, an exhausted
    step) are followed by ``state.changed`` first and get no run.
    """
    mapping: dict[str, str] = {}
    pending: list[str] = []
    for event in events:
        if event.event_type == "artifact.recorded":
            pending.append(event.data.get("artifact_id", ""))
        elif event.event_type == "step.succeeded":
            mapping.update(dict.fromkeys(pending, event.data.get("run_id", "")))
            pending = []
        elif event.event_type == "state.changed":
            pending = []
    return mapping


class _ProvenanceIndex:
    def __init__(self, app: LabApp, workflow_id: str) -> None:
        events = app.store.list_events(workflow_id)
        self.runs = agent_runs(events)
        self.artifact_runs = artifact_run_ids(events)

    def of(self, artifact: StoredArtifact) -> Provenance:
        produced_by = getattr(artifact.content, "produced_by", None)
        if produced_by is None:
            return Provenance(None)
        return Provenance(produced_by, self.runs.get(self.artifact_runs.get(artifact.artifact_id, "")))


# ---------------------------------------------------------------------- workflow detail


@dataclass(frozen=True)
class ArtifactLine:
    artifact_id: str
    kind: str
    revision: int
    producer: str
    sha256: str
    created_at: str
    provenance: Provenance


@dataclass(frozen=True)
class StepRunLine:
    run_id: str
    revision: int
    retry_epoch: int
    state: str
    attempt: int
    status: str
    started_at: str
    duration_s: float | None
    error: str | None
    agent_run: AgentRunInfo | None


@dataclass(frozen=True)
class WorkflowDetail:
    summary: WorkflowSummary
    workflow: WorkflowRecord
    proposal: ProcessChangeProposal | None
    artifacts: list[ArtifactLine]
    step_runs: list[StepRunLine]
    approvals: list[ApprovalRecord]
    checkpoint: OpenCheckpoint | None
    next_actions: list[NextAction]
    integrity: IntegrityReport


def workflow_detail(app: LabApp, workflow_id: str) -> WorkflowDetail:
    workflow = require_workflow(app, workflow_id)
    index = _ProvenanceIndex(app, workflow_id)
    artifacts = [
        ArtifactLine(a.artifact_id, a.artifact_kind, a.revision, a.producer, a.sha256, a.created_at, index.of(a))
        for a in app.store.list_artifacts(workflow_id)
    ]
    runs = []
    for run in app.store.list_step_runs(workflow_id):
        duration = round((_at(run.finished_at) - _at(run.started_at)).total_seconds(), 1) if run.finished_at else None
        runs.append(StepRunLine(run.run_id, run.revision, run.retry_epoch, run.state, run.attempt, run.status,
                                run.started_at, duration, run.error, index.runs.get(run.run_id)))
    proposal = _current_proposal(app, workflow)
    return WorkflowDetail(
        summary=summarise(app, workflow), workflow=workflow,
        proposal=proposal.content if proposal is not None else None, artifacts=artifacts, step_runs=runs,
        approvals=app.store.list_approvals(workflow_id), checkpoint=app.approvals.open_checkpoint(workflow_id),
        next_actions=next_actions(app.definition, workflow),
        integrity=verify_workflow(app.store, app.definition, workflow_id),
    )


# ---------------------------------------------------------------------- findings


@dataclass(frozen=True)
class AgentOutput:
    artifact: StoredArtifact
    provenance: Provenance
    verified: frozenset[str]  # citations that this step's retrieval record verified
    evidence_artifact_id: str | None

    @property
    def content(self) -> Any:
        return self.artifact.content

    def citation_status(self, citation_id: str) -> str:
        return "verified" if citation_id in self.verified else "NOT VERIFIED"


@dataclass(frozen=True)
class FindingsView:
    workflow_id: str
    revision: int
    state: str
    proposal: ProcessChangeProposal | None
    analysis: AgentOutput | None = None
    request: ConsultationRequest | None = None
    response: ConsultationResponse | None = None
    assessment: AgentOutput | None = None
    recommendation: AgentOutput | None = None
    earlier_consultations: int = 0  # responses in this revision before the latest one (retries)
    labels: dict[str, CitationLabel] = field(default_factory=dict)

    def label(self, citation_id: str) -> CitationLabel:
        return self.labels.get(citation_id) or CitationLabel(citation_id, known=False)


def _load(app: LabApp, ref: ArtifactRef | None) -> StoredArtifact | None:
    """Load a referenced artifact and check it is exactly the referenced content."""
    if ref is None:
        return None
    artifact = app.store.get_artifact(ref.artifact_id)  # verifies the stored hash
    if artifact.sha256 != ref.sha256 or artifact.artifact_kind != ref.artifact_kind:
        raise NotFoundError(f"artifact {ref.artifact_id} does not match its reference",
                            hint="run 'opslab verify' on this workflow")
    return artifact


def _output(app: LabApp, index: _ProvenanceIndex, ref: ArtifactRef | None, evidence_ref: ArtifactRef | None):
    artifact = _load(app, ref)
    if artifact is None:
        return None
    record = _load(app, evidence_ref)
    verified = frozenset(record.content.cited_citation_ids) if record is not None else frozenset()
    return AgentOutput(artifact, index.of(artifact), verified, record.artifact_id if record else None)


def _with_labels(app: LabApp, view: FindingsView) -> FindingsView:
    cited: list[str] = []
    for output in (view.analysis, view.assessment, view.recommendation):
        if output is not None:
            cited.extend(collect_citations(output.content))
    view.labels.update({cid: label_citation(app.knowledge, cid) for cid in dict.fromkeys(cited)})
    return view


def findings_view(app: LabApp, workflow_id: str, revision: int | None = None) -> FindingsView:
    """The latest agent outputs of a revision (default: the current one), with provenance and evidence status."""
    workflow = require_workflow(app, workflow_id)
    revision = revision or workflow.revision
    if not 1 <= revision <= workflow.revision:
        raise NotFoundError(f"{workflow_id} has revisions 1 to {workflow.revision}")
    index = _ProvenanceIndex(app, workflow_id)
    proposals = app.store.list_artifacts(workflow_id, revision=revision, kind="proposal")
    requests = app.store.list_messages(workflow_id, revision=revision, message_type="consultation_request")
    responses = app.store.list_messages(workflow_id, revision=revision, message_type="consultation_response")
    request = requests[-1].payload if requests else None
    response = responses[-1].payload if responses else None
    view = FindingsView(workflow_id, revision, workflow.state, proposals[-1].content if proposals else None,
                        request=request, response=response, earlier_consultations=max(0, len(responses) - 1))
    if request is not None:
        view = _replace(view, analysis=_output(app, index, request.analysis_ref, request.evidence_ref))
    if response is not None:
        view = _replace(view, assessment=_output(app, index, response.assessment_ref, response.evidence_ref))
    recommendations = app.store.list_artifacts(workflow_id, revision=revision, kind="consolidated_recommendation")
    if recommendations:
        records = [r for r in app.store.list_artifacts(workflow_id, revision=revision, kind="retrieval_record")
                   if r.content.step_state == "business_consolidation"]
        view = _replace(view, recommendation=_output(app, index, recommendations[-1].ref,
                                                     records[-1].ref if records else None))
    return _with_labels(app, view)


def _replace(view: FindingsView, **changes: Any) -> FindingsView:
    return replace(view, **changes)


def package_findings(app: LabApp, package: ReviewPackage) -> FindingsView:
    """Exactly the outputs a review package pins, by hash: what the human is asked to approve."""
    workflow = require_workflow(app, package.workflow_id)
    index = _ProvenanceIndex(app, package.workflow_id)
    response = app.store.get_message(package.consultation_response_id).payload
    records = {r.content.step_state: r.ref for r in (_load(app, ref) for ref in package.evidence_refs) if r is not None}
    request = app.store.get_message(response.request_message_id).payload
    proposal = _load(app, package.proposal_ref)
    view = FindingsView(
        package.workflow_id, package.revision, workflow.state, proposal.content if proposal else None,
        analysis=_output(app, index, package.analysis_ref, records.get("business_analysis")),
        request=request, response=response,
        assessment=_output(app, index, package.risk_assessment_ref, records.get("risk_consultation")),
        recommendation=_output(app, index, package.recommendation_ref, records.get("business_consolidation")),
    )
    return _with_labels(app, view)



def decided_package_findings(app: LabApp, workflow_id: str, revision: int
                             ) -> tuple[FindingsView, ApprovalRecord] | None:
    """What the Risk Reviewer decided on in ``revision``: the outputs the reviewed package pins, or ``None``.

    A revision's latest outputs can differ from the package a person reviewed (for example an extra
    consultation response appended with code-level write access), so a decided revision is shown from
    the package whose hash its approval recorded.
    """
    approval = app.store.get_approval(workflow_id, revision, "risk_review")
    if approval is None:
        return None
    artifact = app.store.get_artifact(approval.reviewed_artifact_id)  # verifies the stored hash
    if artifact.sha256 != approval.reviewed_artifact_sha256 or not isinstance(artifact.content, ReviewPackage):
        raise NotFoundError(f"the package reviewed in {approval.approval_id} does not match its record")
    return package_findings(app, artifact.content), approval

# ---------------------------------------------------------------------- evidence


@dataclass(frozen=True)
class EvidenceRecordView:
    artifact_id: str
    sha256: str
    created_at: str
    supports: str
    record: Any  # RetrievalRecord


def evidence_view(app: LabApp, workflow_id: str, revision: int | None = None) -> list[EvidenceRecordView]:
    workflow = require_workflow(app, workflow_id)
    revision = revision or workflow.revision
    return [
        EvidenceRecordView(a.artifact_id, a.sha256, a.created_at, STEP_OUTPUTS.get(a.content.step_state, "?"), a.content)
        for a in app.store.list_artifacts(workflow_id, revision=revision, kind="retrieval_record")
    ]


# ---------------------------------------------------------------------- messages


@dataclass(frozen=True)
class MessageLine:
    seq: int
    message_id: str
    revision: int
    created_at: str
    message_type: str
    sender: str
    recipient: str
    correlation_id: str | None
    details: tuple[str, ...]


def _message_details(message: StoredMessage) -> tuple[str, ...]:
    p = message.payload
    kind = message.envelope.message_type
    if kind == "task_assignment":
        return (f"task {p.task} (step {p.step_state}, attempt {p.attempt})",)
    if kind == "consultation_request":
        lines = [f"changes in scope: {', '.join(p.changes_in_scope)}"]
        lines += [f"{q.question_id}{' (mandated)' if q.mandated else ''}: {q.question}" for q in p.questions]
        return tuple(lines)
    if kind == "consultation_response":
        lines = [f"outcome: {p.outcome}"]
        if p.assessment_ref is not None:
            lines.append(f"assessment {p.assessment_ref.artifact_id} (sha256 {p.assessment_ref.sha256[:16]}...)")
        if p.reason:
            lines.append(f"reason: {p.reason}")
        if p.unanswered_question_ids:
            lines.append(f"unanswered: {', '.join(p.unanswered_question_ids)}")
        return tuple(lines)
    if kind == "approval_request":
        return (f"checkpoint {p.checkpoint} for role {p.required_role}",
                f"package {p.package_ref.artifact_id} sha256 {p.package_ref.sha256}")
    if kind == "approval_decision":
        lines = [f"{p.checkpoint}: {p.decision} (approval {p.approval_id})", f"rationale: {p.rationale}"]
        lines += [f"condition: {c}" for c in p.conditions]
        lines.append(f"reviewed package sha256 {p.reviewed_artifact_sha256}")
        return tuple(lines)
    if kind == "status_notice":
        return (f"{p.notice} (state {p.state})", p.detail)
    if kind in ("claim_review_request", "claim_review_result"):
        return (f"claim {p.claim_id}",)
    return ()


def message_lines(app: LabApp, workflow_id: str) -> list[MessageLine]:
    require_workflow(app, workflow_id)
    return [
        MessageLine(m.seq, m.message_id, m.envelope.revision, m.envelope.created_at.isoformat(),
                    m.envelope.message_type, principal_key(m.envelope.sender), principal_key(m.envelope.recipient),
                    m.envelope.correlation_id, _message_details(m))
        for m in app.store.list_messages(workflow_id)
    ]


# ---------------------------------------------------------------------- audit log


@dataclass(frozen=True)
class AuditLine:
    seq: int
    occurred_at: str
    workflow_id: str | None
    event_type: str
    actor: str
    summary: str


def _summary(event: AuditEvent) -> str:
    d, t = event.data, event.event_type
    if t == "state.changed":
        return f"{d.get('from')} -> {d.get('to')} ({d.get('action')}, revision {d.get('revision')})"
    if t in ("step.started", "step.succeeded", "step.abandoned"):
        tail = f" outcome={d['outcome']}" if "outcome" in d else ""
        return f"{d.get('state')} attempt {d.get('attempt')}{tail}"
    if t in ("step.failed", "step.output_rejected"):
        return f"{d.get('state')} attempt {d.get('attempt')}: {d.get('error')}"
    if t == "step.exhausted":
        return f"{d.get('state')} after {d.get('attempts')} attempt(s): {d.get('last_error')}"
    if t == "agent.llm_call":
        return (f"{d.get('phase')} round {d.get('round')}: {d.get('outcome')}, {d.get('duration_ms')} ms, "
                f"{d.get('prompt_tokens')}/{d.get('output_tokens')} tokens, {d.get('tool_calls_requested')} tool call(s)")
    if t == "agent.tool_call":
        argument = d.get("query") or d.get("citation_id") or d.get("control_id") or ""
        results = f" -> {', '.join(map(str, d['results']))}" if isinstance(d.get("results"), list) else ""
        return f"{d.get('tool')} -> {d.get('code')} {argument}{results}".rstrip()
    if t == "agent.run":
        return (f"{d.get('task')}: {d.get('outcome')}" + (f" ({d['reason_code']})" if d.get("reason_code") else "")
                + f", {d.get('llm_calls')} LLM call(s), {d.get('tool_calls')} tool call(s), "
                  f"{d.get('draft_attempts')} draft(s), model {d.get('model')}")
    if t == "agent.input_sanitised":
        return f"withheld text at {d.get('location')} ({d.get('pattern')})"
    if t == "knowledge.access_denied":
        return f"{d.get('target')}: {d.get('code')}"
    if t in ("approval.refused", "transition.refused"):
        what = d.get("checkpoint") or d.get("action")
        return f"{what}: {d.get('code')} - {d.get('message')}"
    if t == "approval.recorded":
        return f"{d.get('checkpoint')}: {d.get('decision')} (reviewed {str(d.get('reviewed_artifact_sha256'))[:16]}...)"
    if t == "approval.requested":
        return f"{d.get('checkpoint')}: package {str(d.get('package_sha256'))[:16]}..."
    if t == "artifact.recorded":
        return f"{d.get('artifact_kind')} {d.get('artifact_id')}"
    if t == "message.recorded":
        return f"{d.get('message_type')} -> {d.get('recipient')}"
    if t in ("workflow.submitted", "workflow.resubmitted"):
        return str(d.get("title", ""))
    if t in ("workflow.withdrawn", "retry.requested"):
        return f"from {d.get('from')}: {d.get('reason')}"
    if t == "consultation.downgraded":
        return f"{d.get('claimed_outcome')} -> {d.get('final_outcome')}: {'; '.join(d.get('reasons') or [])}"
    if t == "integrity.violation":
        return f"detected by {d.get('detected_by')}: {'; '.join(d.get('problems') or [])}"
    return ""


def audit_lines(
    app: LabApp, workflow_id: str | None = None, *, types: Iterable[str] = (), limit: int | None = None
) -> list[AuditLine]:
    if workflow_id is not None:
        require_workflow(app, workflow_id)
    prefixes = tuple(types)
    lines = [
        AuditLine(e.seq, e.occurred_at, e.workflow_id, e.event_type, e.actor, _summary(e))
        for e in app.store.list_events(workflow_id)
        if not prefixes or e.event_type.startswith(prefixes)
    ]
    return lines[-limit:] if limit else lines


# ---------------------------------------------------------------------- review packages


@dataclass(frozen=True)
class CheckpointView:
    checkpoint: OpenCheckpoint
    review_package: ReviewPackage
    decision_package: DecisionPackage | None
    findings: FindingsView
    risk_approval: ApprovalRecord | None
    viewer_problems: tuple[str, ...]  # advisory: why the viewer could not decide (empty = eligible)


def advisory_eligibility(app: LabApp, workflow: WorkflowRecord, checkpoint: str, viewer: ActingAs) -> tuple[str, ...]:
    """A preview of the Approval Service's identity checks. Advisory only: the service decides."""
    member = viewer.member
    if member is None:
        return (f"{viewer.staff_id} is not in the staff directory",)
    problems = []
    if not member.active:
        problems.append(f"{viewer.staff_id} is inactive")
    spec = app.definition.checkpoints[checkpoint]
    if not member.has_role(spec.required_role):
        problems.append(f"{viewer.staff_id} does not hold the {ROLE_NAMES.get(spec.required_role)} role")
    if viewer.staff_id == workflow.submitted_by:
        problems.append(f"{viewer.staff_id} submitted this proposal (segregation of duties)")
    if checkpoint == "business_decision":
        risk = app.store.get_approval(workflow.workflow_id, workflow.revision, "risk_review")
        if risk is not None and risk.decider_id == viewer.staff_id:
            problems.append(f"{viewer.staff_id} made the risk decision (segregation of duties)")
    return tuple(problems)


def checkpoint_view(app: LabApp, workflow_id: str, viewer: ActingAs | None = None) -> CheckpointView | None:
    """The package awaiting a human decision, with everything it pins, or ``None`` if nothing is awaited."""
    workflow = require_workflow(app, workflow_id)
    checkpoint = app.approvals.open_checkpoint(workflow_id)
    if checkpoint is None:
        return None
    package = checkpoint.package.content
    decision_package = None
    if isinstance(package, DecisionPackage):
        decision_package = package
        package = _load(app, package.review_package_ref).content
    risk = app.store.get_approval(workflow_id, workflow.revision, "risk_review")
    problems = advisory_eligibility(app, workflow, checkpoint.checkpoint, viewer) if viewer else ()
    return CheckpointView(checkpoint, package, decision_package, package_findings(app, package), risk, problems)
