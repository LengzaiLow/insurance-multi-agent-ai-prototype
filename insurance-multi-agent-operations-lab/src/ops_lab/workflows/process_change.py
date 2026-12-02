"""The ``process_change_proposal`` workflow: Business -> Risk -> Business -> two human gates.

::

    submit (Business Manager)
      -> business_analysis        [runner: Business Operations Agent]
      -> risk_consultation        [runner: Risk & Compliance Agent]   (mandatory)
      -> business_consolidation   [runner: Business Operations Agent]
      -> awaiting_risk_review     [HUMAN: Risk Officer]
      -> awaiting_business_decision [HUMAN: Business Approver, not the Risk Officer]
      -> approved_for_planning | rejected

    returned_for_revision  <- either gate returns it -> resubmit (new revision) or withdraw
    *_failed               <- a step failed repeatedly, or the consultation was incomplete
                              or failed -> a human retries it or the submitter withdraws

A failed or incomplete Risk consultation goes to ``risk_consultation_failed``. There is no
transition from there to consolidation or to any gate: only a human-requested retry, which
re-runs the consultation, or a withdrawal.
"""

from __future__ import annotations

from enum import StrEnum
from functools import partial

from ops_lab.agents.ports import AgentPorts, AnalysisInput, ConsolidationInput, ConsultationInput
from ops_lab.contracts import (
    BUSINESS_AGENT,
    ORCHESTRATOR,
    RISK_AGENT,
    ApprovalRequest,
    BusinessAnalysis,
    ConsolidatedRecommendation,
    ConsultationRequest,
    ConsultationResponse,
    ReviewPackage,
    RoleQueue,
    StatusNotice,
    human,
)
from ops_lab.knowledge import KnowledgeBase, collect_citations
from ops_lab.workflows.errors import StepOutputError
from ops_lab.workflows.evidence import as_of_for, check_output_evidence
from ops_lab.workflows.model import (
    CheckpointSpec,
    NewMessage,
    StepContext,
    StepOutcome,
    StepSpec,
    Transition,
    WorkflowDefinition,
)
from ops_lab.workflows.rules import build_consultation_request, check_consolidation, classify_consultation
from ops_lab.workflows.telemetry import StepTelemetry

WORKFLOW_TYPE = "process_change_proposal"


class State(StrEnum):
    BUSINESS_ANALYSIS = "business_analysis"
    RISK_CONSULTATION = "risk_consultation"
    BUSINESS_CONSOLIDATION = "business_consolidation"
    AWAITING_RISK_REVIEW = "awaiting_risk_review"
    AWAITING_BUSINESS_DECISION = "awaiting_business_decision"
    RETURNED_FOR_REVISION = "returned_for_revision"
    BUSINESS_ANALYSIS_FAILED = "business_analysis_failed"
    RISK_CONSULTATION_FAILED = "risk_consultation_failed"
    BUSINESS_CONSOLIDATION_FAILED = "business_consolidation_failed"
    APPROVED_FOR_PLANNING = "approved_for_planning"
    REJECTED = "rejected"
    WITHDRAWN = "withdrawn"


S = State
BUSINESS_MANAGER = frozenset({"business_manager"})


def _system(source: State, action: str, target: State) -> Transition:
    return Transition(source=source, action=action, target=target, actor="system")


def _human(
    source: State | None, action: str, target: State, *, roles: frozenset[str],
    submitter_only: bool = False, checkpoint: str | None = None,
) -> Transition:
    return Transition(
        source=source, action=action, target=target, actor="human", roles=roles,
        submitter_only=submitter_only, checkpoint=checkpoint,
    )


RISK_REVIEW = CheckpointSpec(
    name="risk_review",
    state=S.AWAITING_RISK_REVIEW,
    required_role="risk_reviewer",
    decision_actions={
        "accept": "risk_accept",
        "accept_with_conditions": "risk_accept_with_conditions",
        "return_for_revision": "risk_return",
    },
)
BUSINESS_DECISION = CheckpointSpec(
    name="business_decision",
    state=S.AWAITING_BUSINESS_DECISION,
    required_role="business_approver",
    decision_actions={
        "approve": "business_approve",
        "reject": "business_reject",
        "return_for_revision": "business_return",
    },
)

_RISK = frozenset({"risk_reviewer"})
_APPROVER = frozenset({"business_approver"})

PROCESS_CHANGE_DEFINITION = WorkflowDefinition(
    workflow_type=WORKFLOW_TYPE,
    automated_states=frozenset({S.BUSINESS_ANALYSIS, S.RISK_CONSULTATION, S.BUSINESS_CONSOLIDATION}),
    attention_states=frozenset({
        S.RETURNED_FOR_REVISION, S.BUSINESS_ANALYSIS_FAILED, S.RISK_CONSULTATION_FAILED,
        S.BUSINESS_CONSOLIDATION_FAILED,
    }),
    terminal_states=frozenset({S.APPROVED_FOR_PLANNING, S.REJECTED, S.WITHDRAWN}),
    checkpoints={"risk_review": RISK_REVIEW, "business_decision": BUSINESS_DECISION},
    transitions=(
        # Submission (creates the workflow).
        _human(None, "submit", S.BUSINESS_ANALYSIS, roles=BUSINESS_MANAGER, submitter_only=True),
        # Automated steps, taken by the runner from the step's outcome label.
        _system(S.BUSINESS_ANALYSIS, "analysis_completed", S.RISK_CONSULTATION),
        _system(S.BUSINESS_ANALYSIS, "analysis_exhausted", S.BUSINESS_ANALYSIS_FAILED),
        _system(S.RISK_CONSULTATION, "consultation_completed", S.BUSINESS_CONSOLIDATION),
        _system(S.RISK_CONSULTATION, "consultation_incomplete", S.RISK_CONSULTATION_FAILED),
        _system(S.RISK_CONSULTATION, "consultation_failed", S.RISK_CONSULTATION_FAILED),
        _system(S.RISK_CONSULTATION, "consultation_exhausted", S.RISK_CONSULTATION_FAILED),
        _system(S.BUSINESS_CONSOLIDATION, "consolidation_completed", S.AWAITING_RISK_REVIEW),
        _system(S.BUSINESS_CONSOLIDATION, "consolidation_exhausted", S.BUSINESS_CONSOLIDATION_FAILED),
        # Human checkpoint 1: Risk Officer.
        _human(S.AWAITING_RISK_REVIEW, "risk_accept", S.AWAITING_BUSINESS_DECISION, roles=_RISK,
               checkpoint="risk_review"),
        _human(S.AWAITING_RISK_REVIEW, "risk_accept_with_conditions", S.AWAITING_BUSINESS_DECISION, roles=_RISK,
               checkpoint="risk_review"),
        _human(S.AWAITING_RISK_REVIEW, "risk_return", S.RETURNED_FOR_REVISION, roles=_RISK,
               checkpoint="risk_review"),
        # Human checkpoint 2: Business Approver.
        _human(S.AWAITING_BUSINESS_DECISION, "business_approve", S.APPROVED_FOR_PLANNING, roles=_APPROVER,
               checkpoint="business_decision"),
        _human(S.AWAITING_BUSINESS_DECISION, "business_reject", S.REJECTED, roles=_APPROVER,
               checkpoint="business_decision"),
        _human(S.AWAITING_BUSINESS_DECISION, "business_return", S.RETURNED_FOR_REVISION, roles=_APPROVER,
               checkpoint="business_decision"),
        # The submitter may withdraw while waiting for a human or after a failure.
        *(
            _human(source, "withdraw", S.WITHDRAWN, roles=BUSINESS_MANAGER, submitter_only=True)
            for source in (
                S.AWAITING_RISK_REVIEW, S.AWAITING_BUSINESS_DECISION, S.RETURNED_FOR_REVISION,
                S.BUSINESS_ANALYSIS_FAILED, S.RISK_CONSULTATION_FAILED, S.BUSINESS_CONSOLIDATION_FAILED,
            )
        ),
        _human(S.RETURNED_FOR_REVISION, "resubmit", S.BUSINESS_ANALYSIS, roles=BUSINESS_MANAGER,
               submitter_only=True),
        # Humans decide whether a failed step should be tried again.
        _human(S.BUSINESS_ANALYSIS_FAILED, "retry", S.BUSINESS_ANALYSIS, roles=frozenset({"ai_operator"})),
        _human(S.RISK_CONSULTATION_FAILED, "retry", S.RISK_CONSULTATION,
               roles=frozenset({"ai_operator", "risk_reviewer"})),
        _human(S.BUSINESS_CONSOLIDATION_FAILED, "retry", S.BUSINESS_CONSOLIDATION,
               roles=frozenset({"ai_operator"})),
    ),
)


# ---------------------------------------------------------------------- steps


def _require(value: object, cls: type, what: str) -> None:
    if not isinstance(value, cls):
        raise StepOutputError(f"{what} returned {type(value).__name__}, expected {cls.__name__}")


def _analyse(ports: AgentPorts, knowledge: KnowledgeBase):
    def run(ctx: StepContext) -> StepOutcome:
        proposal = ctx.current_proposal()
        session = knowledge.open_session(
            BUSINESS_AGENT, as_of=as_of_for(proposal), workflow_id=ctx.workflow_id, revision=ctx.revision,
            step_state=S.BUSINESS_ANALYSIS, on_denial=partial(ctx.record_access_denial, BUSINESS_AGENT),
        )
        analysis = ports.business.analyse_proposal(
            AnalysisInput(workflow_id=ctx.workflow_id, revision=ctx.revision, proposal=proposal.content), session,
            telemetry=StepTelemetry(ctx, BUSINESS_AGENT),
        )
        _require(analysis, BusinessAnalysis, "the Business Operations Agent")
        cited = check_output_evidence(session, analysis)
        analysis_artifact = ctx.new_artifact(analysis, BUSINESS_AGENT)
        evidence_artifact = ctx.new_artifact(session.to_record(cited=cited), ORCHESTRATOR)
        request = build_consultation_request(
            proposal=proposal.content, proposal_ref=proposal.ref, analysis_ref=analysis_artifact.ref,
            agent_questions=analysis.consultation_questions, evidence_ref=evidence_artifact.ref,
        )
        return StepOutcome(
            "completed",
            artifacts=(analysis_artifact, evidence_artifact),
            messages=(NewMessage(request, BUSINESS_AGENT, RISK_AGENT),),
        )

    return run


def _consult(ports: AgentPorts, knowledge: KnowledgeBase):
    def run(ctx: StepContext) -> StepOutcome:
        stored = ctx.latest_message("consultation_request")
        if stored is None:
            raise StepOutputError("no consultation request exists for this revision")
        request: ConsultationRequest = stored.payload
        proposal = ctx.current_proposal()
        as_of = as_of_for(proposal)
        analysis = ctx.artifact(request.analysis_ref)
        # The consulted agent may read the restricted business sections the requester cited,
        # and nothing else of theirs. Grants come from the stored, already-verified analysis.
        decision = knowledge.issue_grants(
            RISK_AGENT, collect_citations(analysis.content), as_of=as_of,
            reason=f"cited in business analysis {analysis.artifact_id}", source_artifact_id=analysis.artifact_id,
        )
        session = knowledge.open_session(
            RISK_AGENT, as_of=as_of, workflow_id=ctx.workflow_id, revision=ctx.revision,
            step_state=S.RISK_CONSULTATION, grants=decision.grants, grant_refusals=decision.refusals,
            on_denial=partial(ctx.record_access_denial, RISK_AGENT),
        )
        result = ports.risk.assess(
            ConsultationInput(
                workflow_id=ctx.workflow_id, revision=ctx.revision, request_message_id=stored.message_id,
                request=request, proposal=proposal.content,
            ),
            session,
            telemetry=StepTelemetry(ctx, RISK_AGENT),
        )
        verdict = classify_consultation(request_message_id=stored.message_id, request=request, result=result)
        # Everything the Risk Agent returns is shown to the Business Agent: no confidential quotes,
        # and every citation and control in a stored assessment must be verified.
        cited = check_output_evidence(
            session, verdict.assessment, check_controls=verdict.assessment is not None, guard_confidential=result,
        )
        evidence_artifact = ctx.new_artifact(session.to_record(cited=cited), ORCHESTRATOR)
        artifacts = [evidence_artifact]
        assessment_ref = None
        if verdict.assessment is not None and verdict.outcome != "failed":
            assessment_artifact = ctx.new_artifact(verdict.assessment, RISK_AGENT)
            artifacts.insert(0, assessment_artifact)
            assessment_ref = assessment_artifact.ref
        response = ConsultationResponse(
            request_message_id=stored.message_id,
            outcome=verdict.outcome,  # type: ignore[arg-type]
            assessment_ref=assessment_ref,
            reason=verdict.reason,
            unanswered_question_ids=verdict.unanswered_question_ids if verdict.outcome != "completed" else (),
            evidence_ref=evidence_artifact.ref,
        )
        events = ()
        if verdict.downgraded:
            events = (("consultation.downgraded", {
                "request_message_id": stored.message_id,
                "claimed_outcome": getattr(result, "outcome", None),
                "final_outcome": verdict.outcome,
                "reasons": list(verdict.downgrade_reasons),
            }),)
        return StepOutcome(
            verdict.outcome,
            artifacts=tuple(artifacts),
            messages=(NewMessage(response, RISK_AGENT, BUSINESS_AGENT, correlation_id=stored.message_id),),
            events=events,
        )

    return run


def _consult_exhausted(ctx: StepContext, last_error: str) -> StepOutcome:
    """Every attempt crashed or errored. Record an explicit *failed* response from the system."""
    stored = ctx.latest_message("consultation_request")
    messages = ()
    if stored is not None:
        response = ConsultationResponse(
            request_message_id=stored.message_id, outcome="failed",
            reason=f"The risk consultation could not be completed: {last_error}"[:1500],
            unanswered_question_ids=stored.payload.question_ids,
        )
        messages = (NewMessage(response, ORCHESTRATOR, BUSINESS_AGENT, correlation_id=stored.message_id),)
    return StepOutcome("exhausted", messages=messages)


def _consolidate(ports: AgentPorts, knowledge: KnowledgeBase):
    def run(ctx: StepContext) -> StepOutcome:
        stored_response = ctx.latest_message("consultation_response")
        if stored_response is None:
            raise StepOutputError("no consultation response exists for this revision")
        response: ConsultationResponse = stored_response.payload
        # Defensive: the state machine cannot get here otherwise, but never consolidate
        # anything except a completed consultation with a complete assessment.
        if not response.is_successful or response.assessment_ref is None:
            raise StepOutputError(f"cannot consolidate a consultation whose outcome is {response.outcome}")
        assessment_artifact = ctx.artifact(response.assessment_ref)
        if assessment_artifact.content.completeness != "complete":
            raise StepOutputError("cannot consolidate an incomplete risk assessment")
        stored_request = ctx.latest_message("consultation_request")
        request: ConsultationRequest = stored_request.payload
        if request.evidence_ref is None or response.evidence_ref is None:
            raise StepOutputError("the analysis or the consultation has no evidence record")
        analysis_artifact = ctx.artifact(request.analysis_ref)
        proposal = ctx.current_proposal()
        as_of = as_of_for(proposal)
        # The Business Agent may read the restricted risk sections the assessment cites, so it
        # can understand each finding. Confidential sections are never granted.
        decision = knowledge.issue_grants(
            BUSINESS_AGENT, collect_citations(assessment_artifact.content), as_of=as_of,
            reason=f"cited in risk assessment {assessment_artifact.artifact_id}",
            source_artifact_id=assessment_artifact.artifact_id,
        )
        session = knowledge.open_session(
            BUSINESS_AGENT, as_of=as_of, workflow_id=ctx.workflow_id, revision=ctx.revision,
            step_state=S.BUSINESS_CONSOLIDATION, grants=decision.grants, grant_refusals=decision.refusals,
            on_denial=partial(ctx.record_access_denial, BUSINESS_AGENT),
        )
        recommendation = ports.business.consolidate(
            ConsolidationInput(
                workflow_id=ctx.workflow_id, revision=ctx.revision, proposal=proposal.content,
                analysis=analysis_artifact.content, assessment=assessment_artifact.content,
                assessment_ref=assessment_artifact.ref,
            ),
            session,
            telemetry=StepTelemetry(ctx, BUSINESS_AGENT),
        )
        _require(recommendation, ConsolidatedRecommendation, "the Business Operations Agent")
        check_consolidation(recommendation, assessment=assessment_artifact.content,
                            assessment_ref=assessment_artifact.ref, proposal_change_ids=proposal.content.change_ids)
        cited = check_output_evidence(session, recommendation)
        recommendation_artifact = ctx.new_artifact(recommendation, BUSINESS_AGENT)
        evidence_artifact = ctx.new_artifact(session.to_record(cited=cited), ORCHESTRATOR)
        package = ReviewPackage(
            workflow_id=ctx.workflow_id, revision=ctx.revision, proposal_ref=proposal.ref,
            analysis_ref=analysis_artifact.ref, risk_assessment_ref=assessment_artifact.ref,
            recommendation_ref=recommendation_artifact.ref, consultation_response_id=stored_response.message_id,
            risk_finding_ids=assessment_artifact.content.finding_ids,
            highest_severity=assessment_artifact.content.highest_severity,
            evidence_refs=(request.evidence_ref, response.evidence_ref, evidence_artifact.ref),
        )
        package_artifact = ctx.new_artifact(package, ORCHESTRATOR)
        approval_request = ApprovalRequest(
            checkpoint="risk_review", required_role="risk_reviewer", package_ref=package_artifact.ref
        )
        return StepOutcome(
            "completed",
            artifacts=(recommendation_artifact, evidence_artifact, package_artifact),
            messages=(NewMessage(approval_request, ORCHESTRATOR, RoleQueue(role="risk_reviewer")),),
            events=(("approval.requested", {
                "checkpoint": "risk_review", "package_artifact_id": package_artifact.artifact_id,
                "package_sha256": package_artifact.sha256, "revision": ctx.revision,
            }),),
        )

    return run


def _notify_failure(state: State, agent_label: str):
    def on_exhausted(ctx: StepContext, last_error: str) -> StepOutcome:
        notice = StatusNotice(
            notice="step_failed", state=state,
            detail=f"{agent_label} could not complete this step: {last_error}"[:1500],
        )
        submitter = ctx.submitted_by
        return StepOutcome("exhausted", messages=(NewMessage(notice, ORCHESTRATOR, human(submitter)),))

    return on_exhausted


def build_steps(ports: AgentPorts, knowledge: KnowledgeBase) -> dict[str, StepSpec]:
    """Bind the workflow's steps to concrete agent ports and the knowledge base."""
    if not isinstance(knowledge, KnowledgeBase):
        raise TypeError("build_steps() needs a KnowledgeBase: agent evidence is always verified")
    return {
        S.BUSINESS_ANALYSIS: StepSpec(
            state=S.BUSINESS_ANALYSIS, agent=BUSINESS_AGENT, task="analyse_proposal", run=_analyse(ports, knowledge),
            on_exhausted=_notify_failure(S.BUSINESS_ANALYSIS, "The Business Operations Agent"),
            outcome_actions={"completed": "analysis_completed", "exhausted": "analysis_exhausted"},
            allowed_message_types=frozenset({"consultation_request", "status_notice"}),
            allowed_artifact_kinds=frozenset({"business_analysis", "retrieval_record"}),
        ),
        S.RISK_CONSULTATION: StepSpec(
            state=S.RISK_CONSULTATION, agent=RISK_AGENT, task="assess_consultation", run=_consult(ports, knowledge),
            on_exhausted=_consult_exhausted,
            outcome_actions={
                "completed": "consultation_completed", "incomplete": "consultation_incomplete",
                "failed": "consultation_failed", "exhausted": "consultation_exhausted",
            },
            allowed_message_types=frozenset({"consultation_response"}),
            allowed_artifact_kinds=frozenset({"risk_assessment", "retrieval_record"}),
        ),
        S.BUSINESS_CONSOLIDATION: StepSpec(
            state=S.BUSINESS_CONSOLIDATION, agent=BUSINESS_AGENT, task="consolidate_findings",
            run=_consolidate(ports, knowledge),
            on_exhausted=_notify_failure(S.BUSINESS_CONSOLIDATION, "The Business Operations Agent"),
            outcome_actions={"completed": "consolidation_completed", "exhausted": "consolidation_exhausted"},
            allowed_message_types=frozenset({"approval_request", "status_notice"}),
            allowed_artifact_kinds=frozenset({"consolidated_recommendation", "retrieval_record", "review_package"}),
        ),
    }
