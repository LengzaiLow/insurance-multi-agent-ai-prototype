"""Typed messages between agents, services and people.

Every communication is a ``MessageEnvelope``: who sent it, who it is for, which workflow
and revision it belongs to, which message it answers (``correlation_id``), and a typed
``payload``. The payload's ``message_type`` field is a discriminator, so a stored message
always parses back into exactly the right class.

**Routing is part of the contract.** ``ROUTES`` says which principals may send each
message type to whom. The envelope validates its route when it is constructed *and* when
it is read back from the database. That makes it impossible to even build, for example:

* an ``approval_decision`` from an agent, or from the system (humans only);
* a ``consultation_request`` from the Risk Agent to the Business Agent (wrong direction);
* a successful ``consultation_response`` that did not come from the Risk Agent.

Agents never talk to each other directly. The orchestrator persists and routes these
envelopes. The envelope records *authorship*, not a network hop.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, NonNegativeInt, PositiveInt, model_validator

from ops_lab.contracts.artifacts import ArtifactRef, _require_kind, _unique
from ops_lab.contracts.base import (
    ApprovalId,
    ChangeId,
    CitationId,
    ClaimId,
    Contract,
    MediumText,
    MessageId,
    QuestionId,
    ReportId,
    Role,
    Sha256Hex,
    StateName,
    WorkflowId,
)
from ops_lab.contracts.principals import Actor, Recipient, SystemPrincipal, principal_key

Checkpoint = Literal["risk_review", "business_decision"]

# The decisions a human may record at each checkpoint. Shared by contracts, the workflow
# definition and the approval service, so the vocabulary is defined exactly once.
CHECKPOINT_DECISIONS: dict[str, tuple[str, ...]] = {
    "risk_review": ("accept", "accept_with_conditions", "return_for_revision"),
    "business_decision": ("approve", "reject", "return_for_revision"),
}
CHECKPOINT_ROLES: dict[str, str] = {"risk_review": "risk_reviewer", "business_decision": "business_approver"}
CHECKPOINT_PACKAGE_KINDS: dict[str, str] = {"risk_review": "review_package", "business_decision": "decision_package"}


# --------------------------------------------------------------------------------------
# Payloads
# --------------------------------------------------------------------------------------


class TaskAssignment(Contract):
    """The orchestrator assigns one step of a workflow to an agent."""

    message_type: Literal["task_assignment"] = "task_assignment"
    task: Literal["analyse_proposal", "assess_consultation", "consolidate_findings", "review_claim"]
    step_state: StateName
    attempt: PositiveInt


class ConsultationQuestion(Contract):
    question_id: QuestionId
    question: MediumText
    rationale: MediumText | None = None
    # True for the question the workflow always asks; it cannot be removed by an agent.
    mandated: bool = False


class ConsultationRequest(Contract):
    """Business Operations Agent -> Risk & Compliance Agent."""

    message_type: Literal["consultation_request"] = "consultation_request"
    proposal_ref: ArtifactRef
    analysis_ref: ArtifactRef
    questions: tuple[ConsultationQuestion, ...] = Field(min_length=1, max_length=5)
    changes_in_scope: tuple[ChangeId, ...] = Field(min_length=1, max_length=10)
    # M2: the Business Agent's retrieval record for the analysis (its evidence trail).
    evidence_ref: ArtifactRef | None = None

    @model_validator(mode="after")
    def _check(self) -> ConsultationRequest:
        _require_kind(self.proposal_ref, "proposal", "proposal_ref")
        _require_kind(self.analysis_ref, "business_analysis", "analysis_ref")
        _require_kind(self.evidence_ref, "retrieval_record", "evidence_ref")
        _unique(tuple(q.question_id for q in self.questions), "question IDs")
        _unique(self.changes_in_scope, "changes in scope")
        if not any(q.mandated for q in self.questions):
            raise ValueError("a consultation request must include the mandated control-weakness question")
        return self

    @property
    def question_ids(self) -> tuple[str, ...]:
        return tuple(q.question_id for q in self.questions)


ConsultationOutcome = Literal["completed", "incomplete", "failed"]


class ConsultationResponse(Contract):
    """Risk & Compliance Agent -> Business Operations Agent.

    The outcome is explicit and the fields must agree with it. A failed or incomplete
    consultation therefore cannot be mistaken for a successful one:

    * ``completed``: a reference to a complete risk assessment, no reason, nothing
      unanswered;
    * ``incomplete``: a reason, optionally a partial assessment, and which questions are
      unanswered;
    * ``failed``: a reason and no assessment.

    The orchestrator (system) may send only ``failed`` responses, for example when every
    attempt crashed. It can never manufacture a successful consultation.
    """

    message_type: Literal["consultation_response"] = "consultation_response"
    request_message_id: MessageId
    outcome: ConsultationOutcome
    assessment_ref: ArtifactRef | None = None
    reason: MediumText | None = None
    unanswered_question_ids: tuple[QuestionId, ...] = Field(default=(), max_length=5)
    # M2: the Risk Agent's retrieval record for this consultation (absent only when the
    # orchestrator records an exhausted failure).
    evidence_ref: ArtifactRef | None = None

    @model_validator(mode="after")
    def _check(self) -> ConsultationResponse:
        _require_kind(self.assessment_ref, "risk_assessment", "assessment_ref")
        _require_kind(self.evidence_ref, "retrieval_record", "evidence_ref")
        if self.outcome == "completed":
            if self.assessment_ref is None:
                raise ValueError("a completed consultation must reference its risk assessment")
            if self.reason is not None or self.unanswered_question_ids:
                raise ValueError("a completed consultation cannot have a failure reason or unanswered questions")
        elif self.outcome == "incomplete":
            if not self.reason:
                raise ValueError("an incomplete consultation must state why")
        else:  # failed
            if self.assessment_ref is not None:
                raise ValueError("a failed consultation cannot reference an assessment")
            if not self.reason:
                raise ValueError("a failed consultation must state why")
        return self

    @property
    def is_successful(self) -> bool:
        return self.outcome == "completed"


class ClaimReviewRequest(Contract):
    """Business Operations Agent -> Claims Review Agent (v1 ReviewService behind it)."""

    message_type: Literal["claim_review_request"] = "claim_review_request"
    claim_id: ClaimId
    purpose: MediumText


class ClaimReviewResult(Contract):
    """Claims Review Agent -> Business Operations Agent.

    A *reference* to a v1 report (ID plus SHA-256 from v1's audit log) plus a few counts.
    The status mirrors v1's fixed status: claims decisions stay with human claims officers.
    """

    message_type: Literal["claim_review_result"] = "claim_review_result"
    request_message_id: MessageId
    claim_id: ClaimId
    report_id: ReportId
    report_sha256: Sha256Hex
    status: Literal["Human Review Required"] = "Human Review Required"
    missing_field_count: NonNegativeInt = 0
    invalid_field_count: NonNegativeInt = 0
    safety_flag_count: NonNegativeInt = 0
    cited_clause_ids: tuple[CitationId, ...] = Field(default=(), max_length=20)


class ApprovalRequest(Contract):
    """A request for a human decision, sent to a role queue, pinning the package to review."""

    message_type: Literal["approval_request"] = "approval_request"
    checkpoint: Checkpoint
    required_role: Role
    package_ref: ArtifactRef

    @model_validator(mode="after")
    def _check(self) -> ApprovalRequest:
        if self.required_role != CHECKPOINT_ROLES[self.checkpoint]:
            raise ValueError(f"checkpoint {self.checkpoint} requires role {CHECKPOINT_ROLES[self.checkpoint]}")
        _require_kind(self.package_ref, CHECKPOINT_PACKAGE_KINDS[self.checkpoint], "package_ref")
        return self


class ApprovalDecisionRecord(Contract):
    """A human's decision at a checkpoint (human -> approval service)."""

    message_type: Literal["approval_decision"] = "approval_decision"
    approval_id: ApprovalId
    checkpoint: Checkpoint
    decision: str
    rationale: MediumText
    conditions: tuple[MediumText, ...] = Field(default=(), max_length=10)
    reviewed_artifact_sha256: Sha256Hex

    @model_validator(mode="after")
    def _check(self) -> ApprovalDecisionRecord:
        allowed = CHECKPOINT_DECISIONS[self.checkpoint]
        if self.decision not in allowed:
            raise ValueError(f"decision {self.decision!r} is not valid at {self.checkpoint} ({', '.join(allowed)})")
        if (self.decision == "accept_with_conditions") != bool(self.conditions):
            raise ValueError("conditions are required for, and only allowed with, accept_with_conditions")
        return self


class StatusNotice(Contract):
    """An informational notice from the system (never a decision)."""

    message_type: Literal["status_notice"] = "status_notice"
    notice: Literal["returned_for_revision", "workflow_closed", "consultation_failed", "step_failed"]
    state: StateName
    detail: MediumText


Payload = Annotated[
    (
        TaskAssignment
        | ConsultationRequest
        | ConsultationResponse
        | ClaimReviewRequest
        | ClaimReviewResult
        | ApprovalRequest
        | ApprovalDecisionRecord
        | StatusNotice
    ),
    Field(discriminator="message_type"),
]

MESSAGE_TYPES: tuple[str, ...] = (
    "task_assignment",
    "consultation_request",
    "consultation_response",
    "claim_review_request",
    "claim_review_result",
    "approval_request",
    "approval_decision",
    "status_notice",
)


# --------------------------------------------------------------------------------------
# Routing rules
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Route:
    senders: frozenset[str]
    recipients: frozenset[str]


def _r(senders: set[str], recipients: set[str]) -> Route:
    return Route(frozenset(senders), frozenset(recipients))


AGENT_KEYS = {"agent:business-operations", "agent:risk-compliance", "agent:claims-review"}

ROUTES: dict[str, Route] = {
    "task_assignment": _r({"system:orchestrator"}, AGENT_KEYS),
    "consultation_request": _r({"agent:business-operations"}, {"agent:risk-compliance"}),
    "consultation_response": _r({"agent:risk-compliance", "system:orchestrator"}, {"agent:business-operations"}),
    "claim_review_request": _r({"agent:business-operations"}, {"agent:claims-review"}),
    "claim_review_result": _r({"agent:claims-review"}, {"agent:business-operations"}),
    "approval_request": _r(
        {"system:orchestrator", "system:approval-service"}, {"role:risk_reviewer", "role:business_approver"}
    ),
    "approval_decision": _r({"human:*"}, {"system:approval-service"}),
    "status_notice": _r({"system:*"}, {"human:*", "agent:*", "role:*"}),
}


def _matches(key: str, patterns: frozenset[str]) -> bool:
    kind = key.split(":", 1)[0]
    return key in patterns or f"{kind}:*" in patterns


def check_route(sender: object, recipient: object, payload: object) -> None:
    message_type = getattr(payload, "message_type", None)
    route = ROUTES.get(str(message_type))
    if route is None:
        raise ValueError(f"no route is defined for message type {message_type!r}")
    sender_key = principal_key(sender)  # type: ignore[arg-type]
    recipient_key = principal_key(recipient)  # type: ignore[arg-type]
    if not _matches(sender_key, route.senders):
        raise ValueError(f"{sender_key} may not send {message_type} messages")
    if not _matches(recipient_key, route.recipients):
        raise ValueError(f"{message_type} messages may not be sent to {recipient_key}")
    if isinstance(payload, ConsultationResponse) and isinstance(sender, SystemPrincipal):
        if payload.outcome != "failed":
            raise ValueError("the orchestrator may only record failed consultations, never successful ones")
    if isinstance(payload, ApprovalRequest) and recipient_key != f"role:{payload.required_role}":
        raise ValueError(f"approval requests for {payload.checkpoint} must go to role:{payload.required_role}")


class MessageEnvelope(Contract):
    message_id: MessageId
    workflow_id: WorkflowId
    revision: PositiveInt
    correlation_id: MessageId | None = None
    sender: Actor
    recipient: Recipient
    created_at: AwareDatetime
    schema_version: Literal["1"] = "1"
    payload: Payload

    @model_validator(mode="after")
    def _route(self) -> MessageEnvelope:
        check_route(self.sender, self.recipient, self.payload)
        return self

    @property
    def message_type(self) -> str:
        return self.payload.message_type
