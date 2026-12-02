"""Agent ports: the only interface between the workflow and the agents.

Least privilege by construction: a port receives an immutable *input model* (the proposal,
the consultation request, and so on) and returns an immutable *output contract*. Agents are
never handed the store, the approval service, the workflow service or a principal they
could impersonate. Whatever an agent does internally, the only thing it can influence is
the content of its own output, which is validated before anything is persisted.

Since M2, each call also receives a ``KnowledgeSession``. This is a read-only capability
scoped to that agent, the proposal's date and any workflow grants. It is the agent's only
way to read documents. Its ledger decides which citations the output may contain: only
passages actually retrieved through this session are citable.

Since M3, each call may also receive an ``AgentTelemetry`` sink for metadata-only reports
(timings, tokens, tool names and outcome codes), which the workflow writes as ``agent.*``
audit events.

The real implementations are ``agents.business.OllamaBusinessAgent`` and
``agents.risk.OllamaRiskAgent`` (local Ollama ``qwen3:8b`` with tools). Tests also use
scripted fakes.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Protocol

from pydantic import Field, PositiveInt, model_validator

from ops_lab.contracts import (
    ArtifactRef,
    BusinessAnalysis,
    ClaimReviewRequest,
    ClaimReviewResult,
    ConsolidatedRecommendation,
    ConsultationRequest,
    Contract,
    ProcessChangeProposal,
    RiskAssessment,
)
from ops_lab.contracts.base import MediumText, MessageId, QuestionId, WorkflowId
from ops_lab.knowledge import KnowledgeSession

# ---------------------------------------------------------------------- inputs


class AnalysisInput(Contract):
    workflow_id: WorkflowId
    revision: PositiveInt
    proposal: ProcessChangeProposal


class ConsultationInput(Contract):
    workflow_id: WorkflowId
    revision: PositiveInt
    request_message_id: MessageId
    request: ConsultationRequest
    proposal: ProcessChangeProposal


class ConsolidationInput(Contract):
    workflow_id: WorkflowId
    revision: PositiveInt
    proposal: ProcessChangeProposal
    analysis: BusinessAnalysis
    assessment: RiskAssessment
    assessment_ref: ArtifactRef


# ---------------------------------------------------------------------- risk results


class RiskConsultationCompleted(Contract):
    outcome: Literal["completed"] = "completed"
    assessment: RiskAssessment

    @model_validator(mode="after")
    def _check(self) -> RiskConsultationCompleted:
        if self.assessment.completeness != "complete":
            raise ValueError("a completed consultation needs a complete assessment")
        return self


class RiskConsultationIncomplete(Contract):
    outcome: Literal["incomplete"] = "incomplete"
    reason: MediumText
    partial_assessment: RiskAssessment | None = None
    unanswered_question_ids: tuple[QuestionId, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> RiskConsultationIncomplete:
        if self.partial_assessment is not None and self.partial_assessment.completeness != "incomplete":
            raise ValueError("a partial assessment must be marked incomplete")
        return self


class RiskConsultationFailed(Contract):
    outcome: Literal["failed"] = "failed"
    reason: MediumText


RiskConsultationResult = Annotated[
    RiskConsultationCompleted | RiskConsultationIncomplete | RiskConsultationFailed,
    Field(discriminator="outcome"),
]


# ---------------------------------------------------------------------- ports


class BusinessOperationsPort(Protocol):
    def analyse_proposal(self, request: AnalysisInput, knowledge: KnowledgeSession,
                         telemetry: Any = None) -> BusinessAnalysis: ...

    def consolidate(self, request: ConsolidationInput, knowledge: KnowledgeSession,
                    telemetry: Any = None) -> ConsolidatedRecommendation: ...


class RiskCompliancePort(Protocol):
    def assess(
        self, request: ConsultationInput, knowledge: KnowledgeSession, telemetry: Any = None
    ) -> RiskConsultationCompleted | RiskConsultationIncomplete | RiskConsultationFailed: ...


class ClaimsReviewPort(Protocol):
    """Reserved for the Claims Review Agent (v1 ``ReviewService`` behind it, roadmap M6/M8)."""

    def review_claim(self, request: ClaimReviewRequest, request_message_id: str) -> ClaimReviewResult: ...


class AgentPorts:
    def __init__(
        self,
        *,
        business: BusinessOperationsPort,
        risk: RiskCompliancePort,
        claims: ClaimsReviewPort | None = None,
    ) -> None:
        self.business = business
        self.risk = risk
        self.claims = claims


__all__ = [
    "AgentPorts",
    "AnalysisInput",
    "BusinessOperationsPort",
    "ClaimsReviewPort",
    "ConsolidationInput",
    "ConsultationInput",
    "RiskCompliancePort",
    "RiskConsultationCompleted",
    "RiskConsultationFailed",
    "RiskConsultationIncomplete",
    "RiskConsultationResult",
]
