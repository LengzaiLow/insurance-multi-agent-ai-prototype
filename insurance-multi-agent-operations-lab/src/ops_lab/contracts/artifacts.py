"""Artifacts: the documents humans review.

An artifact is an immutable, hashed JSON document stored once and referenced everywhere
else by ``ArtifactRef(artifact_id, artifact_kind, sha256)``. A reference therefore pins
exact content: if the stored text changed, its hash would no longer match the reference.

Each kind has exactly one permitted *producer* (``ARTIFACT_PRODUCERS``). For example, only
the Risk & Compliance Agent can author a ``RiskAssessment``, and only a human can submit a
proposal. The store enforces this on every insert.

Status fields are ``Literal`` types with a single allowed value. An agent therefore
cannot construct an assessment or recommendation whose status says "approved": the status
only ever says what a human still has to do.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import Field, PositiveInt, StringConstraints, TypeAdapter, model_validator

from ops_lab.contracts.base import (
    ApprovalId,
    ArtifactId,
    ChangeId,
    CitationId,
    Contract,
    ControlId,
    FindingId,
    GenerationMode,
    LongText,
    MediumText,
    MessageId,
    QuestionId,
    Sha256Hex,
    ShortText,
    StaffId,
    WorkflowId,
)
from ops_lab.contracts.evidence import RetrievalRecord
from ops_lab.contracts.principals import principal_key
from ops_lab.errors import ControlledError

ArtifactKind = Literal[
    "proposal",
    "business_analysis",
    "risk_assessment",
    "consolidated_recommendation",
    "review_package",
    "decision_package",
    "retrieval_record",
]

RISK_ASSESSMENT_STATUS = "Pending Human Risk Review"
DECISION_STATUS = "Pending Human Decision"

Severity = Literal["low", "medium", "high", "critical"]
SEVERITY_ORDER: dict[str, int] = {"low": 1, "medium": 2, "high": 3, "critical": 4}


class ContractViolation(ValueError, ControlledError):
    """A structurally valid object breaks a cross-object contract rule."""


def _unique(values: tuple[str, ...], what: str) -> None:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        (duplicates if value in seen else seen).add(value)
    if duplicates:
        raise ValueError(f"duplicate {what}: {', '.join(sorted(duplicates))}")


class ArtifactRef(Contract):
    artifact_id: ArtifactId
    artifact_kind: ArtifactKind
    sha256: Sha256Hex


def _require_kind(ref: ArtifactRef | None, kind: str, field: str) -> None:
    if ref is not None and ref.artifact_kind != kind:
        raise ValueError(f"{field} must reference a {kind}, not a {ref.artifact_kind}")


# --------------------------------------------------------------------------------------
# Proposal (human-authored)
# --------------------------------------------------------------------------------------


class ProposedChange(Contract):
    change_id: ChangeId
    summary: ShortText
    detail: LongText | None = None


class ProcessChangeProposal(Contract):
    """A business process change submitted by a Business Manager."""

    artifact_kind: Literal["proposal"] = "proposal"
    title: ShortText
    process_area: Literal["motor_claims_intake"]
    problem_statement: LongText
    proposed_changes: tuple[ProposedChange, ...] = Field(min_length=1, max_length=10)
    expected_benefits: tuple[ShortText, ...] = Field(default=(), max_length=10)
    submitted_by: StaffId

    @model_validator(mode="after")
    def _check(self) -> ProcessChangeProposal:
        _unique(tuple(change.change_id for change in self.proposed_changes), "change IDs")
        return self

    @property
    def change_ids(self) -> tuple[str, ...]:
        return tuple(change.change_id for change in self.proposed_changes)


# --------------------------------------------------------------------------------------
# Business Operations Agent outputs
# --------------------------------------------------------------------------------------


class EvidencedStatement(Contract):
    statement: MediumText
    citations: tuple[CitationId, ...] = Field(default=(), max_length=6)


class ConsultationQuestionDraft(Contract):
    """A question the Business Agent wants the Risk Agent to answer."""

    question: MediumText
    rationale: MediumText | None = None


class BusinessAnalysis(Contract):
    artifact_kind: Literal["business_analysis"] = "business_analysis"
    summary: LongText
    intended_benefits: tuple[EvidencedStatement, ...] = Field(default=(), max_length=10)
    # The Risk consultation itself is mandatory (enforced by the workflow); these are the
    # agent's *additional* questions. The workflow always adds its own mandated question.
    consultation_questions: tuple[ConsultationQuestionDraft, ...] = Field(default=(), max_length=4)
    assumptions: tuple[MediumText, ...] = Field(default=(), max_length=10)
    # M3 additions (all optional, so M1/M2 artifacts still parse).
    drawbacks: tuple[EvidencedStatement, ...] = Field(default=(), max_length=10)
    uncertainties: tuple[MediumText, ...] = Field(default=(), max_length=10)
    # Written only by deterministic code (guardrails, fallbacks), never by the model.
    guardrail_notes: tuple[ShortText, ...] = Field(default=(), max_length=20)
    produced_by: GenerationMode
    status: Literal["Draft - Pending Risk Consultation"] = "Draft - Pending Risk Consultation"


class MitigationProposal(Contract):
    finding_id: FindingId
    response: MediumText


ChangePosition = Literal["proceed", "proceed_with_mitigation", "redesign", "withdraw"]


class ChangeRecommendation(Contract):
    """The Business Agent's revised position on one proposed change, after the risk findings.

    The workflow enforces the Enterprise Risk Management Policy severity scale (RMP-POLICY 5.1).
    A change affected by a *critical* finding can only be redesigned or withdrawn. A change
    affected by a *high* finding cannot simply proceed.
    """

    change_id: ChangeId
    position: ChangePosition
    rationale: MediumText
    finding_ids: tuple[FindingId, ...] = Field(default=(), max_length=20)


class ConsolidatedRecommendation(Contract):
    """The Business Agent's consolidated view, referencing every risk finding by ID.

    Findings are *referenced*, never copied or reworded: reviewers see the Risk Agent's
    original text from the referenced assessment artifact. The workflow checks that the
    set of referenced IDs equals the assessment's findings (no dropped, no invented IDs).
    """

    artifact_kind: Literal["consolidated_recommendation"] = "consolidated_recommendation"
    risk_assessment_ref: ArtifactRef
    summary: LongText
    benefits: tuple[EvidencedStatement, ...] = Field(default=(), max_length=10)
    risk_finding_ids: tuple[FindingId, ...] = Field(default=(), max_length=20)
    mitigation_proposals: tuple[MitigationProposal, ...] = Field(default=(), max_length=20)
    decision_requested: MediumText
    # M3 additions (optional).
    change_recommendations: tuple[ChangeRecommendation, ...] = Field(default=(), max_length=10)
    guardrail_notes: tuple[ShortText, ...] = Field(default=(), max_length=20)
    produced_by: GenerationMode
    status: Literal["Pending Human Decision"] = "Pending Human Decision"

    @model_validator(mode="after")
    def _check(self) -> ConsolidatedRecommendation:
        _require_kind(self.risk_assessment_ref, "risk_assessment", "risk_assessment_ref")
        _unique(self.risk_finding_ids, "risk finding IDs")
        unknown = sorted({m.finding_id for m in self.mitigation_proposals} - set(self.risk_finding_ids))
        if unknown:
            raise ValueError(f"mitigation proposals reference findings not in risk_finding_ids: {', '.join(unknown)}")
        _unique(tuple(c.change_id for c in self.change_recommendations), "change recommendations")
        unknown = sorted({f for c in self.change_recommendations for f in c.finding_ids} - set(self.risk_finding_ids))
        if unknown:
            raise ValueError(f"change recommendations reference findings not in risk_finding_ids: {', '.join(unknown)}")
        return self


# --------------------------------------------------------------------------------------
# Risk & Compliance Agent output
# --------------------------------------------------------------------------------------


class EvidenceQuote(Contract):
    """A short passage copied from a cited section. Code verifies it appears there verbatim.

    Quotes are the *verified evidence* part of a finding. The description, the severity
    rationale and the mitigations are the model's own reasoning and suggestions.
    """

    citation_id: CitationId
    quote: Annotated[str, StringConstraints(strip_whitespace=True, min_length=12, max_length=400)]


DraftKey = Annotated[str, StringConstraints(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,15}$")]
ControlEffectKind = Literal["removed", "bypassed", "materially_weakened", "partly_weakened", "not_weakened"]


class ControlEffect(Contract):
    """How one proposed change affects one control, as the Risk Agent classified it (M7).

    This is the model's judgement, kept so a reviewer can check it. Its citations are verified
    like every other citation (retrieved, in force, readable), and its rationale is screened
    like every other text, but a valid citation does not show that the effect is right.
    ``basis`` is the model's own claim: ``stated_in_source`` when a cited section says what this
    kind of change does to the control, otherwise ``inferred``.
    """

    change_id: ChangeId
    control_id: ControlId
    effect: ControlEffectKind
    basis: Literal["stated_in_source", "inferred"]
    rationale: MediumText
    citations: tuple[CitationId, ...] = Field(min_length=1, max_length=4)


class RiskFinding(Contract):
    finding_id: FindingId
    title: ShortText
    description: LongText
    affected_change_ids: tuple[ChangeId, ...] = Field(min_length=1, max_length=10)
    # Evidence is mandatory: at least one control and one cited guidance section.
    control_ids: tuple[ControlId, ...] = Field(min_length=1, max_length=6)
    citations: tuple[CitationId, ...] = Field(min_length=1, max_length=6)
    severity: Severity
    severity_rationale: MediumText
    suggested_mitigations: tuple[MediumText, ...] = Field(default=(), max_length=5)
    # M3: verbatim quotes from the cited sections (verified by code; optional).
    evidence: tuple[EvidenceQuote, ...] = Field(default=(), max_length=6)
    # M7: one effect per (change, control) pair the finding asserts, and the model's own rating
    # when code raised it to the RMP-POLICY 5.1 minimum. Both are empty in older artifacts.
    control_effects: tuple[ControlEffect, ...] = Field(default=(), max_length=60)
    model_severity: Severity | None = None
    # M7: the model's stable draft key (e.g. F3) for audit: transcripts and repair messages cite it.
    # The finding's identity in the workflow stays ``finding_id``. Absent in older artifacts.
    draft_key: DraftKey | None = None

    @model_validator(mode="after")
    def _check(self) -> RiskFinding:
        uncited = sorted({q.citation_id for q in self.evidence} - set(self.citations))
        if uncited:
            raise ValueError(f"evidence quotes must come from the finding's citations: {', '.join(uncited)}")
        if self.control_effects:
            pairs = [(e.change_id, e.control_id) for e in self.control_effects]
            _unique(tuple(f"{c}/{k}" for c, k in pairs), "control effects")
            asserted = {(c, k) for c in self.affected_change_ids for k in self.control_ids}
            if set(pairs) != asserted:
                raise ValueError("control effects must cover exactly the finding's change and control pairs")
        if self.model_severity is not None and SEVERITY_ORDER[self.model_severity] >= SEVERITY_ORDER[self.severity]:
            raise ValueError("model_severity is recorded only when code raised the rating above it")
        return self


class NoFindingChange(Contract):
    """An explicit, evidenced conclusion that a change in scope weakens no control (M3).

    Coverage rule: a consultation is complete only when every change in scope has a finding
    or one of these. Silence about a change is never read as "no risk".
    """

    change_id: ChangeId
    rationale: MediumText
    citations: tuple[CitationId, ...] = Field(min_length=1, max_length=4)


class QuestionResponse(Contract):
    question_id: QuestionId
    answer: LongText
    finding_ids: tuple[FindingId, ...] = Field(default=(), max_length=20)


class RiskAssessment(Contract):
    """Evidence-backed findings for one consultation request.

    ``completeness`` is part of the content, so a partial assessment can never be presented
    as a complete one. A ``complete`` assessment must have been produced by the model and
    must either report findings or explain why there are none.
    """

    artifact_kind: Literal["risk_assessment"] = "risk_assessment"
    consultation_request_id: MessageId
    findings: tuple[RiskFinding, ...] = Field(default=(), max_length=20)
    question_responses: tuple[QuestionResponse, ...] = Field(default=(), max_length=5)
    no_material_findings_rationale: MediumText | None = None
    open_questions: tuple[MediumText, ...] = Field(default=(), max_length=10)
    limitations: tuple[MediumText, ...] = Field(default=(), max_length=10)
    # M3: ideas the model offers without retrieved evidence, kept apart from findings.
    model_suggestions: tuple[MediumText, ...] = Field(default=(), max_length=10)
    # M3: changes in scope concluded to have no material control weakness, with evidence.
    no_finding_changes: tuple[NoFindingChange, ...] = Field(default=(), max_length=10)
    # Written only by deterministic code (guardrails, fallbacks), never by the model.
    guardrail_notes: tuple[ShortText, ...] = Field(default=(), max_length=20)
    completeness: Literal["complete", "incomplete"]
    produced_by: GenerationMode
    status: Literal["Pending Human Risk Review"] = "Pending Human Risk Review"

    @model_validator(mode="after")
    def _check(self) -> RiskAssessment:
        _unique(self.finding_ids, "finding IDs")
        _unique(tuple(f.draft_key for f in self.findings if f.draft_key), "draft finding keys")
        _unique(tuple(r.question_id for r in self.question_responses), "question responses")
        referenced = {fid for response in self.question_responses for fid in response.finding_ids}
        unknown = sorted(referenced - set(self.finding_ids))
        if unknown:
            raise ValueError(f"question responses reference unknown findings: {', '.join(unknown)}")
        _unique(tuple(c.change_id for c in self.no_finding_changes), "no-finding changes")
        contradictory = sorted({c.change_id for c in self.no_finding_changes}
                               & {change for finding in self.findings for change in finding.affected_change_ids})
        if contradictory:
            raise ValueError(f"changes cannot have findings and a no-finding conclusion: {', '.join(contradictory)}")
        if self.findings and self.no_material_findings_rationale:
            raise ValueError("no_material_findings_rationale must be empty when findings are reported")
        if self.completeness == "complete":
            if self.produced_by != "model":
                raise ValueError("a deterministic fallback assessment cannot be marked complete")
            if not self.findings and not self.no_material_findings_rationale:
                raise ValueError("a complete assessment needs findings or a no-material-findings rationale")
            if not self.question_responses:
                raise ValueError("a complete assessment must answer the consultation questions")
        return self

    @property
    def finding_ids(self) -> tuple[str, ...]:
        return tuple(finding.finding_id for finding in self.findings)

    @property
    def highest_severity(self) -> str | None:
        if not self.findings:
            return None
        return max((finding.severity for finding in self.findings), key=SEVERITY_ORDER.__getitem__)


# --------------------------------------------------------------------------------------
# Review packages (system-assembled; what a human approves)
# --------------------------------------------------------------------------------------


class ReviewPackage(Contract):
    """Everything the Risk Officer reviews, pinned by hash. Its hash is what they approve."""

    artifact_kind: Literal["review_package"] = "review_package"
    workflow_id: WorkflowId
    revision: PositiveInt
    proposal_ref: ArtifactRef
    analysis_ref: ArtifactRef
    risk_assessment_ref: ArtifactRef
    recommendation_ref: ArtifactRef
    consultation_response_id: MessageId
    # Only a completed consultation can ever be packaged for review.
    consultation_outcome: Literal["completed"] = "completed"
    risk_finding_ids: tuple[FindingId, ...] = Field(default=(), max_length=20)
    highest_severity: Severity | None = None
    # M2: the retrieval records (one per agent step) behind the analysis, the assessment and
    # the consolidation. They are pinned by hash, so the evidence trail is part of what is reviewed.
    evidence_refs: tuple[ArtifactRef, ...] = Field(default=(), max_length=10)
    status: Literal["Pending Human Risk Review"] = "Pending Human Risk Review"

    @model_validator(mode="after")
    def _check(self) -> ReviewPackage:
        _require_kind(self.proposal_ref, "proposal", "proposal_ref")
        _require_kind(self.analysis_ref, "business_analysis", "analysis_ref")
        _require_kind(self.risk_assessment_ref, "risk_assessment", "risk_assessment_ref")
        _require_kind(self.recommendation_ref, "consolidated_recommendation", "recommendation_ref")
        for ref in self.evidence_refs:
            _require_kind(ref, "retrieval_record", "evidence_refs")
        return self


class DecisionPackage(Contract):
    """What the Business Approver reviews: the review package plus the Risk Officer's decision."""

    artifact_kind: Literal["decision_package"] = "decision_package"
    workflow_id: WorkflowId
    revision: PositiveInt
    review_package_ref: ArtifactRef
    risk_approval_id: ApprovalId
    risk_decision: Literal["accept", "accept_with_conditions"]
    risk_conditions: tuple[MediumText, ...] = Field(default=(), max_length=10)
    risk_reviewer_id: StaffId
    status: Literal["Pending Human Decision"] = "Pending Human Decision"

    @model_validator(mode="after")
    def _check(self) -> DecisionPackage:
        _require_kind(self.review_package_ref, "review_package", "review_package_ref")
        if self.risk_decision == "accept_with_conditions" and not self.risk_conditions:
            raise ValueError("accept_with_conditions requires the risk conditions")
        return self


ArtifactContent = Annotated[
    (
        ProcessChangeProposal
        | BusinessAnalysis
        | RiskAssessment
        | ConsolidatedRecommendation
        | ReviewPackage
        | DecisionPackage
        | RetrievalRecord
    ),
    Field(discriminator="artifact_kind"),
]
ARTIFACT_ADAPTER: TypeAdapter[ArtifactContent] = TypeAdapter(ArtifactContent)

# The one principal (pattern) allowed to produce each kind of artifact.
ARTIFACT_PRODUCERS: dict[str, str] = {
    "proposal": "human:*",
    "business_analysis": "agent:business-operations",
    "risk_assessment": "agent:risk-compliance",
    "consolidated_recommendation": "agent:business-operations",
    "review_package": "system:orchestrator",
    "decision_package": "system:approval-service",
    "retrieval_record": "system:orchestrator",
}


def check_artifact_producer(kind: str, producer: object) -> None:
    allowed = ARTIFACT_PRODUCERS.get(kind)
    if allowed is None:
        raise ContractViolation(f"unknown artifact kind {kind!r}")
    key = principal_key(producer)  # type: ignore[arg-type]
    if allowed.endswith(":*"):
        ok = key.startswith(allowed[:-1])
    else:
        ok = key == allowed
    if not ok:
        raise ContractViolation(f"{key} may not produce a {kind} artifact (only {allowed})")
