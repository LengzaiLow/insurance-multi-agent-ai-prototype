"""The claim-review report: the structured, validated output shown to a claims officer.

Every item records where it came from in ``source``:

* ``claim_record``        - copied from the claim as lodged (claimant statements are unverified)
* ``deterministic_check`` - produced by Python rules (validation findings, templates)
* ``policy_document``     - verbatim fictional policy wording, with a citation
* ``model_suggestion``    - written by the local LLM and passed through guardrails

The status field is a ``Literal`` with exactly one allowed value. A report with any status
other than "Human Review Required" cannot be constructed, whatever the model writes.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

REVIEW_STATUS = "Human Review Required"
DISCLAIMER = (
    "Preliminary, AI-assisted preparation for a human claims officer. This report is not a coverage, "
    "liability or payment decision, and the assistant cannot make one. All claims, people and policy "
    "wording are fictional."
)

Source = Literal["claim_record", "deterministic_check", "policy_document", "model_suggestion"]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class SuppliedField(_Frozen):
    field_path: str
    label: str
    value: str


class ClaimantStatement(_Frozen):
    field_path: str
    label: str
    text: str
    note: str | None = None
    source: Source = "claim_record"


class DataIssue(_Frozen):
    field_path: str
    label: str
    status: str
    requirement: str
    rule_id: str
    detail: str
    source: Source = "deterministic_check"


class PolicyExtract(_Frozen):
    citation_id: str
    title: str
    part_title: str
    text: str
    source_file: str
    line: int
    retrieved_by: Literal["model_search", "standard_search"]
    source: Source = "policy_document"


class Observation(_Frozen):
    statement: str
    citations: list[str]
    source: Source = "model_suggestion"


class ReportItem(_Frozen):
    text: str
    source: Source


class FollowUpQuestion(_Frozen):
    question: str
    reason: str
    source: Source
    related_field: str | None = None


class SafetyFlag(_Frozen):
    kind: str  # e.g. prompt_injection_withheld, decision_language_removed, llm_unavailable
    detail: str
    location: str | None = None


class GuardrailStats(_Frozen):
    draft_items: int = 0
    removed_decision_language: int = 0
    removed_injection_echo: int = 0
    removed_unsupported_values: int = 0
    removed_invalid_citations: int = 0
    citations_total: int = 0
    citations_valid: int = 0
    summary_replaced: bool = False

    @property
    def items_removed(self) -> int:
        return (self.removed_decision_language + self.removed_injection_echo
                + self.removed_unsupported_values + self.removed_invalid_citations)


class GenerationInfo(_Frozen):
    requested_mode: Literal["llm", "deterministic"]
    mode: Literal["llm_assisted", "deterministic"]
    fallback_reason: str | None = None
    model: str | None = None
    prompt_version: str | None = None
    temperature: float | None = None
    seed: int | None = None
    num_ctx: int | None = None
    think: bool | None = None
    stop_reason: str | None = None
    draft_attempts: int = 0
    llm_calls: int = 0
    llm_time_ms: float = 0.0
    total_time_ms: float = 0.0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    guardrails: GuardrailStats = Field(default_factory=GuardrailStats)


class ClaimReviewReport(_Frozen):
    report_id: str
    generated_at: datetime
    status: Literal["Human Review Required"] = REVIEW_STATUS
    claim_id: str
    assessment_date: date
    policy: str | None
    incident_type: str | None
    summary: str
    summary_source: Source
    data_complete: bool
    supplied_information: list[SuppliedField]
    claimant_statements: list[ClaimantStatement]
    missing_information: list[DataIssue]
    invalid_information: list[DataIssue]
    unrecognised_fields: list[str]
    policy_extracts: list[PolicyExtract]
    observations: list[Observation]
    uncertainties: list[ReportItem]
    follow_up_questions: list[FollowUpQuestion]
    recommended_next_steps: list[ReportItem]
    safety_flags: list[SafetyFlag]
    generation: GenerationInfo
    disclaimer: str = DISCLAIMER
