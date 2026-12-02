"""What the model is asked to write: small, flat JSON drafts (sent to Ollama as JSON schemas).

A draft is **not** the output contract. Agent code converts it into the frozen contract
(``BusinessAnalysis``, ``RiskAssessment``, ``ConsolidatedRecommendation``). Code, not the
model, sets every field that must not be model-controlled:

* ``produced_by`` and ``completeness``;
* finding IDs, and the consultation request ID;
* the full list of risk finding IDs in a consolidation;
* each change recommendation's affected findings.

Validation follows the v1 lesson for 8B models:

* **strict about shape:** types, enumerations and required fields. A wrong shape fails and
  triggers a repair turn;
* **lenient about text size:** over-long text is trimmed, because small models often overrun;
* **never silent about list size (M7):** lists are never trimmed. A list longer than the stored
  contract can hold is rejected with a repair message naming the limit, because dropping a
  finding, an affected change or a no-finding record silently could hide a risk. The limits are
  enforced in validation, not in the JSON schema, so constrained decoding never cuts a list off.

The contracts then validate everything strictly.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationInfo, field_validator, model_validator


def trim(text: str, limit: int) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class Draft(BaseModel):
    model_config = ConfigDict(extra="ignore")


def _at_most(value: Any, limit: int) -> Any:
    """Reject, never drop, list items beyond what the stored contract can hold."""
    if isinstance(value, list) and len(value) > limit:
        raise ValueError(f"at most {limit} items are supported here and you wrote {len(value)}; merge related items "
                         "or remove the least important ones (nothing is dropped silently)")
    return value


def _ids(value: Any, limit: int) -> Any:
    value = _at_most(value, limit)
    return [str(x).strip() for x in value] if isinstance(value, list) else value


class StatementDraft(Draft):
    statement: str = Field(description="One sentence, based only on retrieved documents.")
    citations: list[str] = Field(default_factory=list, description="citation_id values from your tool results")

    @field_validator("statement")
    @classmethod
    def _t(cls, v: str) -> str:
        return trim(v, 800)

    @field_validator("citations", mode="before")
    @classmethod
    def _c(cls, v: Any) -> Any:
        return _ids(v, 6)


class QuestionDraft(Draft):
    question: str
    rationale: str = ""

    @field_validator("question", "rationale")
    @classmethod
    def _t(cls, v: str) -> str:
        return trim(v, 500)


class AnalysisDraft(Draft):
    """Business Operations Agent: analysis of a proposal."""

    summary: str = Field(description="3 to 5 neutral sentences: the problem, the proposed changes, the evidence.")
    benefits: list[StatementDraft] = Field(default_factory=list, description="Expected benefits, each with citations")
    drawbacks: list[StatementDraft] = Field(default_factory=list, description="Possible drawbacks or costs")
    assumptions: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    consultation_questions: list[QuestionDraft] = Field(default_factory=list, description="Up to 4 questions for Risk")

    @field_validator("summary")
    @classmethod
    def _s(cls, v: str) -> str:
        return trim(v, 2000)

    @field_validator("benefits", "drawbacks", "consultation_questions", "assumptions", "uncertainties", mode="before")
    @classmethod
    def _l(cls, v: Any, info: ValidationInfo) -> Any:
        return _at_most(v, 4 if info.field_name == "consultation_questions" else 10)

    @field_validator("assumptions", "uncertainties")
    @classmethod
    def _items(cls, v: list[str]) -> list[str]:
        return [trim(x, 500) for x in v if str(x).strip()]


class QuoteDraft(Draft):
    citation_id: str
    quote: str = Field(description="A sentence copied exactly from that section")

    @field_validator("quote")
    @classmethod
    def _q(cls, v: str) -> str:
        return trim(v, 400)


class ControlEffectDraft(Draft):
    """How the finding's change affects one control (M7). Code applies RMP-POLICY 5.1 to it.

    The change is the finding's ``change_id`` (stage 2B), so an effect names only its control.
    """

    control_id: str
    effect: Literal["removed", "bypassed", "materially_weakened", "partly_weakened", "not_weakened"]
    basis: Literal["stated_in_source", "inferred"] = Field(
        description="stated_in_source only if a section you retrieved says what this kind of change does to the "
                    "control; otherwise inferred")
    rationale: str = Field(description="One or two sentences: why the change has this effect on the control")
    # Required in the schema (no default): Ollama's constrained decoding lets qwen3:8b skip optional
    # nested lists, and in the first smoke runs it always did.
    citations: list[str] = Field(description="citation_id values supporting this effect")

    @field_validator("control_id", mode="before")
    @classmethod
    def _id(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v

    @field_validator("rationale")
    @classmethod
    def _r(cls, v: str) -> str:
        return trim(v, 600)

    @field_validator("citations", mode="before")
    @classmethod
    def _c(cls, v: Any) -> Any:
        return _ids(v, 4)


class FindingDraft(Draft):
    # M7: a stable label that answers cite and repairs keep; code maps it to RF-n (required, so
    # constrained decoding always writes it).
    key: str = Field(description="A short unique label such as F1. Keep it in every repair; never renumber keys "
                                 "or give an old key to a different finding")
    title: str
    description: str
    # M7 stage 2B: exactly one change per finding, as a scalar, so the schema itself cannot express a
    # grouped finding. A risk affecting several changes is several findings, each with its own key.
    change_id: str = Field(description="The one CHG-n change this finding concerns, from the consultation scope")
    control_ids: list[str] = Field(description="CTL-... IDs that appeared in your tool results")
    citations: list[str] = Field(description="citation_id values from your tool results")
    evidence_quotes: list[QuoteDraft] = Field(default_factory=list)
    # Required, with at least one item: an optional list was never written by qwen3:8b under
    # Ollama's constrained decoding (M7 smoke runs: 0 of 12 drafts), so every draft fell back.
    control_effects: list[ControlEffectDraft] = Field(
        min_length=1, description="Exactly one item for each of this finding's control_ids")
    severity: Literal["low", "medium", "high", "critical"]
    severity_rationale: str
    suggested_mitigations: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _one_change(cls, data: Any) -> Any:
        # Extra keys are otherwise ignored, so a grouped finding or an effect naming another change is
        # rejected explicitly rather than silently narrowed to one change.
        if isinstance(data, dict):
            if "affected_change_ids" in data:
                raise ValueError("a finding concerns exactly one change: write change_id with one CHG-n and write a "
                                 "separate finding for each other change the risk concerns (affected_change_ids "
                                 "is not accepted)")
            change = str(data.get("change_id", "")).strip()
            for item in data.get("control_effects") or []:
                if isinstance(item, dict) and "change_id" in item and str(item["change_id"]).strip() != change:
                    raise ValueError("control_effects belong to the finding's change_id; an effect cannot name another "
                                     "change, so write a separate finding for it")
        return data

    @field_validator("key", "change_id", mode="before")
    @classmethod
    def _key(cls, v: Any) -> Any:
        return v.strip() if isinstance(v, str) else v

    @field_validator("title")
    @classmethod
    def _title(cls, v: str) -> str:
        return trim(v, 200)

    @field_validator("description")
    @classmethod
    def _desc(cls, v: str) -> str:
        return trim(v, 2000)

    @field_validator("severity_rationale")
    @classmethod
    def _rat(cls, v: str) -> str:
        return trim(v, 800)

    @field_validator("control_ids", "citations", mode="before")
    @classmethod
    def _id_lists(cls, v: Any) -> Any:
        return _ids(v, 6)

    @field_validator("evidence_quotes", "suggested_mitigations", mode="before")
    @classmethod
    def _l(cls, v: Any, info: ValidationInfo) -> Any:
        return _at_most(v, 6 if info.field_name == "evidence_quotes" else 5)

    @field_validator("control_effects", mode="before")
    @classmethod
    def _e(cls, v: Any) -> Any:
        return _at_most(v, 60)

    @field_validator("suggested_mitigations")
    @classmethod
    def _m(cls, v: list[str]) -> list[str]:
        return [trim(x, 500) for x in v if str(x).strip()]


class AnswerDraft(Draft):
    question_id: str
    answer: str
    # M7: keys, not list positions, so removing or reordering findings cannot re-target an answer.
    finding_keys: list[str] = Field(description="Keys of the findings this answer relies on (may be empty)")

    @field_validator("answer")
    @classmethod
    def _a(cls, v: str) -> str:
        return trim(v, 1500)

    @field_validator("finding_keys", mode="before")
    @classmethod
    def _k(cls, v: Any) -> Any:
        return _ids(v, 20)


class NoFindingDraft(Draft):
    change_id: str
    reason: str = Field(description="Why this change weakens no control, based on retrieved guidance")
    citations: list[str] = Field(default_factory=list, description="citation_id values supporting the reason")

    @field_validator("reason")
    @classmethod
    def _r(cls, v: str) -> str:
        return trim(v, 800)

    @field_validator("citations", mode="before")
    @classmethod
    def _c(cls, v: Any) -> Any:
        return _ids(v, 4)


class RiskDraft(Draft):
    """Risk & Compliance Agent: assessment of a consultation request."""

    evidence_sufficient: bool = Field(description="false if the retrieved guidance was not enough to answer")
    findings: list[FindingDraft] = Field(default_factory=list)
    changes_without_findings: list[NoFindingDraft] = Field(
        default_factory=list, description="Each change in scope with no control weakness, with evidence")
    answers: list[AnswerDraft] = Field(default_factory=list, description="One answer per consultation question")
    no_material_findings_rationale: str = Field(default="", description="Only when there are no findings")
    open_questions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    model_suggestions: list[str] = Field(default_factory=list,
                                         description="Your own ideas that are NOT backed by retrieved evidence")

    @field_validator("findings", "changes_without_findings", mode="before")
    @classmethod
    def _f(cls, v: Any, info: ValidationInfo) -> Any:
        return _at_most(v, 20 if info.field_name == "findings" else 10)

    @field_validator("answers", "open_questions", "limitations", "model_suggestions", mode="before")
    @classmethod
    def _l(cls, v: Any, info: ValidationInfo) -> Any:
        return _at_most(v, 5 if info.field_name == "answers" else 10)

    @field_validator("open_questions", "limitations", "model_suggestions")
    @classmethod
    def _items(cls, v: list[str]) -> list[str]:
        return [trim(x, 500) for x in v if str(x).strip()]

    @field_validator("no_material_findings_rationale")
    @classmethod
    def _r(cls, v: str) -> str:
        return trim(v, 800)


class FindingResponseDraft(Draft):
    finding_id: str
    response: str = Field(description="How the business would address this finding")

    @field_validator("response")
    @classmethod
    def _r(cls, v: str) -> str:
        return trim(v, 800)


class ChangePositionDraft(Draft):
    change_id: str
    position: Literal["proceed", "proceed_with_mitigation", "redesign", "withdraw"]
    rationale: str

    @field_validator("rationale")
    @classmethod
    def _r(cls, v: str) -> str:
        return trim(v, 800)


class ConsolidationDraft(Draft):
    """Business Operations Agent: revised recommendation after the risk findings."""

    summary: str
    benefits: list[StatementDraft] = Field(default_factory=list)
    finding_responses: list[FindingResponseDraft] = Field(default_factory=list, description="One per risk finding")
    change_positions: list[ChangePositionDraft] = Field(default_factory=list, description="One per proposed change")
    decision_requested: str = Field(description="The decision the human Business Approver is asked to make")

    @field_validator("summary")
    @classmethod
    def _s(cls, v: str) -> str:
        return trim(v, 2000)

    @field_validator("decision_requested")
    @classmethod
    def _d(cls, v: str) -> str:
        return trim(v, 800)

    @field_validator("benefits", mode="before")
    @classmethod
    def _b(cls, v: Any) -> Any:
        return _at_most(v, 10)

    @field_validator("finding_responses", "change_positions", mode="before")
    @classmethod
    def _l(cls, v: Any, info: ValidationInfo) -> Any:
        return _at_most(v, 20 if info.field_name == "finding_responses" else 10)
