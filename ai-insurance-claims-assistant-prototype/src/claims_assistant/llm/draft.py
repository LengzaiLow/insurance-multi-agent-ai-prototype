"""The structured draft the model writes at the end of a review.

This is deliberately small: an 8B model is more reliable with a short schema. The draft is
**not** the final report. Milestone 4's report builder merges it with deterministic facts
(missing fields, retrieved clauses) after guardrail checks, and fixes the status to
"Human Review Required".

Validation is lenient about *size* (over-long lists and strings are trimmed, because small
models often overrun) but strict about *shape* (wrong types fail and trigger a retry).
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

MAX_ITEMS = 8
MAX_TEXT = 600


def _trim(text: str, limit: int = MAX_TEXT) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


class DraftObservation(BaseModel):
    model_config = ConfigDict(extra="ignore")

    statement: str = Field(description="What the officer may want to consider, based only on clause text.")
    citations: list[str] = Field(default_factory=list, description="citation_id values, e.g. FMI-COMP@2025.1#3.3")

    @field_validator("statement")
    @classmethod
    def _trim_statement(cls, value: str) -> str:
        return _trim(value)

    @field_validator("citations")
    @classmethod
    def _limit_citations(cls, value: list[str]) -> list[str]:
        return [item.strip() for item in value[:4]]


class DraftQuestion(BaseModel):
    model_config = ConfigDict(extra="ignore")

    question: str
    reason: str = ""

    @field_validator("question", "reason")
    @classmethod
    def _trim_text(cls, value: str) -> str:
        return _trim(value, 300)


class ReportDraft(BaseModel):
    """What the model is asked to produce (sent to Ollama as a JSON schema)."""

    model_config = ConfigDict(extra="ignore")

    summary: str
    policy_observations: list[DraftObservation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    follow_up_questions: list[DraftQuestion] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)

    @field_validator("summary")
    @classmethod
    def _trim_summary(cls, value: str) -> str:
        return _trim(value, 1200)

    @field_validator("policy_observations", "follow_up_questions", "uncertainties", "recommended_next_steps",
                     mode="before")
    @classmethod
    def _limit_items(cls, value: Any) -> Any:
        return value[:MAX_ITEMS] if isinstance(value, list) else value

    @field_validator("uncertainties", "recommended_next_steps")
    @classmethod
    def _trim_items(cls, value: list[str]) -> list[str]:
        return [_trim(item, 400) for item in value if item.strip()]


def report_json_schema() -> dict[str, Any]:
    """JSON schema passed to Ollama's ``format`` parameter (structured outputs)."""
    return ReportDraft.model_json_schema()
