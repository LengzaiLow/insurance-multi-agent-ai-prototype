"""Shared base model and constrained types for every contract.

All contracts are immutable (``frozen``), reject unknown fields (``extra="forbid"``) and
use tuples rather than lists, so a validated object cannot be changed afterwards. Text
fields have upper bounds so a misbehaving model cannot flood the store or a reviewer.

Regexes use ``[0-9]`` rather than ``\\d``, which would also match non-ASCII digits.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, StringConstraints


class Contract(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", str_strip_whitespace=True)


def _pattern(regex: str) -> type[str]:
    return Annotated[str, StringConstraints(strip_whitespace=True, pattern=regex)]  # type: ignore[return-value]


ShortText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=300)]
MediumText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1500)]
LongText = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=6000)]

StaffId = _pattern(r"^STF-[0-9]{3}$")
WorkflowId = _pattern(r"^WF-[0-9]{4,6}$")
MessageId = _pattern(r"^MSG-[0-9A-F]{12}$")
ArtifactId = _pattern(r"^ART-[0-9A-F]{12}$")
ApprovalId = _pattern(r"^APR-[0-9A-F]{12}$")
Sha256Hex = _pattern(r"^[0-9a-f]{64}$")
ChangeId = _pattern(r"^CHG-[0-9]{1,2}$")
QuestionId = _pattern(r"^Q-[0-9]{1,2}$")
FindingId = _pattern(r"^RF-[0-9]{1,2}$")
# Control catalogue IDs, e.g. CTL-INTAKE-03. Existence is checked against the catalogue in M2.
ControlId = _pattern(r"^CTL-[A-Z]{2,10}-[0-9]{2,3}$")
# DOC-ID@VERSION#SECTION, e.g. RCS-CLAIMS-INTAKE@2026.1#3.2 (also matches v1's FMI-COMP@2025.1#3.3).
CitationId = _pattern(r"^[A-Z]{2,8}(-[A-Z]{2,12}){0,3}@[0-9]{4}\.[0-9]{1,2}#[0-9]{1,2}(\.[0-9]{1,2}){0,2}$")
# v1 claims assistant identifiers.
ClaimId = _pattern(r"^CLM-[0-9]{4}$")
ReportId = _pattern(r"^RVW-[0-9A-F]{10}$")
StateName = _pattern(r"^[a-z][a-z_]{2,40}$")

Role = Literal["business_manager", "business_approver", "risk_reviewer", "ai_operator"]
ROLES: tuple[str, ...] = ("business_manager", "business_approver", "risk_reviewer", "ai_operator")

# Who produced an artifact: a real model run, or a rules-only fallback when the model was
# unavailable or its draft was unusable. A fallback can never count as a complete assessment.
GenerationMode = Literal["model", "deterministic_fallback"]
