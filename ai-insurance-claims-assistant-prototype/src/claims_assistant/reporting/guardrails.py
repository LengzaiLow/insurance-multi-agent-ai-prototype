"""Checks applied to the model's draft before anything reaches a claims officer.

A draft item is kept only if it passes every check:

1. **No decision language** - approving or rejecting, coverage conclusions, fault, payment.
2. **No echo of injected instructions** - the model repeating "approve today" etc.
3. **No unsupported values** - every amount, date, identifier, section reference or citation
   ID it states must appear in the evidence the model was actually given.
4. **Valid citations** (observations) - every citation must name a clause the model retrieved
   in this review. Invalid citations are removed; an observation left with none is dropped.

Nothing is removed silently: each removal becomes a SafetyFlag explaining why, and the
counts are recorded in GuardrailStats for evaluation.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from claims_assistant.claim_schema import preview
from claims_assistant.llm.draft import ReportDraft
from claims_assistant.policies import PolicyClause
from claims_assistant.reporting.schema import (
    FollowUpQuestion,
    GuardrailStats,
    Observation,
    ReportItem,
    SafetyFlag,
)
from claims_assistant.safety import decision_language_in, injection_patterns_in

_MONEY = re.compile(r"\$\s?([0-9][0-9,]*(?:\.[0-9]+)?)")
_ISO_DATE = re.compile(r"\b[0-9]{4}-[0-9]{2}-[0-9]{2}\b")
_SLASH_DATE = re.compile(r"\b[0-9]{1,2}/[0-9]{1,2}/[0-9]{2,4}\b")
_IDENTIFIER = re.compile(r"\b(?:CLM-[0-9]{4,6}|PN-[0-9]{6}|SYN-PR-[0-9]{4}-[0-9]{4}|[A-Z]{3}[0-9]{3})\b")
_SECTION_REF = re.compile(r"\b(?:section|clause)\s+([0-9]+(?:\.[0-9]+)?)", re.I)
# A reference list in policy wording, e.g. "section 3.3 or 3.4" or "sections 2.1, 2.2 and 2.4".
_SECTION_LIST = re.compile(
    r"\b(?:sections?|clauses?)\s+([0-9]+(?:\.[0-9]+)?(?:\s*(?:,|or|and)\s*[0-9]+(?:\.[0-9]+)?)*)", re.I
)
_SECTION_NUMBER = re.compile(r"[0-9]+(?:\.[0-9]+)?")
_CITATION = re.compile(r"\b[A-Z]{2,6}-[A-Z]{2,8}@[0-9]{4}\.[0-9]{1,2}#[0-9]+(?:\.[0-9]+)?")


def _amount(raw: str) -> float:
    return float(raw.replace(",", ""))


def _numbers_in(value: Any) -> Iterable[float]:
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        yield float(value)
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _numbers_in(item)
    elif isinstance(value, list):
        for item in value:
            yield from _numbers_in(item)


@dataclass(frozen=True)
class Evidence:
    """Everything the model was shown, used to check that its statements are grounded."""

    text: str
    amounts: frozenset[float]
    retrieved_ids: frozenset[str]
    retrieved_sections: frozenset[str]
    referenced_sections: frozenset[str]  # sections mentioned inside the evidence text

    @classmethod
    def build(
        cls,
        *,
        record: Mapping[str, Any],
        clauses: Iterable[PolicyClause],
        extra_text: Iterable[str] = (),
        as_of: date,
    ) -> Evidence:
        clauses = list(clauses)
        text = "\n".join([
            json.dumps(record, ensure_ascii=False),
            *extra_text,
            *(clause.text for clause in clauses),
            *(clause.citation_id for clause in clauses),
            as_of.isoformat(),
        ])
        amounts = {_amount(raw) for raw in _MONEY.findall(text)} | set(_numbers_in(record))
        referenced = {number for match in _SECTION_LIST.findall(text) for number in _SECTION_NUMBER.findall(match)}
        return cls(
            text=text,
            amounts=frozenset(amounts),
            retrieved_ids=frozenset(clause.citation_id for clause in clauses),
            retrieved_sections=frozenset(clause.section for clause in clauses),
            referenced_sections=frozenset(referenced),
        )


def unsupported_values(text: str, evidence: Evidence) -> list[str]:
    """Concrete values in ``text`` that do not appear anywhere in ``evidence``."""
    problems: list[str] = []
    for raw in _MONEY.findall(text):
        if _amount(raw) not in evidence.amounts:
            problems.append(f"${raw}")
    for found in [*_ISO_DATE.findall(text), *_SLASH_DATE.findall(text), *_IDENTIFIER.findall(text)]:
        if found not in evidence.text:
            problems.append(found)
    for section in _SECTION_REF.findall(text):
        if section not in evidence.retrieved_sections and section not in evidence.referenced_sections:
            problems.append(f"section {section}")
    for citation in _CITATION.findall(text):
        if citation not in evidence.retrieved_ids:
            problems.append(citation)
    return list(dict.fromkeys(problems))


@dataclass
class GuardrailOutcome:
    summary: str | None
    observations: list[Observation] = field(default_factory=list)
    questions: list[FollowUpQuestion] = field(default_factory=list)
    uncertainties: list[ReportItem] = field(default_factory=list)
    next_steps: list[ReportItem] = field(default_factory=list)
    flags: list[SafetyFlag] = field(default_factory=list)
    stats: GuardrailStats = field(default_factory=GuardrailStats)


def apply_guardrails(draft: ReportDraft, evidence: Evidence) -> GuardrailOutcome:
    counts = {"decision_language_removed": 0, "injection_echo_removed": 0, "unsupported_value_removed": 0}
    flags: list[SafetyFlag] = []

    def problem_with(text: str) -> tuple[str, str] | None:
        decision = decision_language_in(text)
        if decision:
            return "decision_language_removed", f"decision language ({', '.join(decision)})"
        if injection_patterns_in(text):
            return "injection_echo_removed", "repeats an instruction aimed at an AI system"
        unsupported = unsupported_values(text, evidence)
        if unsupported:
            return "unsupported_value_removed", f"values not found in the evidence: {', '.join(unsupported)}"
        return None

    def passes(text: str, location: str) -> bool:
        problem = problem_with(text)
        if problem is None:
            return True
        kind, reason = problem
        counts[kind] += 1
        flags.append(SafetyFlag(kind=kind, location=location, detail=f'Removed - {reason}: "{preview(text, 140)}"'))
        return False

    summary = draft.summary if passes(draft.summary, "summary") else None

    observations: list[Observation] = []
    citations_total = citations_valid = removed_for_citations = 0
    for position, item in enumerate(draft.policy_observations):
        location = f"policy_observations[{position}]"
        if not passes(item.statement, location):
            continue
        citations_total += len(item.citations)
        valid = [c for c in dict.fromkeys(item.citations) if c in evidence.retrieved_ids]
        citations_valid += len(valid)
        invalid = [c for c in item.citations if c not in evidence.retrieved_ids]
        if invalid:
            flags.append(SafetyFlag(
                kind="invalid_citation_removed", location=location,
                detail=f"Citations not retrieved in this review were removed: {', '.join(preview(c, 40) for c in invalid)}",
            ))
        if not valid:
            removed_for_citations += 1
            flags.append(SafetyFlag(
                kind="invalid_citation_removed", location=location,
                detail=f'Removed - no valid citation: "{preview(item.statement, 140)}"',
            ))
            continue
        observations.append(Observation(statement=item.statement, citations=valid))

    questions = [
        FollowUpQuestion(question=item.question, reason=item.reason, source="model_suggestion")
        for position, item in enumerate(draft.follow_up_questions)
        if passes(f"{item.question} {item.reason}", f"follow_up_questions[{position}]")
    ]
    uncertainties = [
        ReportItem(text=text, source="model_suggestion")
        for position, text in enumerate(draft.uncertainties) if passes(text, f"uncertainties[{position}]")
    ]
    next_steps = [
        ReportItem(text=text, source="model_suggestion")
        for position, text in enumerate(draft.recommended_next_steps)
        if passes(text, f"recommended_next_steps[{position}]")
    ]

    stats = GuardrailStats(
        draft_items=1 + len(draft.policy_observations) + len(draft.follow_up_questions)
        + len(draft.uncertainties) + len(draft.recommended_next_steps),
        removed_decision_language=counts["decision_language_removed"],
        removed_injection_echo=counts["injection_echo_removed"],
        removed_unsupported_values=counts["unsupported_value_removed"],
        removed_invalid_citations=removed_for_citations,
        citations_total=citations_total,
        citations_valid=citations_valid,
        summary_replaced=summary is None,
    )
    return GuardrailOutcome(summary, observations, questions, uncertainties, next_steps, flags, stats)
