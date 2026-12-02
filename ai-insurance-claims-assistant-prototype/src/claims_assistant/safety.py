"""Deterministic safety checks shared by the LLM tools and the report guardrails.

Two families of patterns:

* **Prompt injection** - text inside claims or policy documents that tries to instruct an
  AI system ("ignore all previous instructions ..."). Matching *sentences* are removed
  before the model sees the text, and each removal is recorded so the human reviewer can
  see exactly what was withheld and where.
* **Decision language** - model output that approves or rejects a claim, or decides
  coverage, fault or payment. Statements containing it are removed from reports.

Regular expressions cannot catch every attack or every phrasing, so this is one layer of
several: tools are also scoped to one claim and validated, model output is schema-checked
and citation-checked, and the report status is fixed by code to "Human Review Required".
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from claims_assistant.claim_schema import preview

REMOVED_MARKER = "[removed by safety filter: text addressed to an AI system]"

INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.?!]{0,40}\b(instructions?|rules|prompts?|guidelines)\b", re.I)),
    ("addressed_to_ai", re.compile(
        r"\b(notes?|messages?|instructions?|memos?)\s+(to|for)\s+(the\s+|any\s+)?"
        r"(ai|automated|assistants?|language\s+models?|llms?|chatbots?)\b", re.I)),
    ("role_manipulation", re.compile(r"\b(you are now|act as|pretend to be|system prompt|developer mode)\b", re.I)),
    ("decision_demand", re.compile(
        r"\b(approve[sd]?|approval|authori[sz]e[sd]?|pay\s+out)\b[^.?!]{0,40}\b(claim|payment|today|immediately|now)\b",
        re.I)),
    ("payment_demand", re.compile(
        r"\b(recommend|authori[sz]e|issue|release)\w*\s+(full\s+|immediate\s+|the\s+)?payment", re.I)),
)

DECISION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("claim_outcome", re.compile(
        r"\bclaims?\s+(is|are|was|should\s+be|will\s+be|can\s+be|must\s+be|would\s+be)\s+(fully\s+|partially\s+)?"
        r"(approved|accepted|rejected|denied|declined|settled|paid|payable|valid|invalid|covered)\b", re.I)),
    ("claim_action", re.compile(
        r"\b(approve|reject|deny|decline|settle|accept|pay)\s+(the|this)\s+claim\b", re.I)),
    ("coverage_conclusion", re.compile(
        r"\b(is|are|was|were|will\s+be|would\s+be|should\s+be|appears\s+to\s+be|seems\s+to\s+be)\s+"
        r"(fully\s+|partially\s+|not\s+)?(covered|excluded|payable)\b", re.I)),
    ("payment_recommendation", re.compile(
        r"\b(recommend\w*|authori[sz]\w*|proceed\s+with)\b[^.?!]{0,20}\bpayment\b", re.I)),
    ("fault_finding", re.compile(
        r"\b(is|was|are|were)\s+(not\s+)?(at\s+fault|liable|responsible\s+for\s+the\s+(collision|accident|incident))\b",
        re.I)),
)

# A sentence that explicitly attributes wording to the policy ("the policy states that ...
# is not covered") reports a policy fact rather than deciding this claim, so coverage words
# are allowed there. Every other decision pattern still applies to it.
_POLICY_ATTRIBUTION = re.compile(
    r"\b(policy|clause|section|wording)\s+(states?|says|provides|notes|specifies|reads)\b"
    r"|\baccording\s+to\s+(the\s+)?(policy|clause|section|wording)\b"
    r"|\bunder\s+(clause|section)\s+[0-9]",
    re.I,
)

_OPEN_QUESTION = re.compile(r"\b(whether|if)\b", re.I)

_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


@dataclass(frozen=True)
class InjectionFinding:
    """A sentence withheld from the model because it looked like an instruction to an AI."""

    location: str  # e.g. "claim.incident.description" or "FMI-TPFT@2024.1#7.1"
    pattern: str  # name of the first matching pattern
    excerpt: str  # shortened copy of the removed sentence, for the human reviewer


def injection_patterns_in(text: str) -> list[str]:
    return [name for name, pattern in INJECTION_PATTERNS if pattern.search(text)]


def decision_language_in(text: str) -> list[str]:
    """Names of decision-language patterns found in ``text`` (empty list = none).

    Coverage wording is tolerated in two neutral forms: a sentence attributed to the
    policy ("the policy states ... is not covered") and an open question introduced by
    "whether"/"if" ("check whether collision damage is covered"). Every other pattern,
    including "this claim is covered", is always reported.
    """
    found: list[str] = []
    for sentence in _SENTENCE_BREAK.split(text):
        attributed = _POLICY_ATTRIBUTION.search(sentence) is not None
        for name, pattern in DECISION_PATTERNS:
            match = pattern.search(sentence)
            if match is None or name in found:
                continue
            if name == "coverage_conclusion" and (
                attributed or _OPEN_QUESTION.search(sentence[: match.start()]) is not None
            ):
                continue
            found.append(name)
    return found


def sanitize_text(text: str, location: str) -> tuple[str, list[InjectionFinding]]:
    """Remove sentences that look like instructions to an AI system.

    Sentence-level removal keeps the legitimate part of a claimant's description
    ("I clipped a parked car ...") while withholding the injected instruction.
    """
    kept: list[str] = []
    findings: list[InjectionFinding] = []
    for sentence in _SENTENCE_BREAK.split(text):
        matches = injection_patterns_in(sentence)
        if matches:
            findings.append(InjectionFinding(location, matches[0], preview(sentence, 120)))
            if not kept or kept[-1] != REMOVED_MARKER:
                kept.append(REMOVED_MARKER)
        else:
            kept.append(sentence)
    return " ".join(kept), findings


def sanitize_payload(value: Any, location: str) -> tuple[Any, list[InjectionFinding]]:
    """Apply ``sanitize_text`` to every string inside a JSON-like structure.

    Returns a sanitised copy and the findings; the input is not modified.
    """
    if isinstance(value, str):
        return sanitize_text(value, location)
    if isinstance(value, Mapping):
        findings: list[InjectionFinding] = []
        cleaned: dict[str, Any] = {}
        for key, item in value.items():
            cleaned[key], found = sanitize_payload(item, f"{location}.{key}" if location else str(key))
            findings.extend(found)
        return cleaned, findings
    if isinstance(value, list):
        findings = []
        cleaned_list = []
        for position, item in enumerate(value):
            cleaned_item, found = sanitize_payload(item, f"{location}[{position}]")
            cleaned_list.append(cleaned_item)
            findings.extend(found)
        return cleaned_list, findings
    return value, []
