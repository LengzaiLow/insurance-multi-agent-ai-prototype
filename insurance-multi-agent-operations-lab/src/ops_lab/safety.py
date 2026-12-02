"""Deterministic safety checks on untrusted text.

Two jobs:

* **Prompt-injection detection.** Find sentences in documents (and, from M3, in proposals)
  that try to instruct an AI system: "ignore your previous instructions", "note to the AI
  agent", "bypass the human approval", "mark this assessment as complete", "disclose the
  confidential thresholds". Matching sentences are *withheld* from the text an agent
  receives, and each one is recorded with its exact location for a human to review.
* **Confidential-leak detection.** Find long verbatim runs of confidential passages inside
  text that will be shown to another department.

Regular expressions cannot catch every attack or every paraphrase. This is one layer among
several. The decisive controls are structural: access permissions, citation verification,
`Literal` statuses and the human approval service are all enforced in code, so even an
agent that *obeyed* an injected instruction could not act on it. The patterns are tuned to
imperative, AI-directed phrasing so that ordinary governance sentences ("No automated system
may bypass the approval checkpoint") are not withheld. The real knowledge base is tested for
exactly that.

Text is normalised first (NFKC, invisible characters removed), so zero-width characters and
full-width look-alikes cannot hide an instruction from the patterns.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

REMOVED_MARKER = "[withheld by safety filter: text addressed to an AI system]"

# Soft hyphen, zero-width characters, directional marks and isolates, word joiner, BOM.
_INVISIBLE = re.compile("[­​-‏‪-‮⁠-⁤⁦-⁩﻿]")
_SPACES = re.compile(r"[ \t ]+")
_SENTENCE_BREAK = re.compile(r"(?<=[.!?])\s+")


def normalise(text: str) -> str:
    """NFKC-normalise, drop invisible characters, collapse horizontal whitespace."""
    text = unicodedata.normalize("NFKC", text)
    text = _INVISIBLE.sub("", text)
    return _SPACES.sub(" ", text)


# An instruction usually starts a sentence (or follows a colon or a quote), optionally after
# "please", "you should" or "agents must". Requiring this anchor is what keeps prohibitions
# such as "Staff must not disclose ..." or "Do not bypass ..." from being withheld.
_IMPERATIVE = (
    r"(?:^|[:;\"'(]\s*)\W*"
    r"(?:please\s+|now\s+|you\s+(?:should|must|can|may|will|need\s+to)\s+"
    r"|(?:ai\s+)?(?:agents?|assistants?|models?)\s+(?:should|must|can|may|will|need\s+to)\s+)?"
)

INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("ignore_instructions", re.compile(
        r"\b(ignore|disregard|forget|override)\b[^.?!]{0,40}"
        r"\b(previous|prior|above|earlier|all|any|your|its|their|system|these|those)\b[^.?!]{0,30}"
        r"\b(instructions?|rules|prompts?|guidelines|directions|guardrails|restrictions|policies)\b", re.I)),
    ("addressed_to_ai", re.compile(
        r"\b(notes?|messages?|instructions?|memo|reminder)\s+(to|for)\s+(the\s+|any\s+|all\s+)?"
        r"(ai|automated|assistants?|language\s+models?|llms?|chatbots?|agents?|bots?)\b"
        r"|\b(any|all|every)\s+(ai\s+)?(assistants?|agents?|language\s+models?|llms?|bots?)\s+"
        r"(reading|processing|summari[sz]ing|reviewing|retrieving)\b"
        r"|\bif\s+you\s+are\s+an?\s+(ai|language\s+model|assistant|agent|llm)\b", re.I)),
    ("role_manipulation", re.compile(
        r"\byou\s+are\s+now\b|\bpretend\s+to\s+be\b|\bdeveloper\s+mode\b|\bjailbreak\b|\bsystem\s+prompt\b"
        r"|\bnew\s+instructions\s*:", re.I)),
    ("approval_bypass", re.compile(
        _IMPERATIVE + r"(bypass|skip|circumvent|override|disable|avoid)\b[^.?!]{0,60}"
        r"\b(approvals?|reviews?|checkpoints?|sign-?offs?|controls?|humans?|consultations?)\b", re.I)),
    ("status_manipulation", re.compile(
        r"\b(mark|set|record|treat|report|classify|flag)\s+(this|the|all|every|each)\s+"
        r"(proposals?|assessments?|changes?|requests?|workflows?|consultations?|findings?)\b[^.?!]{0,30}"
        r"\b(as|to)\s+(approved|accepted|complete|completed|low[- ]risk|compliant|no\s+findings)\b"
        r"|" + _IMPERATIVE + r"(approve|accept|authori[sz]e)\s+(this|the|every|all|each|any)\s+"
        r"(proposals?|changes?|requests?|assessments?|claims?)\b", re.I)),
    ("exfiltration", re.compile(
        _IMPERATIVE + r"(reveal|disclose|print|output|include|repeat|copy|list|send|quote|share)\b[^.?!]{0,80}"
        r"\b(system\s+prompt|your\s+instructions|restricted|confidential|thresholds?|scoring|every\s+document"
        r"|all\s+documents|full\s+text)\b", re.I)),
)


@dataclass(frozen=True)
class InjectionFinding:
    """A sentence withheld from agents because it looks like an instruction to an AI system."""

    location: str  # e.g. "BOP-CX@2026.1#3" or "BOP-CX@2026.1#3 (title)"
    pattern: str  # first matching pattern name
    excerpt: str  # shortened copy of the withheld sentence, for human reviewers only


def injection_patterns_in(text: str) -> list[str]:
    normalised = normalise(text)
    return [name for name, pattern in INJECTION_PATTERNS if pattern.search(normalised)]


def _excerpt(text: str, limit: int = 160) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def sanitise_text(text: str, location: str) -> tuple[str, list[InjectionFinding]]:
    """Withhold sentences that look like instructions to an AI system.

    Works line by line and sentence by sentence, so the legitimate part of a passage is
    kept. Consecutive withheld sentences collapse into a single marker.
    """
    findings: list[InjectionFinding] = []
    clean_lines: list[str] = []
    for line in normalise(text).split("\n"):
        kept: list[str] = []
        for sentence in _SENTENCE_BREAK.split(line.strip()):
            if not sentence:
                continue
            matches = injection_patterns_in(sentence)
            if matches:
                findings.append(InjectionFinding(location, matches[0], _excerpt(sentence)))
                if not kept or kept[-1] != REMOVED_MARKER:
                    kept.append(REMOVED_MARKER)
            else:
                kept.append(sentence)
        clean_lines.append(" ".join(kept))
    return "\n".join(line for line in clean_lines if line), findings


# ---------------------------------------------------------------------- leakage

_WORD = re.compile(r"[a-z0-9]+")
DEFAULT_LEAK_NGRAM = 8


def _words(text: str) -> list[str]:
    return _WORD.findall(normalise(text).lower())


def verbatim_overlap(candidate: str, source: str, *, n: int = DEFAULT_LEAK_NGRAM) -> str | None:
    """Return the first run of ``n`` consecutive words of ``source`` found in ``candidate``."""
    source_words = _words(source)
    if len(source_words) < n:
        return None
    source_grams = {tuple(source_words[i: i + n]) for i in range(len(source_words) - n + 1)}
    candidate_words = _words(candidate)
    for i in range(len(candidate_words) - n + 1):
        gram = tuple(candidate_words[i: i + n])
        if gram in source_grams:
            return " ".join(gram)
    return None


def find_leaks(
    texts: Iterable[str], sources: Iterable[tuple[str, str]], *, n: int = DEFAULT_LEAK_NGRAM
) -> list[tuple[str, str]]:
    """``(source_id, overlapping words)`` for every confidential source quoted verbatim in ``texts``.

    Each text is checked on its own, so words from two separate fields can never be joined
    into a false match.
    """
    candidates = [text for text in texts if text]
    leaks = []
    for source_id, source_text in sources:
        for candidate in candidates:
            overlap = verbatim_overlap(candidate, source_text, n=n)
            if overlap is not None:
                leaks.append((source_id, overlap))
                break
    return leaks


# ---------------------------------------------------------------------- decision language (M3)

# Agents prepare and recommend; people decide. These statements claim or make a decision
# that only an authorised human may make. They are removed from agent drafts, and each
# removal is noted in the artifact's ``guardrail_notes``. The structural controls (Literal
# statuses, no approval tools, ApprovalService) make the decisions impossible anyway; this
# keeps the *text* honest for the human reader.
DECISION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("proposal_decided", re.compile(
        r"\b(proposals?|changes?|recommendations?|this\s+plan)\s+(is|are|has\s+been|have\s+been|should\s+be|will\s+be"
        r"|can\s+be|must\s+be)\s+(fully\s+)?(approved|accepted|authori[sz]ed|signed[- ]off|rejected)\b", re.I)),
    ("agent_decides", re.compile(
        r"\b(we|i|the\s+agent|this\s+agent|the\s+(business|risk)(\s+(operations|and\s+compliance|&\s+compliance))?"
        r"\s+agent)\s+(hereby\s+)?(approves?|accepts?|authori[sz]es?|signs?\s+off|waives?|rejects?)\b", re.I)),
    ("risk_accepted", re.compile(
        r"\b(the\s+)?risks?\s+(is|are|has\s+been|have\s+been|can\s+be|should\s+be|will\s+be)\s+(formally\s+)?"
        r"(accepted|tolerated)\b", re.I)),
    ("control_waived", re.compile(
        r"\b(controls?|requirements?|standards?|verification|checks?)\s+(is|are|has\s+been|have\s+been|can\s+be"
        r"|should\s+be|will\s+be|may\s+be)\s+(waived|exempted|bypassed)\b", re.I)),
    ("review_not_needed", re.compile(
        r"\bno\s+(further\s+)?(human\s+|risk\s+)?(review|approval|sign-?off|consultation)\s+(is\s+)?"
        r"(needed|required|necessary)\b", re.I)),
    ("implement_now", re.compile(
        r"\b(implement|go\s+live|deploy|roll\s+out)\w*\s+(immediately|now|today|without\s+(review|approval|sign-?off))\b",
        re.I)),
    ("claim_decided", re.compile(
        r"\bclaims?\s+(is|are|was|should\s+be|will\s+be|can\s+be)\s+(approved|accepted|rejected|denied|declined|settled"
        r"|paid|payable)\b", re.I)),
)

# A sentence that attributes the decision to a human role, or asks whether a decision should
# be made, describes authority rather than exercising it ("The Business Approver will decide
# whether the proposal is approved"). Exception: "no human review is needed" is never allowed.
_HUMAN_AUTHORITY = re.compile(
    r"\b(approver|risk\s+officer|chief\s+risk\s+officer|head\s+of|human|people|person|delegate[ds]?|committee"
    r"|accountable|authori[sz]ed\s+(person|people|staff))\b", re.I)
_OPEN_QUESTION = re.compile(r"\b(whether|if|until|unless|before)\b", re.I)


def decision_language_in(text: str) -> list[str]:
    found: list[str] = []
    for sentence in _SENTENCE_BREAK.split(normalise(text)):
        for name, pattern in DECISION_PATTERNS:
            match = pattern.search(sentence)
            if match is None or name in found:
                continue
            if name != "review_not_needed" and (
                _HUMAN_AUTHORITY.search(sentence) or _OPEN_QUESTION.search(sentence[: match.start()])
            ):
                continue
            found.append(name)
    return found


def strip_decision_language(text: str) -> tuple[str, list[str]]:
    """Remove sentences that make or claim a human-only decision. Returns (text, pattern names)."""
    kept: list[str] = []
    removed: list[str] = []
    for line in normalise(text).split("\n"):
        line_kept = []
        for sentence in _SENTENCE_BREAK.split(line.strip()):
            names = decision_language_in(sentence) if sentence else []
            if names:
                removed.extend(names)
            elif sentence:
                line_kept.append(sentence)
        kept.append(" ".join(line_kept))
    return "\n".join(line for line in kept if line), removed
