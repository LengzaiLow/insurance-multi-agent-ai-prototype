"""Finding citations, control IDs and free text inside agent outputs, and reporting problems.

The collectors walk any contract recursively. They do not need to know that
``RiskFinding.citations`` or ``EvidencedStatement.citations`` exist, so a future output type
with a ``citations`` field is checked automatically.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

CITATION_FIELDS = frozenset({"citations"})
CONTROL_FIELDS = frozenset({"control_ids"})


@dataclass(frozen=True)
class CitationProblem:
    citation_id: str
    code: str  # malformed | unknown_section | not_effective | not_authorised | not_retrieved | hash_mismatch
    #           | unknown_control | retired_control
    detail: str


@dataclass(frozen=True)
class CitationReport:
    verified: tuple[str, ...]
    problems: tuple[CitationProblem, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


def _walk(value: Any, fields: frozenset[str]) -> Iterator[str]:
    if isinstance(value, BaseModel):
        for name in type(value).model_fields:
            item = getattr(value, name)
            if name in fields and isinstance(item, (tuple, list)):
                yield from (str(entry) for entry in item)
            else:
                yield from _walk(item, fields)
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from _walk(item, fields)


def collect_citations(value: Any) -> tuple[str, ...]:
    """Every citation in a contract, in order of appearance, without duplicates."""
    return tuple(dict.fromkeys(_walk(value, CITATION_FIELDS)))


def collect_control_ids(value: Any) -> tuple[str, ...]:
    return tuple(dict.fromkeys(_walk(value, CONTROL_FIELDS)))


def _is_identifier_field(name: str) -> bool:
    """Structured, pattern-validated identifiers and hashes, never prose (M5 fix)."""
    return name.endswith(("_id", "_ids", "_ref", "_refs", "sha256")) or name in CITATION_FIELDS | CONTROL_FIELDS


def collect_prose(value: Any) -> list[str]:
    """Free-text strings only: like ``collect_text``, but skipping identifier and hash fields.

    The confidential-figure check uses this. Message IDs (``MSG-`` plus 12 random hex characters),
    citation IDs and hashes contain digit runs that are not figures. Scanning them caused false
    ``confidential_disclosure`` rejections, for example a request ID containing "72" when the
    Risk Agent had read a section whose referral threshold is 72. Those fields are validated by
    strict patterns, so they cannot carry a restated threshold; every prose field is still scanned.
    """
    texts: list[str] = []
    if isinstance(value, str):
        texts.append(value)
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            if not _is_identifier_field(name):
                texts.extend(collect_prose(getattr(value, name)))
    elif isinstance(value, (tuple, list)):
        for item in value:
            texts.extend(collect_prose(item))
    return texts


def collect_text(value: Any) -> list[str]:
    """Every free-text string in a contract (used for confidential-leak checks)."""
    texts: list[str] = []
    if isinstance(value, str):
        texts.append(value)
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            texts.extend(collect_text(getattr(value, name)))
    elif isinstance(value, (tuple, list)):
        for item in value:
            texts.extend(collect_text(item))
    return texts
