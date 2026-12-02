"""Knowledge base data models.

* ``CatalogueEntry`` and ``ControlEntry`` come from the trusted JSON registries.
* ``Section`` and ``DocumentVersion`` come from the parsed Markdown.
* ``RetrievedPassage``, ``DocumentSummary`` and ``ControlInfo`` are what an agent receives.
  They are frozen contracts, so an agent cannot alter a passage and then "cite" its own
  version.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Literal

from pydantic import Field

from ops_lab.contracts.base import CitationId, Contract, ControlId, MediumText, Sha256Hex, ShortText, _pattern
from ops_lab.contracts.evidence import AccessBasis, Classification, Department
from ops_lab.safety import InjectionFinding

DocId = _pattern(r"^[A-Z]{2,8}(-[A-Z]{2,12}){0,3}$")
Version = _pattern(r"^[0-9]{4}\.[0-9]{1,2}$")

DocumentOwner = Literal["business_operations", "risk_compliance"]
DocumentType = Literal[
    "process_procedure",
    "process_guideline",
    "kpi_report",
    "customer_insight",
    "commercial_summary",
    "risk_policy",
    "control_framework",
    "control_standard",
    "identity_standard",
    "fraud_intelligence",
    "compliance_guideline",
]

# Which department each agent works for. Access decisions are made per department.
AGENT_DEPARTMENTS: dict[str, Department] = {
    "business-operations": "business_operations",
    "risk-compliance": "risk_compliance",
    "claims-review": "claims_operations",
}

# Owner department -> the folder its documents must live in.
OWNER_FOLDERS: dict[str, str] = {"business_operations": "business", "risk_compliance": "risk"}


def make_citation_id(doc_id: str, version: str, section: str) -> str:
    return f"{doc_id}@{version}#{section}"


class CatalogueEntry(Contract):
    doc_id: DocId
    title: ShortText
    owner_department: DocumentOwner
    classification: Classification
    document_type: DocumentType
    description: MediumText


class ControlEntry(Contract):
    control_id: ControlId
    title: ShortText
    key_control: bool
    status: Literal["active", "retired"]
    defined_in: CitationId | None = None


@dataclass(frozen=True)
class Section:
    """One numbered part or section of a document version: the unit of retrieval and citation."""

    doc_id: str
    version: str
    number: str  # "3" (a part with its own text) or "3.2"
    title: str
    part_title: str
    text: str  # original text, exactly as in the file (minus surrounding whitespace)
    clean_text: str  # text with injected instructions withheld; what agents receive
    sha256: str  # SHA-256 of ``text``; recorded in evidence so the exact passage is pinned
    line: int  # 1-based line of the heading in the source file
    source_file: str  # path relative to the knowledge base root
    order: int  # position within the document, for deterministic tie-breaking
    injection_findings: tuple[InjectionFinding, ...] = ()

    @property
    def citation_id(self) -> str:
        return make_citation_id(self.doc_id, self.version, self.number)


@dataclass(frozen=True)
class DocumentVersion:
    entry: CatalogueEntry
    version: str
    effective_from: date
    supersedes: str | None
    source_file: str
    file_sha256: str
    sections: tuple[Section, ...]
    effective_to: date | None = None  # set from the next version's effective_from
    _by_number: dict[str, Section] = field(default_factory=dict, repr=False, compare=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "_by_number", {s.number: s for s in self.sections})

    @property
    def doc_id(self) -> str:
        return self.entry.doc_id

    @property
    def title(self) -> str:
        return self.entry.title

    def section(self, number: str) -> Section | None:
        return self._by_number.get(number)

    def is_effective(self, as_of: date) -> bool:
        return self.effective_from <= as_of and (self.effective_to is None or as_of < self.effective_to)


class RetrievedPassage(Contract):
    """A passage as an agent receives it. ``text`` has injected instructions withheld."""

    citation_id: CitationId
    doc_id: DocId
    version: Version
    section: str
    document_title: ShortText
    section_title: ShortText
    part_title: ShortText
    document_type: DocumentType
    owner_department: DocumentOwner
    classification: Classification
    access_basis: AccessBasis
    text: str = Field(max_length=8000)
    sha256: Sha256Hex
    withheld_sentences: int = Field(default=0, ge=0)
    rank: int | None = None
    score: float | None = None
    matched_terms: tuple[str, ...] = ()


class DocumentSummary(Contract):
    doc_id: DocId
    version: Version
    title: ShortText
    document_type: DocumentType
    owner_department: DocumentOwner
    classification: Classification
    effective_from: date
    readable_sections: int
    access: Literal["full", "granted_sections"]


class ControlInfo(Contract):
    control_id: ControlId
    title: ShortText
    key_control: bool
    status: Literal["active", "retired"]
    defined_in: CitationId | None = None
