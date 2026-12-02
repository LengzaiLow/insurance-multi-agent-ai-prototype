"""What a *person* may read from the knowledge base, and how citations are labelled in views.

Agents get department-scoped ``KnowledgeSession``s (M2). People using the CLI or a portal
get the same classification rules, applied to the department of the staff member they are
acting as:

=================  =====================================================================
classification     who may read the section text
=================  =====================================================================
``shared``         anyone, even without ``--as``
``restricted``     staff of the owning department; other staff only for a section that an
                   agent output of a named workflow cites, and only if they take part in
                   that workflow (its submitter, a Risk Reviewer or a Business Approver)
``confidential``   staff of the owning department only. Never through a workflow
=================  =====================================================================

**Portal context (M5).** A department portal passes ``context_department``. The person's own
department then only counts if it *is* the portal's department, so a Risk employee who opens
the Business Operations portal is treated there like any other non-Business reader:
confidential Risk text is never shown in the Business portal, whoever is acting.

Listing views (findings, evidence, review packages) never print section *text*. They print
citation IDs, verification status and, except for confidential sections, the document and
section titles. Text is shown only by ``read_section``, after the check above. Identity is
simulated (see ``ops_lab.app.identity``), so this demonstrates the policy rather than
securing it.
"""

from __future__ import annotations

from dataclasses import dataclass

from ops_lab.app.errors import AppError, InputError, NotFoundError
from ops_lab.app.identity import ActingAs
from ops_lab.knowledge import KnowledgeBase, collect_citations
from ops_lab.knowledge.session import CITATION_RE
from ops_lab.store import SqliteStore

# Staff directory department names -> knowledge base owner departments.
STAFF_DEPARTMENTS: dict[str, str] = {
    "Business Operations": "business_operations",
    "Risk & Compliance": "risk_compliance",
}
WORKFLOW_PARTICIPANT_ROLES = frozenset({"risk_reviewer", "business_approver"})
AGENT_OUTPUT_KINDS = ("business_analysis", "risk_assessment", "consolidated_recommendation")


class AccessRefusedError(AppError):
    def __init__(self, code: str, message: str, *, hint: str | None = None) -> None:
        super().__init__(message, hint=hint)
        self.code = code


@dataclass(frozen=True)
class CitationLabel:
    citation_id: str
    known: bool
    classification: str | None = None
    owner_department: str | None = None
    title: str | None = None  # None for confidential sections (title withheld) or unknown citations

    def render(self) -> str:
        if not self.known:
            return f"{self.citation_id} [not in the knowledge base]"
        title = self.title or "title withheld"
        return f"{self.citation_id} [{self.classification}] {title}"


@dataclass(frozen=True)
class SectionView:
    citation_id: str
    document_title: str
    part_title: str
    section_title: str
    classification: str
    owner_department: str
    access_basis: str
    effective_from: str
    sha256: str
    text: str
    withheld_sentences: int


def label_citation(knowledge: KnowledgeBase, citation_id: str) -> CitationLabel:
    found = knowledge.lookup(citation_id)
    if found is None:
        return CitationLabel(citation_id, known=False)
    document, section = found
    entry = document.entry
    title = None if entry.classification == "confidential" else f"{document.title} > {section.number} {section.title}"
    return CitationLabel(citation_id, True, entry.classification, entry.owner_department, title)


def department_of(viewer: ActingAs | None, context_department: str | None = None) -> str | None:
    """The knowledge-base department a person reads as; with a portal context, only if it matches."""
    if viewer is None or viewer.member is None or not viewer.member.active:
        return None
    department = STAFF_DEPARTMENTS.get(viewer.member.department)
    if context_department is not None and department != context_department:
        return None
    return department


def workflow_citations(store: SqliteStore, workflow_id: str) -> set[str]:
    """Citations in the workflow's agent outputs (all revisions)."""
    cited: set[str] = set()
    for artifact in store.list_artifacts(workflow_id):
        if artifact.artifact_kind in AGENT_OUTPUT_KINDS:
            cited.update(collect_citations(artifact.content))
    return cited


def takes_part(viewer: ActingAs | None, submitted_by: str) -> bool:
    if viewer is None or viewer.member is None or not viewer.member.active:
        return False
    return viewer.staff_id == submitted_by or bool(set(viewer.member.roles) & WORKFLOW_PARTICIPANT_ROLES)


def read_section(
    knowledge: KnowledgeBase,
    store: SqliteStore | None,
    citation_id: str,
    *,
    viewer: ActingAs | None,
    workflow_id: str | None = None,
    context_department: str | None = None,
) -> SectionView:
    """The section text, if the person may read it; otherwise ``AccessRefusedError``."""
    if not CITATION_RE.fullmatch(citation_id or ""):
        raise InputError(f"{citation_id!r} is not a citation ID; citation IDs look like RCS-IDV@2026.1#3.3")
    found = knowledge.lookup(citation_id)
    if found is None:
        raise NotFoundError(f"{citation_id} is not a section in the knowledge base")
    document, section = found
    entry = document.entry
    department = department_of(viewer, context_department)
    basis: str | None = None
    if entry.classification == "shared":
        basis = "shared"
    elif department == entry.owner_department:
        basis = "department"
    elif entry.classification == "confidential":
        raise AccessRefusedError(
            "confidential",
            f"{entry.doc_id} is confidential to {entry.owner_department}; its text is never shown to other "
            "departments, and its section titles are withheld from shared views",
            hint="act as a member of the owning department (simulated identity)",
        )
    elif workflow_id and store is not None:
        workflow = store.get_workflow(workflow_id)
        if workflow is None:
            raise NotFoundError(f"unknown workflow {workflow_id}")
        if citation_id in workflow_citations(store, workflow_id) and takes_part(viewer, workflow.submitted_by):
            basis = "workflow_citation"
    if basis is None:
        raise AccessRefusedError(
            "restricted",
            f"{entry.doc_id} is restricted to {entry.owner_department}. Another department may read a section only "
            "when an agent output in a workflow it takes part in cites that section",
            hint="act as a member of the owning department, or add --workflow WF-xxxx for a workflow that cites it "
                 "while acting as its submitter, a Risk Reviewer or a Business Approver",
        )
    return SectionView(
        citation_id=citation_id, document_title=document.title, part_title=section.part_title,
        section_title=f"{section.number} {section.title}", classification=entry.classification,
        owner_department=entry.owner_department, access_basis=basis,
        effective_from=document.effective_from.isoformat(), sha256=section.sha256, text=section.clean_text,
        withheld_sentences=sum(1 for f in section.injection_findings if not f.location.endswith("(title)")),
    )
