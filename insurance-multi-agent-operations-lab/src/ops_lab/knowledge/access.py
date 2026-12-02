"""Department-based access control for knowledge base sections.

The decision is made in code, from the trusted catalogue, for one *section* at a time:

=================  ==============================================================
classification     who may read
=================  ==============================================================
``shared``         any agent
``restricted``     the owning department's agent; another agent only for the exact
                   sections named in a workflow ``AccessGrant``
``confidential``   the owning department's agent only; never grantable
=================  ==============================================================

Grants are created only by trusted workflow code, through
``KnowledgeBase.issue_grants``. An agent cannot create, widen or transfer a grant. A grant
names one agent, one section, the reason, and the artifact that justified it (for example,
"cited in risk assessment ART-..."). Every grant is copied into the step's retrieval record.
"""

from __future__ import annotations

from dataclasses import dataclass

from ops_lab.knowledge.models import AGENT_DEPARTMENTS, CatalogueEntry


@dataclass(frozen=True)
class AccessGrant:
    grantee_agent_id: str
    citation_id: str
    reason: str
    source_artifact_id: str | None = None


@dataclass(frozen=True)
class AccessDecision:
    allowed: bool
    basis: str | None  # "shared" | "department" | "workflow_grant" when allowed
    code: str | None  # "restricted" | "confidential" when refused
    detail: str


def department_of(agent_id: str) -> str:
    try:
        return AGENT_DEPARTMENTS[agent_id]
    except KeyError as exc:
        raise ValueError(f"unknown agent {agent_id!r}") from exc


def decide_access(
    *, department: str, entry: CatalogueEntry, citation_id: str, granted: frozenset[str]
) -> AccessDecision:
    if entry.classification == "shared":
        return AccessDecision(True, "shared", None, "shared document")
    if entry.owner_department == department:
        return AccessDecision(True, "department", None, f"owned by {department}")
    if entry.classification == "confidential":
        return AccessDecision(
            False, None, "confidential",
            f"{entry.doc_id} is confidential to {entry.owner_department} and cannot be shared",
        )
    if citation_id in granted:
        return AccessDecision(True, "workflow_grant", None, "section granted by the workflow")
    return AccessDecision(
        False, None, "restricted",
        f"{entry.doc_id} is restricted to {entry.owner_department}; this section was not granted to {department}",
    )
