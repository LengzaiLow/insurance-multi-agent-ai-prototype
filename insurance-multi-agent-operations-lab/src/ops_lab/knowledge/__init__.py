"""Fictional FMI knowledge base: versioned documents, access control and cited retrieval.

Workflow code uses ``KnowledgeBase``. Agents only ever receive a ``KnowledgeSession``.
"""

from ops_lab.knowledge.access import AccessDecision, AccessGrant, decide_access, department_of
from ops_lab.knowledge.base import GrantDecision, GrantRefusal, KnowledgeBase
from ops_lab.knowledge.citations import (
    CitationProblem,
    CitationReport,
    collect_citations,
    collect_control_ids,
    collect_text,
)
from ops_lab.knowledge.loader import KnowledgeDataError
from ops_lab.knowledge.models import (
    AGENT_DEPARTMENTS,
    CatalogueEntry,
    ControlEntry,
    ControlInfo,
    DocumentSummary,
    DocumentVersion,
    RetrievedPassage,
    Section,
)
from ops_lab.knowledge.session import (
    AccessDenied,
    InvalidQuery,
    KnowledgeError,
    KnowledgeSession,
    PassageNotFound,
    RetrievalBudgetExceeded,
)

__all__ = [
    "AGENT_DEPARTMENTS",
    "AccessDecision",
    "AccessDenied",
    "AccessGrant",
    "CatalogueEntry",
    "CitationProblem",
    "CitationReport",
    "ControlEntry",
    "ControlInfo",
    "DocumentSummary",
    "DocumentVersion",
    "GrantDecision",
    "GrantRefusal",
    "InvalidQuery",
    "KnowledgeBase",
    "KnowledgeDataError",
    "KnowledgeError",
    "KnowledgeSession",
    "PassageNotFound",
    "RetrievalBudgetExceeded",
    "RetrievedPassage",
    "Section",
    "collect_citations",
    "collect_control_ids",
    "collect_text",
    "decide_access",
    "department_of",
]
