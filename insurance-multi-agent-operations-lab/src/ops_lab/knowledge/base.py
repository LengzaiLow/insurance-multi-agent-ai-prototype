"""The knowledge base: every document version, the control catalogue, and session factory.

``KnowledgeBase`` is immutable after loading and holds no per-agent state. Agents never get
it. Workflow code uses it to:

* ``issue_grants``: create section-level access grants justified by a stored artifact;
* ``open_session``: create a ``KnowledgeSession`` scoped to one agent, one date and its
  grants. The session is the only object an agent receives.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from ops_lab.contracts import AgentPrincipal
from ops_lab.knowledge.access import AccessGrant, department_of
from ops_lab.knowledge.bm25 import Bm25Index
from ops_lab.knowledge.loader import (
    KnowledgeDataError,
    corpus_sha256,
    load_catalogue,
    load_controls,
    load_documents,
)
from ops_lab.knowledge.models import CatalogueEntry, ControlEntry, DocumentVersion, Section
from ops_lab.knowledge.session import KnowledgeSession
from ops_lab.safety import InjectionFinding

DEFAULT_MAX_SEARCHES = 20
DEFAULT_MAX_READS = 40
_INDEX_CACHE_LIMIT = 64


@dataclass(frozen=True)
class GrantRefusal:
    citation_id: str
    code: str  # not_found | not_effective | not_grantable
    detail: str


@dataclass(frozen=True)
class GrantDecision:
    grants: tuple[AccessGrant, ...]
    refusals: tuple[GrantRefusal, ...]


class KnowledgeBase:
    def __init__(
        self,
        *,
        root: Path,
        catalogue: dict[str, CatalogueEntry],
        controls: dict[str, ControlEntry],
        versions: Sequence[DocumentVersion],
        corpus_sha256: str,
    ) -> None:
        self.root = root
        self.catalogue = dict(catalogue)
        self.controls = dict(controls)
        self.corpus_sha256 = corpus_sha256
        self._versions: dict[str, list[DocumentVersion]] = {}
        self._sections: dict[str, tuple[DocumentVersion, Section]] = {}
        for document in versions:
            self._versions.setdefault(document.doc_id, []).append(document)
            for section in document.sections:
                self._sections[section.citation_id] = (document, section)
        for doc_versions in self._versions.values():
            doc_versions.sort(key=lambda v: v.effective_from)
        for control in self.controls.values():
            if control.defined_in is not None and control.defined_in not in self._sections:
                raise KnowledgeDataError(f"control {control.control_id} is defined in {control.defined_in}, "
                                         "which is not a section of the knowledge base")
        self._index_cache: dict[tuple[str, ...], Bm25Index] = {}

    @classmethod
    def from_directory(cls, root: Path) -> KnowledgeBase:
        root = Path(root)
        if not root.is_dir():
            raise KnowledgeDataError(f"knowledge base folder {root} does not exist")
        catalogue = load_catalogue(root / "catalogue.json")
        controls = load_controls(root / "controls.json")
        versions = load_documents(root, catalogue)
        return cls(root=root, catalogue=catalogue, controls=controls, versions=versions,
                   corpus_sha256=corpus_sha256(root))

    # ------------------------------------------------------------------ lookups

    def documents(self) -> list[DocumentVersion]:
        """Every document version, ordered by document ID and then effective date."""
        return [version for doc_id in sorted(self._versions) for version in self._versions[doc_id]]

    def versions(self, doc_id: str) -> list[DocumentVersion]:
        return list(self._versions.get(doc_id, []))

    def effective_version(self, doc_id: str, as_of: date) -> DocumentVersion | None:
        for version in self._versions.get(doc_id, []):
            if version.is_effective(as_of):
                return version
        return None

    def effective_documents(self, as_of: date) -> list[DocumentVersion]:
        found = (self.effective_version(doc_id, as_of) for doc_id in sorted(self._versions))
        return [version for version in found if version is not None]

    def lookup(self, citation_id: str) -> tuple[DocumentVersion, Section] | None:
        return self._sections.get(citation_id)

    def control(self, control_id: str) -> ControlEntry | None:
        return self.controls.get(control_id)

    def injection_findings(self) -> list[InjectionFinding]:
        return [finding for document in self.documents() for section in document.sections
                for finding in section.injection_findings]

    def index_for(self, citation_ids: tuple[str, ...]) -> Bm25Index:
        """BM25 over exactly these sections (cached; the KB itself never changes)."""
        index = self._index_cache.get(citation_ids)
        if index is None:
            documents = []
            for citation_id in citation_ids:
                _, section = self._sections[citation_id]
                # The section title counts twice, so a section *about* a topic outranks one that
                # only mentions it. Withheld (injected) sentences never reach the index.
                documents.append((citation_id, f"{section.title} {section.title} {section.part_title} "
                                               f"{section.clean_text}"))
            index = Bm25Index(documents)
            if len(self._index_cache) >= _INDEX_CACHE_LIMIT:
                self._index_cache.pop(next(iter(self._index_cache)))
            self._index_cache[citation_ids] = index
        return index

    # ------------------------------------------------------------------ workflow-side API

    def issue_grants(
        self,
        grantee: AgentPrincipal,
        citation_ids: Iterable[str],
        *,
        as_of: date,
        reason: str,
        source_artifact_id: str | None = None,
    ) -> GrantDecision:
        """Grant ``grantee`` read access to specific restricted sections, for one workflow step.

        Only sections the grantee could not already read, and that are ``restricted`` (never
        ``confidential``) and effective on ``as_of``, become grants.
        """
        department = department_of(grantee.agent_id)
        grants: list[AccessGrant] = []
        refusals: list[GrantRefusal] = []
        for citation_id in dict.fromkeys(citation_ids):
            found = self.lookup(citation_id)
            if found is None:
                refusals.append(GrantRefusal(citation_id, "not_found", "no such section"))
                continue
            document, _ = found
            if not document.is_effective(as_of):
                refusals.append(GrantRefusal(citation_id, "not_effective", f"not in force on {as_of.isoformat()}"))
                continue
            entry = document.entry
            if entry.classification == "shared" or entry.owner_department == department:
                continue  # already readable; no grant needed
            if entry.classification == "confidential":
                refusals.append(GrantRefusal(citation_id, "not_grantable",
                                             f"{entry.doc_id} is confidential and is never shared outside "
                                             f"{entry.owner_department}"))
                continue
            grants.append(AccessGrant(grantee.agent_id, citation_id, reason, source_artifact_id))
        return GrantDecision(tuple(grants), tuple(refusals))

    def open_session(
        self,
        agent: AgentPrincipal,
        *,
        as_of: date,
        workflow_id: str | None = None,
        revision: int | None = None,
        step_state: str | None = None,
        grants: Sequence[AccessGrant] = (),
        grant_refusals: Sequence[GrantRefusal] = (),
        max_searches: int = DEFAULT_MAX_SEARCHES,
        max_reads: int = DEFAULT_MAX_READS,
        on_denial=None,
    ) -> KnowledgeSession:
        return KnowledgeSession(
            self, agent, as_of=as_of, workflow_id=workflow_id, revision=revision, step_state=step_state,
            grants=grants, grant_refusals=grant_refusals, max_searches=max_searches, max_reads=max_reads,
            on_denial=on_denial,
        )
