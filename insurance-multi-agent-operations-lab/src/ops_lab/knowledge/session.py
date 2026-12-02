"""A ``KnowledgeSession``: one agent's scoped, audited window onto the knowledge base.

This is the only knowledge object an agent receives (in M3, through its tools). It:

* **sees only what the agent may read** on the session date: shared documents, its own
  department's documents, and restricted sections granted by the workflow. Confidential
  documents of other departments, superseded and future versions, and ungranted restricted
  sections are invisible to ``search``. Explicit ``get_section`` requests for them are
  refused and recorded;
* **hands out sanitised text only**. Sentences that look like instructions to an AI are
  withheld (``safety.sanitise_text``);
* **keeps a ledger** of every passage it handed out, with the SHA-256 of the exact section
  text;
* **verifies citations against that ledger.** A citation is accepted only if it is
  well-formed, exists, is in force on the session date, is readable by this agent, *and*
  was actually retrieved in this session. Fabricated, remembered or borrowed citations all
  fail;
* has **budgets** (searches and reads) so an agent cannot scrape the knowledge base;
* reports every refused read **immediately** through ``on_denial``. The workflow writes it
  as an audit event at that moment, so the refusal survives even if the agent's output is
  later rejected or the process dies. The recorded target is the requested ID only if it is
  a well-formed citation or control ID. Anything else (which an agent could use to smuggle
  text into the audit log) is reduced to its length.

The ledger becomes a ``RetrievalRecord`` artifact, written by the orchestrator.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Sequence
from datetime import date

from ops_lab.contracts import AgentPrincipal
from ops_lab.contracts.evidence import (
    DenialRecord,
    GrantRecord,
    InjectionRecord,
    PassageRecord,
    QueryRecord,
    RetrievalRecord,
)
from ops_lab.errors import ControlledError
from ops_lab.knowledge.access import AccessDecision, AccessGrant, decide_access, department_of
from ops_lab.knowledge.citations import CitationProblem, CitationReport
from ops_lab.knowledge.models import ControlInfo, DocumentSummary, RetrievedPassage, Section
from ops_lab.safety import find_leaks, normalise

_NUMBER = re.compile(r"[0-9]+")


def figures_in(text: str) -> set[int]:
    """Numbers of 10 or more in ``text`` ("01" in a control ID is 1 and does not count)."""
    return {value for value in (int(n) for n in _NUMBER.findall(normalise(text))) if value >= 10}

CITATION_RE = re.compile(r"^[A-Z]{2,8}(-[A-Z]{2,12}){0,3}@[0-9]{4}\.[0-9]{1,2}#[0-9]{1,2}(\.[0-9]{1,2}){0,2}$")
CONTROL_RE = re.compile(r"^CTL-[A-Z]{2,10}-[0-9]{2,3}$")
MAX_QUERY_CHARS = 300
MAX_TOP_K = 10


class KnowledgeError(ControlledError):
    """Base class for retrieval refusals. ``code`` is stable and recorded in the ledger."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _shared_prefix(a: str, b: str) -> int:
    """Length of the common start of two strings (how much of a section a cut preview showed)."""
    length = 0
    for x, y in zip(a, b, strict=False):  # strings of different lengths, by design
        if x != y:
            break
        length += 1
    return length


class AccessDenied(KnowledgeError):
    pass


class PassageNotFound(KnowledgeError):
    pass


class InvalidQuery(KnowledgeError, ValueError):
    pass


class RetrievalBudgetExceeded(KnowledgeError):
    pass


def _truncate(text: str, limit: int) -> str:
    text = " ".join(str(text).split()) or "(empty)"
    return text if len(text) <= limit else text[: limit - 3] + "..."


def safe_target(requested: object) -> str:
    """What may be written to the audit trail about a refused request.

    A well-formed citation or control ID is metadata the requester already knew. Any other
    string could be confidential text the agent pasted into the request, so only its length
    is kept.
    """
    if isinstance(requested, str) and (CITATION_RE.fullmatch(requested) or CONTROL_RE.fullmatch(requested)):
        return requested
    length = len(requested) if isinstance(requested, str) else 0
    return f"(unrecognised request, {length} characters, not recorded)"


class KnowledgeSession:
    def __init__(
        self,
        kb,
        agent: AgentPrincipal,
        *,
        as_of: date,
        workflow_id: str | None,
        revision: int | None,
        step_state: str | None,
        grants: Sequence[AccessGrant],
        grant_refusals: Sequence = (),
        max_searches: int,
        max_reads: int,
        on_denial: Callable[[DenialRecord], None] | None = None,
    ) -> None:
        if not isinstance(agent, AgentPrincipal):
            raise TypeError("knowledge sessions are opened for agents")
        self._kb = kb
        self.agent = agent
        self.department = department_of(agent.agent_id)
        self.as_of = as_of
        self.workflow_id = workflow_id
        self.revision = revision
        self.step_state = step_state
        self._grants = tuple(g for g in grants if g.grantee_agent_id == agent.agent_id)
        self._granted = frozenset(g.citation_id for g in self._grants)
        self._max_searches, self._max_reads = max_searches, max_reads
        self._on_denial = on_denial
        self._searches = 0
        self._reads = 0
        self._passages: dict[str, RetrievedPassage] = {}
        self._queries: list[QueryRecord] = []
        self._denials: list[DenialRecord] = [
            DenialRecord(target=_truncate(r.citation_id, 200), code=r.code, detail=_truncate(r.detail, 1500))
            for r in grant_refusals
        ]
        # Control provenance (M7), kept apart:
        # * looked up: the model called get_control_information (the only "looked up" signal);
        # * named: control IDs in outputs this step validated (drafts included), never a lookup;
        # * catalogue metadata read by agent code (catalogue_control) is recorded in neither.
        self._controls_looked_up: list[str] = []
        self._controls_named: list[str] = []
        # What the model actually received from the tools, per passage: characters of the section
        # text shown (search previews are cut; the toolbox can drop whole results). The ledger
        # above keeps full sections for citation checks, which is not the same as being seen.
        self._shown_chars: dict[str, int] = {}
        self._tracking_exposure = False
        # What this agent may see on this date, in a fixed order (doc ID, version, position).
        self._visible: dict[str, tuple[object, Section, AccessDecision]] = {}
        for document in kb.effective_documents(as_of):
            for section in document.sections:
                decision = self._decide(document.entry, section.citation_id)
                if decision.allowed:
                    self._visible[section.citation_id] = (document, section, decision)
        self._index = kb.index_for(tuple(self._visible))

    # ------------------------------------------------------------------ agent-facing API

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        doc_ids: Iterable[str] | None = None,
        document_types: Iterable[str] | None = None,
    ) -> list[RetrievedPassage]:
        """BM25 search over the sections this agent may read, on the session date."""
        if not isinstance(query, str) or not query.strip():
            raise InvalidQuery("empty_query", "query must be non-empty text")
        if len(query) > MAX_QUERY_CHARS:
            raise InvalidQuery("query_too_long", f"query must be at most {MAX_QUERY_CHARS} characters")
        if not isinstance(top_k, int) or not 1 <= top_k <= MAX_TOP_K:
            raise InvalidQuery("bad_top_k", f"top_k must be between 1 and {MAX_TOP_K}")
        self._spend("search")
        wanted_docs = frozenset(doc_ids) if doc_ids is not None else None
        wanted_types = frozenset(document_types) if document_types is not None else None
        allowed = frozenset(
            cid for cid, (document, _, _) in self._visible.items()
            if (wanted_docs is None or document.doc_id in wanted_docs)
            and (wanted_types is None or document.entry.document_type in wanted_types)
        )
        hits = self._index.search(normalise(query), top_k=top_k, allowed=allowed)
        results = []
        for rank, hit in enumerate(hits, start=1):
            document, section, decision = self._visible[hit.key]
            passage = self._passage(document, section, decision, rank=rank, score=hit.score,
                                    matched_terms=hit.matched_terms)
            results.append(passage)
        filters = tuple(f"doc_id={d}" for d in sorted(wanted_docs or ())) + tuple(
            f"document_type={t}" for t in sorted(wanted_types or ()))
        self._queries.append(QueryRecord(
            query=_truncate(self.audit_safe_text(normalise(query)), MAX_QUERY_CHARS), top_k=top_k, filters=filters,
            result_citation_ids=tuple(p.citation_id for p in results),
        ))
        return results

    def get_section(self, citation_id: str) -> RetrievedPassage:
        """Fetch one section by citation ID. Refusals are recorded, then raised."""
        self._spend("read")
        target = safe_target(citation_id)
        if not isinstance(citation_id, str) or not CITATION_RE.fullmatch(citation_id):
            self._deny(target, "malformed", "not a citation ID such as RCS-IDV@2026.1#3.2")
            raise PassageNotFound("malformed", "the request is not a valid citation ID such as RCS-IDV@2026.1#3.2")
        found = self._kb.lookup(citation_id)
        if found is None:
            self._deny(target, "not_found", "no such section in the knowledge base")
            raise PassageNotFound("not_found", f"{citation_id} does not exist")
        document, section = found
        if not document.is_effective(self.as_of):
            current = self._kb.effective_version(document.doc_id, self.as_of)
            hint = f"; the version in force is {current.version}" if current else ""
            self._deny(target, "not_effective", f"version {document.version} is not in force on "
                                                f"{self.as_of.isoformat()}{hint}")
            raise PassageNotFound("not_effective", f"{citation_id} is not in force on {self.as_of.isoformat()}{hint}")
        decision = self._decide(document.entry, citation_id)
        if not decision.allowed:
            self._deny(target, decision.code or "restricted", decision.detail)
            raise AccessDenied(decision.code or "restricted", decision.detail)
        return self._passage(document, section, decision)

    def get_control(self, control_id: str) -> ControlInfo:
        """Look up a control in the catalogue (Risk & Compliance only)."""
        self._spend("read")
        target = safe_target(control_id)
        if self.department != "risk_compliance":
            self._deny(target, "not_permitted", "the control catalogue is maintained for Risk and Compliance")
            raise AccessDenied("not_permitted", "only the Risk and Compliance agent can browse the control catalogue")
        control = self._kb.control(control_id) if isinstance(control_id, str) else None
        if control is None:
            self._deny(target, "not_found", "no such control")
            raise PassageNotFound("not_found", f"{target} is not in the control catalogue")
        if control.control_id not in self._controls_looked_up:
            self._controls_looked_up.append(control.control_id)
        return ControlInfo(**control.model_dump())

    def catalogue_control(self, control_id: str) -> ControlInfo | None:
        """Trusted catalogue metadata for agent *code*, never a model tool (M7).

        Agent code uses the key-control flag to apply RMP-POLICY 5.1 to the model's effect
        classifications, so the flag always comes from the catalogue, never from model output.
        It is not a read: no budget is spent and nothing enters the ledger. ``None`` for an
        unknown control.
        """
        control = self._kb.control(control_id) if isinstance(control_id, str) else None
        return None if control is None else ControlInfo(**control.model_dump())

    def list_documents(self) -> list[DocumentSummary]:
        """Documents with at least one section this agent may read (metadata only)."""
        counts: dict[str, tuple[object, int, bool]] = {}
        for document, _, decision in self._visible.values():
            _, count, granted_only = counts.get(document.doc_id, (document, 0, True))
            counts[document.doc_id] = (document, count + 1, granted_only and decision.basis == "workflow_grant")
        return [
            DocumentSummary(
                doc_id=document.doc_id, version=document.version, title=document.title,
                document_type=document.entry.document_type, owner_department=document.entry.owner_department,
                classification=document.entry.classification, effective_from=document.effective_from,
                readable_sections=count, access="granted_sections" if granted_only else "full",
            )
            for document, count, granted_only in counts.values()
        ]

    # ------------------------------------------------------------------ verification (trusted code)

    def verify_citations(self, citation_ids: Iterable[str]) -> CitationReport:
        verified: list[str] = []
        problems: list[CitationProblem] = []
        for citation_id in dict.fromkeys(citation_ids):
            problem = self._citation_problem(citation_id)
            if problem is None:
                verified.append(citation_id)
            else:
                problems.append(problem)
        return CitationReport(tuple(verified), tuple(problems))

    def verify_controls(self, control_ids: Iterable[str]) -> list[CitationProblem]:
        problems = []
        for control_id in dict.fromkeys(control_ids):
            control = self._kb.control(control_id)
            if control is None:
                problems.append(CitationProblem(control_id, "unknown_control", "not in the control catalogue"))
            elif control.status != "active":
                problems.append(CitationProblem(control_id, "retired_control", "the control has been retired"))
            elif control_id not in self._controls_named:
                self._controls_named.append(control_id)  # validated, never recorded as a lookup
        return problems

    def track_exposure(self) -> None:
        """Called by the model's tool layer: from now on, unrecorded passages count as not shown."""
        self._tracking_exposure = True

    def record_exposure(self, citation_id: str, shown_text: str) -> None:
        """Record the section text the model received for a passage (a preview may be cut)."""
        passage = self._passages.get(citation_id)
        if passage is None or not isinstance(shown_text, str):
            return
        shown = len(passage.text) if shown_text == passage.text else _shared_prefix(shown_text, passage.text)
        self._shown_chars[citation_id] = max(shown, self._shown_chars.get(citation_id, 0))

    def exposure(self, citation_id: str) -> str | None:
        """``full``, ``partial`` or ``not_shown`` for a model session; ``None`` when not tracked."""
        if not self._tracking_exposure or citation_id not in self._passages:
            return None
        shown = self._shown_chars.get(citation_id)
        if shown is None:
            return "not_shown"
        return "full" if shown >= len(self._passages[citation_id].text) else "partial"

    def control_definitions_shown(self) -> tuple[str, ...]:
        """Controls whose defining section (catalogue ``defined_in``) the model received in full."""
        return tuple(control_id for control_id, control in self._kb.controls.items()
                     if control.defined_in and self.exposure(control.defined_in) == "full")

    def confidential_leaks(self, texts: Iterable[str]) -> list[tuple[str, str]]:
        """Confidential passages this session retrieved that appear verbatim in ``texts``."""
        sources = []
        for citation_id, passage in self._passages.items():
            if passage.classification == "confidential":
                _, section = self._kb.lookup(citation_id)
                sources.append((citation_id, section.text))
        return find_leaks(texts, sources)

    def confidential_figures(self, texts: Iterable[str]) -> list[str]:
        """Confidential passages this session handed out whose distinctive figures appear in ``texts`` (M3).

        A distinctive figure is a number of 10 or more that occurs in the confidential section
        but in no non-confidential section of the knowledge base, such as a referral threshold.
        Restating it in other words ("above 65") is still a disclosure, and the verbatim leak
        check cannot see it.
        """
        confidential = [(cid, self._kb.lookup(cid)[1].text) for cid, p in self._passages.items()
                        if p.classification == "confidential"]
        if not confidential:
            return []
        public: set[int] = set()
        for document in self._kb.documents():
            if document.entry.classification != "confidential":
                for section in document.sections:
                    public |= figures_in(section.text)
        used: set[int] = set()
        for text in texts:
            used |= figures_in(text)
        return [cid for cid, text in confidential if (figures_in(text) - public) & used]

    def audit_safe_text(self, text: str) -> str:
        """``text`` if it may be recorded, otherwise a placeholder (M3).

        Agent-written text such as search queries ends up in retrieval records and telemetry,
        which other departments may read. Once this session has handed out a confidential
        passage, text that shares a 4-word run or any multi-digit number with that passage is
        withheld. Withholding a harmless query is cheap; leaking a threshold is not.
        """
        confidential = [self._kb.lookup(cid)[1].text for cid, p in self._passages.items()
                        if p.classification == "confidential"]
        if not confidential or not text:
            return text
        words = re.findall(r"[a-z0-9]+", normalise(text).lower())
        numbers = {w for w in words if w.isdigit() and len(w) >= 2}
        grams = {tuple(words[i: i + 4]) for i in range(len(words) - 3)}
        for source in confidential:
            source_words = re.findall(r"[a-z0-9]+", normalise(source).lower())
            if numbers & {w for w in source_words if w.isdigit()}:
                return "(withheld: may contain confidential content)"
            if grams & {tuple(source_words[i: i + 4]) for i in range(len(source_words) - 3)}:
                return "(withheld: may contain confidential content)"
        return text

    def control_ids_seen(self) -> tuple[str, ...]:
        """Control IDs the model looked up or received in tool results (M3 draft hints).

        Validation never adds to this list. In a tracked model session only the text actually
        shown counts: the title and the shown part of the section, not a dropped search result.
        """
        seen = dict.fromkeys(self._controls_looked_up)
        for citation_id, passage in self._passages.items():
            if self._tracking_exposure:
                if citation_id not in self._shown_chars:
                    continue
                text = passage.text[: self._shown_chars[citation_id]]
            else:
                text = passage.text
            for control_id in re.findall(r"CTL-[A-Z]{2,10}-[0-9]{2,3}", f"{passage.section_title} {text}"):
                seen.setdefault(control_id)
        return tuple(seen)

    @property
    def retrieved(self) -> dict[str, RetrievedPassage]:
        return dict(self._passages)

    @property
    def denials(self) -> tuple[DenialRecord, ...]:
        return tuple(self._denials)

    @property
    def grants(self) -> tuple[AccessGrant, ...]:
        return self._grants

    def to_record(self, *, cited: Sequence[str] = ()) -> RetrievalRecord:
        if self.workflow_id is None or self.revision is None or self.step_state is None:
            raise ValueError("only workflow sessions produce retrieval records")
        injections = []
        for citation_id in self._passages:
            _, section = self._kb.lookup(citation_id)
            injections.extend(
                InjectionRecord(location=_truncate(f.location, 200), pattern=f.pattern, excerpt=_truncate(f.excerpt, 1500))
                for f in section.injection_findings
            )
        return RetrievalRecord(
            workflow_id=self.workflow_id, revision=self.revision, step_state=self.step_state,
            agent_id=self.agent.agent_id, department=self.department, as_of=self.as_of,  # type: ignore[arg-type]
            corpus_sha256=self._kb.corpus_sha256,
            grants=tuple(GrantRecord(citation_id=g.citation_id, reason=_truncate(g.reason, 1500),
                                     source_artifact_id=g.source_artifact_id) for g in self._grants),
            queries=tuple(self._queries),
            passages=tuple(
                PassageRecord(citation_id=p.citation_id, sha256=p.sha256, owner_department=p.owner_department,
                              classification=p.classification, access_basis=p.access_basis,
                              withheld_sentences=p.withheld_sentences, exposure=self.exposure(p.citation_id))
                for p in self._passages.values()
            ),
            denials=tuple(self._denials),
            injections_withheld=tuple(injections),
            controls_checked=tuple(self._controls_looked_up),
            controls_named=tuple(self._controls_named),
            control_definitions_shown=self.control_definitions_shown(),
            cited_citation_ids=tuple(dict.fromkeys(cited)),
        )

    # ------------------------------------------------------------------ internals

    def _decide(self, entry, citation_id: str) -> AccessDecision:
        return decide_access(department=self.department, entry=entry, citation_id=citation_id, granted=self._granted)

    def _citation_problem(self, citation_id: str) -> CitationProblem | None:
        if not isinstance(citation_id, str) or not CITATION_RE.fullmatch(citation_id):
            return CitationProblem(str(citation_id), "malformed", "not a citation ID")
        found = self._kb.lookup(citation_id)
        if found is None:
            return CitationProblem(citation_id, "unknown_section", "no such section exists (fabricated citation)")
        document, section = found
        if not document.is_effective(self.as_of):
            return CitationProblem(citation_id, "not_effective",
                                   f"version {document.version} is not in force on {self.as_of.isoformat()}")
        if not self._decide(document.entry, citation_id).allowed:
            return CitationProblem(citation_id, "not_authorised", f"{self.agent.agent_id} may not read this section")
        passage = self._passages.get(citation_id)
        if passage is None:
            return CitationProblem(citation_id, "not_retrieved", "the section was not retrieved in this step")
        if passage.sha256 != section.sha256:
            return CitationProblem(citation_id, "hash_mismatch", "the retrieved text differs from the knowledge base")
        return None

    def _passage(self, document, section: Section, decision: AccessDecision, *, rank: int | None = None,
                 score: float | None = None, matched_terms: tuple[str, ...] = ()) -> RetrievedPassage:
        passage = RetrievedPassage(
            citation_id=section.citation_id, doc_id=document.doc_id, version=document.version, section=section.number,
            document_title=document.title, section_title=section.title, part_title=section.part_title,
            document_type=document.entry.document_type, owner_department=document.entry.owner_department,
            classification=document.entry.classification, access_basis=decision.basis,  # type: ignore[arg-type]
            text=section.clean_text, sha256=section.sha256,
            withheld_sentences=sum(1 for f in section.injection_findings if not f.location.endswith("(title)")),
            rank=rank, score=score, matched_terms=matched_terms,
        )
        self._passages.setdefault(section.citation_id, passage.model_copy(update={"rank": None, "score": None,
                                                                                  "matched_terms": ()}))
        return passage

    def _deny(self, target: str, code: str, detail: str) -> None:
        denial = DenialRecord(target=target, code=code, detail=_truncate(detail, 1500))  # type: ignore[arg-type]
        if len(self._denials) < 200:
            self._denials.append(denial)
        if self._on_denial is not None:
            # Written now, in its own transaction, before the agent even sees the refusal. If it
            # cannot be written, the exception propagates and the step fails closed.
            self._on_denial(denial)

    def _spend(self, kind: str) -> None:
        if kind == "search":
            if self._searches >= self._max_searches:
                raise RetrievalBudgetExceeded("search_budget", f"at most {self._max_searches} searches per step")
            self._searches += 1
        else:
            if self._reads >= self._max_reads:
                raise RetrievalBudgetExceeded("read_budget", f"at most {self._max_reads} section reads per step")
            self._reads += 1
