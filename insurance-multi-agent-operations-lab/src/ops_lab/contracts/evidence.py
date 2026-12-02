"""Evidence records: what an agent actually retrieved during one workflow step.

A ``RetrievalRecord`` is the persisted ledger of one ``KnowledgeSession``:

* the access the agent had: its department, plus any section-level workflow grants;
* every query and its results;
* every passage it received (citation ID plus the SHA-256 of the exact section text);
* every refused access attempt;
* any injected sentences that were withheld;
* the citations its output actually used, all verified against this ledger.

It is written by the orchestrator, never by an agent, in the same transaction as the agent's
output, and it is pinned by hash in the review package. A human reviewer, or the approval
service, can therefore check that every citation in a risk finding corresponds to a passage
the agent really retrieved from a document it was allowed to read.
"""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal

from pydantic import Field, PositiveInt, StringConstraints, model_validator

from ops_lab.contracts.base import (
    ArtifactId,
    CitationId,
    Contract,
    ControlId,
    MediumText,
    Sha256Hex,
    StateName,
    WorkflowId,
)
from ops_lab.contracts.principals import AgentId

Department = Literal["business_operations", "risk_compliance", "claims_operations"]
Classification = Literal["shared", "restricted", "confidential"]
AccessBasis = Literal["shared", "department", "workflow_grant"]
DenialCode = Literal[
    "malformed", "not_found", "not_effective", "restricted", "confidential", "not_grantable", "not_permitted",
]

QueryText = Annotated[str, StringConstraints(min_length=1, max_length=300)]
ShortLabel = Annotated[str, StringConstraints(min_length=1, max_length=200)]


class GrantRecord(Contract):
    citation_id: CitationId
    reason: MediumText
    source_artifact_id: ArtifactId | None = None


class PassageRecord(Contract):
    citation_id: CitationId
    sha256: Sha256Hex
    owner_department: Department
    classification: Classification
    access_basis: AccessBasis
    withheld_sentences: int = Field(default=0, ge=0)
    # M7: how much of the section the model received through its tools. ``partial`` is a cut
    # search preview; ``not_shown`` is a search hit the toolbox dropped for size. ``None`` means
    # not tracked (records before M7, or sessions without a model).
    exposure: Literal["full", "partial", "not_shown"] | None = None


class QueryRecord(Contract):
    query: QueryText
    top_k: int = Field(ge=1, le=10)
    filters: tuple[ShortLabel, ...] = Field(default=(), max_length=20)
    result_citation_ids: tuple[CitationId, ...] = Field(default=(), max_length=10)


class DenialRecord(Contract):
    target: ShortLabel
    code: DenialCode
    detail: MediumText


class InjectionRecord(Contract):
    location: ShortLabel
    pattern: ShortLabel
    excerpt: MediumText


class RetrievalRecord(Contract):
    artifact_kind: Literal["retrieval_record"] = "retrieval_record"
    workflow_id: WorkflowId
    revision: PositiveInt
    step_state: StateName
    agent_id: AgentId
    department: Department
    as_of: date
    corpus_sha256: Sha256Hex
    grants: tuple[GrantRecord, ...] = Field(default=(), max_length=50)
    queries: tuple[QueryRecord, ...] = Field(default=(), max_length=100)
    passages: tuple[PassageRecord, ...] = Field(default=(), max_length=200)
    denials: tuple[DenialRecord, ...] = Field(default=(), max_length=200)
    injections_withheld: tuple[InjectionRecord, ...] = Field(default=(), max_length=100)
    # Controls the model looked up with get_control_information. Before the M7 provenance fix,
    # validation also added every control an output named, so older records may overstate this.
    controls_checked: tuple[ControlId, ...] = Field(default=(), max_length=50)
    # M7: control IDs named in outputs validated in this step (drafts included), and controls whose
    # defining section the model received in full. Neither means the control applies.
    controls_named: tuple[ControlId, ...] = Field(default=(), max_length=50)
    control_definitions_shown: tuple[ControlId, ...] = Field(default=(), max_length=50)
    cited_citation_ids: tuple[CitationId, ...] = Field(default=(), max_length=100)

    @model_validator(mode="after")
    def _check(self) -> RetrievalRecord:
        passage_ids = [p.citation_id for p in self.passages]
        if len(set(passage_ids)) != len(passage_ids):
            raise ValueError("each retrieved passage is recorded once")
        uncited = sorted(set(self.cited_citation_ids) - set(passage_ids))
        if uncited:
            raise ValueError(f"cited passages that were never retrieved: {', '.join(uncited)}")
        granted = {g.citation_id for g in self.grants}
        for passage in self.passages:
            if passage.access_basis == "workflow_grant" and passage.citation_id not in granted:
                raise ValueError(f"{passage.citation_id} claims a workflow grant that is not recorded")
            if passage.classification == "confidential" and passage.access_basis != "department":
                raise ValueError(f"confidential passage {passage.citation_id} can only be read by its department")
        return self

    @property
    def retrieved_citation_ids(self) -> frozenset[str]:
        return frozenset(p.citation_id for p in self.passages)
