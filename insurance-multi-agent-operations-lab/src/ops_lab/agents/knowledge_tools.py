"""The model's knowledge tools: thin, validated wrappers over the agent's ``KnowledgeSession``.

Every retrieval goes through the session, so M2's guarantees hold for the model:

* only sections the agent may read;
* only versions in force;
* sanitised text;
* refusals recorded immediately;
* budgets enforced.

The tools add three things:

* argument validation (Pydantic, unknown keys forbidden);
* size caps on what goes back into the context window;
* an audit-safe summary of each call for telemetry. Queries pass through
  ``audit_safe_text`` and IDs through ``safe_target``, so no confidential text is recorded.

``get_control_information`` exists only in the Risk & Compliance Agent's toolbox.
"""

from __future__ import annotations

from typing import Any, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ops_lab.knowledge import KnowledgeError, KnowledgeSession
from ops_lab.knowledge.models import DocumentType
from ops_lab.knowledge.session import safe_target
from ops_lab.llm.tools import Toolbox, ToolDefinition, ToolExecution, ToolFailure

PREVIEW_CHARS = 700
SECTION_CHARS = 2500
CONFIDENTIAL_HANDLING = "CONFIDENTIAL: you may cite this section ID, but never quote or restate its contents."


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SearchArgs(_Args):
    query: str = Field(min_length=2, max_length=200, description="Short keyword query, e.g. 'identity verification "
                                                                 "existing customers'")
    document_types: list[DocumentType] | None = Field(default=None, max_length=4,
                                                      description="Optional filter by document type")
    top_k: int = Field(default=4, ge=1, le=5, description="Number of passages to return (1-5)")

    @field_validator("document_types", mode="before")
    @classmethod
    def _lenient_types(cls, value: Any) -> Any:
        # Live qwen3:8b runs sent unusable filter values, which made whole searches fail.
        # Unknown types are dropped (the filter can only ever narrow results), never refused.
        if value in (None, "", []):
            return None
        items = [value] if isinstance(value, str) else value if isinstance(value, list) else []
        known = [item for item in items if item in get_args(DocumentType)][:4]
        return known or None

    @field_validator("top_k", mode="before")
    @classmethod
    def _clamp_top_k(cls, value: Any) -> Any:
        try:
            return min(5, max(1, int(value)))
        except (TypeError, ValueError):
            return 4


class SectionArgs(_Args):
    citation_id: str = Field(min_length=5, max_length=80, description="Exact citation_id, e.g. RCS-IDV@2026.1#3.2")


class ControlArgs(_Args):
    control_id: str = Field(min_length=5, max_length=40, description="Control ID, e.g. CTL-INTAKE-01")


class NoArgs(_Args):
    pass


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _passage(passage: Any, limit: int) -> dict[str, Any]:
    item = {
        "citation_id": passage.citation_id, "document": passage.document_title, "section": passage.section_title,
        "classification": passage.classification, "text": _cut(passage.text, limit),
    }
    if passage.classification == "confidential":
        item["handling"] = CONFIDENTIAL_HANDLING
    return item


def knowledge_toolbox(
    session: KnowledgeSession,
    *,
    include_controls: bool,
    max_calls: int,
    max_result_chars: int,
    on_execution: Any = None,
) -> Toolbox:
    def search(args: SearchArgs) -> dict[str, Any]:
        try:
            passages = session.search(args.query, top_k=args.top_k, document_types=args.document_types)
        except KnowledgeError as exc:
            raise ToolFailure(exc.code, exc.message) from exc
        ids = [p.citation_id for p in passages]
        return {"results": [_passage(p, PREVIEW_CHARS) for p in passages],
                "_audit": {"query": session.audit_safe_text(args.query),
                           "document_types": list(args.document_types or []), "results": ids}}

    def section(args: SectionArgs) -> dict[str, Any]:
        audit = {"citation_id": safe_target(args.citation_id)}
        try:
            passage = session.get_section(args.citation_id)
        except KnowledgeError as exc:
            raise ToolFailure(exc.code, exc.message) from exc
        return {"result": _passage(passage, SECTION_CHARS), "_audit": {**audit, "results": [passage.citation_id]}}

    def documents(_: NoArgs) -> dict[str, Any]:
        listed = session.list_documents()
        return {"results": [{"doc_id": d.doc_id, "version": d.version, "title": d.title,
                             "document_type": d.document_type, "classification": d.classification,
                             "access": d.access} for d in listed],
                "_audit": {"results": [d.doc_id for d in listed]}}

    def control(args: ControlArgs) -> dict[str, Any]:
        audit = {"control_id": safe_target(args.control_id)}
        try:
            info = session.get_control(args.control_id)
        except KnowledgeError as exc:
            raise ToolFailure(exc.code, exc.message) from exc
        return {"result": info.model_dump(), "_audit": audit}

    tools = [
        ToolDefinition("search_knowledge", "Search the internal documents you are allowed to read. Returns passages "
                       "with their citation_id.", SearchArgs, search),
        ToolDefinition("get_knowledge_section", "Read one section in full by its exact citation_id.", SectionArgs,
                       section),
        ToolDefinition("list_knowledge_documents", "List the documents you are allowed to read.", NoArgs, documents),
    ]
    if include_controls:
        tools.append(ToolDefinition("get_control_information", "Look up a control in the control catalogue by its "
                                    "control ID (for example CTL-INTAKE-01).", ControlArgs, control))
    def delivered(name: str, payload: dict[str, Any]) -> None:
        # M7 provenance: record what the model actually received, after the toolbox size cap,
        # not the full sections the session stores for citation checks.
        items = payload.get("results") if name == "search_knowledge" else [payload.get("result")]
        if name in ("search_knowledge", "get_knowledge_section") and isinstance(items, list):
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    session.record_exposure(str(item.get("citation_id")), item["text"])

    session.track_exposure()
    return Toolbox(tools, max_calls=max_calls, max_result_chars=max_result_chars,
                   on_execution=on_execution if callable(on_execution) else None, on_delivered=delivered)


__all__ = ["ToolExecution", "knowledge_toolbox"]
