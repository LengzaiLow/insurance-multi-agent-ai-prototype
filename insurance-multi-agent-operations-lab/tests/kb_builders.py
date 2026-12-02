"""Build small throwaway knowledge bases on disk for loader strictness tests."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_ENTRY = {
    "doc_id": "TST-DOC", "title": "Test Document", "owner_department": "business_operations",
    "classification": "shared", "document_type": "process_procedure", "description": "A test document.",
}
DEFAULT_CONTROL = {"control_id": "CTL-TEST-01", "title": "Test control", "key_control": True, "status": "active",
                   "defined_in": "TST-DOC@2026.1#1"}


def document(
    *, doc_id: str = "TST-DOC", version: str = "2026.1", title: str = "Test Document",
    effective_from: str = "2026-01-01", extra_front_matter: str = "", body: str | None = None,
) -> str:
    body = body if body is not None else "## 1 Purpose\nThis is the purpose of the test document.\n"
    return (
        f"---\ndoc_id: {doc_id}\nversion: {version}\ntitle: {title}\neffective_from: {effective_from}\n"
        f"{extra_front_matter}---\n# {title}\n\n{body}"
    )


def write_kb(
    root: Path,
    *,
    documents: dict[str, str] | None = None,
    catalogue: list[dict] | None = None,
    controls: list[dict] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / "catalogue.json").write_text(
        json.dumps({"schema_version": "1", "documents": catalogue if catalogue is not None else [DEFAULT_ENTRY]}),
        encoding="utf-8",
    )
    (root / "controls.json").write_text(
        json.dumps({"schema_version": "1", "controls": controls if controls is not None else [DEFAULT_CONTROL]}),
        encoding="utf-8",
    )
    for relative, text in (documents if documents is not None else {"business/TST-DOC_2026.1.md": document()}).items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
    return root
