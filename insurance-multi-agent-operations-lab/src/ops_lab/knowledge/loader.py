"""Strict, deterministic loading of the knowledge base from disk.

Loading fails loudly (``KnowledgeDataError``) rather than skipping anything. A silently
dropped control standard is worse than a refusal to start, the same principle as v1's
policy loader.

Trust model:

* ``catalogue.json`` is the **only** source of governance metadata: owner department,
  classification and document type. Front matter that tries to set any of these is
  refused, so a document cannot grant itself wider access.
* Document *text* is untrusted. It is scanned for injected instructions at load time. The
  findings are kept with each section, and agents only ever receive the sanitised text.

Determinism: files are read in sorted order, and the corpus hash covers every file's path
and bytes. The same files therefore always produce the same knowledge base and the same
``corpus_sha256``.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from datetime import date
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ops_lab.canonical import sha256_text
from ops_lab.errors import ControlledError
from ops_lab.knowledge.models import (
    OWNER_FOLDERS,
    CatalogueEntry,
    ControlEntry,
    DocumentVersion,
    Section,
    make_citation_id,
)
from ops_lab.safety import sanitise_text

REQUIRED_KEYS = ("doc_id", "version", "title", "effective_from")
OPTIONAL_KEYS = ("supersedes",)
_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*$")
_NUMBERED = re.compile(r"^([0-9]{1,2}(?:\.[0-9]{1,2})?)\s+(\S.*)$")
_VERSION = re.compile(r"^[0-9]{4}\.[0-9]{1,2}$")
_FILE_NAME = re.compile(r"^(?P<doc>[A-Z][A-Z-]*[A-Z])_(?P<version>[0-9]{4}\.[0-9]{1,2})\.md$")


class KnowledgeDataError(ControlledError):
    """The knowledge base files are missing, malformed or inconsistent."""


def _read_json(path: Path) -> dict[str, Any]:
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise KnowledgeDataError(f"cannot read {path.name}: {exc}") from exc
    if not isinstance(document, dict) or document.get("schema_version") != "1":
        raise KnowledgeDataError(f"{path.name} must be an object with schema_version \"1\"")
    return document


def load_catalogue(path: Path) -> dict[str, CatalogueEntry]:
    records = _read_json(path).get("documents")
    if not isinstance(records, list) or not records:
        raise KnowledgeDataError("catalogue.json must list at least one document")
    entries: dict[str, CatalogueEntry] = {}
    for record in records:
        try:
            entry = CatalogueEntry.model_validate(record)
        except ValidationError as exc:
            raise KnowledgeDataError(f"invalid catalogue entry {record!r}: {exc}") from exc
        if entry.doc_id in entries:
            raise KnowledgeDataError(f"catalogue lists {entry.doc_id} twice")
        entries[entry.doc_id] = entry
    return entries


def load_controls(path: Path) -> dict[str, ControlEntry]:
    records = _read_json(path).get("controls")
    if not isinstance(records, list) or not records:
        raise KnowledgeDataError("controls.json must list at least one control")
    controls: dict[str, ControlEntry] = {}
    for record in records:
        try:
            control = ControlEntry.model_validate(record)
        except ValidationError as exc:
            raise KnowledgeDataError(f"invalid control {record!r}: {exc}") from exc
        if control.control_id in controls:
            raise KnowledgeDataError(f"controls.json lists {control.control_id} twice")
        if control.status == "active" and control.defined_in is None:
            raise KnowledgeDataError(f"active control {control.control_id} must name the section that defines it")
        controls[control.control_id] = control
    return controls


def _front_matter(lines: list[str], name: str) -> tuple[dict[str, str], int]:
    if not lines or lines[0].strip() != "---":
        raise KnowledgeDataError(f"{name}: must start with '---' front matter")
    values: dict[str, str] = {}
    for index in range(1, len(lines)):
        line = lines[index].strip()
        if line == "---":
            missing = [key for key in REQUIRED_KEYS if key not in values]
            if missing:
                raise KnowledgeDataError(f"{name}: front matter is missing {', '.join(missing)}")
            return values, index + 1
        if not line:
            continue
        key, sep, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if not sep or not value:
            raise KnowledgeDataError(f"{name}:{index + 1}: expected 'key: value'")
        if key not in REQUIRED_KEYS + OPTIONAL_KEYS:
            raise KnowledgeDataError(
                f"{name}:{index + 1}: front matter key '{key}' is not allowed "
                "(ownership and classification are set only in catalogue.json)"
            )
        if key in values:
            raise KnowledgeDataError(f"{name}:{index + 1}: duplicate front matter key '{key}'")
        values[key] = value
    raise KnowledgeDataError(f"{name}: front matter is not closed with '---'")


def parse_document(path: Path, *, root: Path, catalogue: dict[str, CatalogueEntry]) -> DocumentVersion:
    relative = path.relative_to(root).as_posix()
    raw = path.read_bytes()
    try:
        text = raw.decode("ascii")
    except UnicodeDecodeError as exc:
        line_number = raw[: exc.start].count(b"\n") + 1
        raise KnowledgeDataError(
            f"{relative}:{line_number}: non-ASCII byte; documents must be plain ASCII"
        ) from exc
    lines = text.replace("\r\n", "\n").split("\n")
    meta, body_start = _front_matter(lines, relative)

    doc_id, version, title = meta["doc_id"], meta["version"], meta["title"]
    entry = catalogue.get(doc_id)
    if entry is None:
        raise KnowledgeDataError(f"{relative}: {doc_id} is not in catalogue.json; unclassified documents are refused")
    if not _VERSION.fullmatch(version):
        raise KnowledgeDataError(f"{relative}: version '{version}' must look like 2026.1")
    match = _FILE_NAME.fullmatch(path.name)
    if match is None or (match["doc"], match["version"]) != (doc_id, version):
        raise KnowledgeDataError(f"{relative}: file must be named {doc_id}_{version}.md")
    if path.parent.name != OWNER_FOLDERS[entry.owner_department]:
        raise KnowledgeDataError(
            f"{relative}: {doc_id} is owned by {entry.owner_department} and must be in "
            f"{OWNER_FOLDERS[entry.owner_department]}/"
        )
    if title != entry.title:
        raise KnowledgeDataError(f"{relative}: title '{title}' differs from the catalogue title '{entry.title}'")
    try:
        effective_from = date.fromisoformat(meta["effective_from"])
    except ValueError as exc:
        raise KnowledgeDataError(f"{relative}: effective_from must be an ISO date") from exc
    supersedes = meta.get("supersedes")
    if supersedes is not None and not _VERSION.fullmatch(supersedes):
        raise KnowledgeDataError(f"{relative}: supersedes '{supersedes}' must be a version")

    sections = _parse_sections(lines, body_start, relative, doc_id, version, title)
    return DocumentVersion(
        entry=entry, version=version, effective_from=effective_from, supersedes=supersedes,
        source_file=relative, file_sha256=sha256_text(text), sections=tuple(sections),
    )


def _parse_sections(
    lines: list[str], start: int, relative: str, doc_id: str, version: str, title: str
) -> list[Section]:
    sections: list[Section] = []
    seen_title = False
    part_number = 0
    sub_number = 0
    part_title = ""
    current: dict[str, Any] | None = None
    part_has_children = False
    part_pending: dict[str, Any] | None = None

    def flush() -> None:
        nonlocal current, part_has_children
        if current is None:
            return
        body = "\n".join(current["lines"]).strip()
        if body:
            location = make_citation_id(doc_id, version, current["number"])
            clean_body, findings = sanitise_text(body, location)
            clean_title, title_findings = sanitise_text(current["title"], f"{location} (title)")
            sections.append(Section(
                doc_id=doc_id, version=version, number=current["number"], title=clean_title or current["title"],
                part_title=current["part_title"], text=body, clean_text=clean_body, sha256=sha256_text(body),
                line=current["line"], source_file=relative, order=len(sections),
                injection_findings=tuple(title_findings + findings),
            ))
        elif current["is_sub"]:
            raise KnowledgeDataError(f"{relative}:{current['line']}: section {current['number']} has no text")
        current = None

    def close_part() -> None:
        if part_pending is not None and not part_has_children and not part_pending["had_text"]:
            raise KnowledgeDataError(f"{relative}:{part_pending['line']}: part {part_pending['number']} is empty")

    for index in range(start, len(lines)):
        line = lines[index]
        line_no = index + 1
        heading = _HEADING.match(line)
        if heading is None:
            if not line.strip():
                if current is not None:
                    current["lines"].append("")
                continue
            if current is None:
                raise KnowledgeDataError(f"{relative}:{line_no}: text outside a numbered section")
            current["lines"].append(line.rstrip())
            if not current["is_sub"]:
                part_pending["had_text"] = True  # type: ignore[index]
            continue
        level = len(heading.group(1))
        heading_text = heading.group(2)
        if level == 1:
            if seen_title or sections or current is not None:
                raise KnowledgeDataError(f"{relative}:{line_no}: only one '# Title' line, before the first section")
            if heading_text != title:
                raise KnowledgeDataError(f"{relative}:{line_no}: '# {heading_text}' does not match the title")
            seen_title = True
            continue
        if not seen_title:
            raise KnowledgeDataError(f"{relative}:{line_no}: the '# Title' line must come first")
        if level > 3:
            raise KnowledgeDataError(f"{relative}:{line_no}: headings deeper than ### are not allowed")
        numbered = _NUMBERED.match(heading_text)
        if numbered is None:
            raise KnowledgeDataError(f"{relative}:{line_no}: heading must start with a section number")
        number, section_title = numbered.group(1), numbered.group(2)
        flush()
        if level == 2:
            close_part()
            if number != str(part_number + 1):
                raise KnowledgeDataError(f"{relative}:{line_no}: expected part {part_number + 1}, found {number}")
            part_number, sub_number, part_title = part_number + 1, 0, section_title
            part_has_children = False
            part_pending = {"number": number, "line": line_no, "had_text": False}
            current = {"number": number, "title": section_title, "part_title": section_title, "line": line_no,
                       "lines": [], "is_sub": False}
        else:
            expected = f"{part_number}.{sub_number + 1}"
            if part_number == 0 or number != expected:
                raise KnowledgeDataError(f"{relative}:{line_no}: expected section {expected}, found {number}")
            if part_pending is not None and part_pending["had_text"]:
                raise KnowledgeDataError(
                    f"{relative}:{line_no}: part {part_number} has its own text and subsections; use one or the other"
                )
            sub_number += 1
            part_has_children = True
            current = {"number": number, "title": section_title, "part_title": part_title, "line": line_no,
                       "lines": [], "is_sub": True}
    flush()
    close_part()
    if not seen_title:
        raise KnowledgeDataError(f"{relative}: missing '# Title' line")
    if not sections:
        raise KnowledgeDataError(f"{relative}: no sections")
    return sections


def link_versions(versions: list[DocumentVersion]) -> list[DocumentVersion]:
    """Order one document's versions, check the supersedes chain and set ``effective_to``."""
    ordered = sorted(versions, key=lambda v: v.effective_from)
    doc_id = ordered[0].doc_id
    seen_versions: set[str] = set()
    linked: list[DocumentVersion] = []
    for index, current in enumerate(ordered):
        if current.version in seen_versions:
            raise KnowledgeDataError(f"{doc_id} version {current.version} appears twice")
        seen_versions.add(current.version)
        previous = ordered[index - 1] if index else None
        if previous is not None:
            if current.effective_from == previous.effective_from:
                raise KnowledgeDataError(f"{doc_id} {previous.version} and {current.version} share an effective date")
            if tuple(map(int, current.version.split("."))) <= tuple(map(int, previous.version.split("."))):
                raise KnowledgeDataError(f"{doc_id} {current.version} takes effect after {previous.version} "
                                         "but has a lower version number")
            if current.supersedes != previous.version:
                raise KnowledgeDataError(f"{doc_id} {current.version} must declare 'supersedes: {previous.version}'")
        elif current.supersedes is not None:
            raise KnowledgeDataError(f"{doc_id} {current.version} supersedes {current.supersedes}, which does not exist")
        following = ordered[index + 1] if index + 1 < len(ordered) else None
        linked.append(replace(current, effective_to=following.effective_from if following else None))
    return linked


def load_documents(root: Path, catalogue: dict[str, CatalogueEntry]) -> list[DocumentVersion]:
    files = sorted(path for path in root.rglob("*.md") if path.name != "README.md")
    if not files:
        raise KnowledgeDataError(f"no documents found under {root}")
    by_doc: dict[str, list[DocumentVersion]] = {}
    for path in files:
        document = parse_document(path, root=root, catalogue=catalogue)
        by_doc.setdefault(document.doc_id, []).append(document)
    missing = sorted(set(catalogue) - set(by_doc))
    if missing:
        raise KnowledgeDataError(f"catalogue lists documents with no file: {', '.join(missing)}")
    linked: list[DocumentVersion] = []
    for doc_id in sorted(by_doc):
        linked.extend(link_versions(by_doc[doc_id]))
    return linked


def corpus_sha256(root: Path) -> str:
    """One hash over every knowledge base file (path and bytes), in sorted order."""
    parts = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        relative = path.relative_to(root).as_posix()
        parts.append(f"{relative}\n{hashlib.sha256(path.read_bytes()).hexdigest()}")
    return sha256_text("\n".join(parts))
