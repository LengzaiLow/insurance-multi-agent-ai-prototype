"""Load fictional policy wording from Markdown into citable clauses.

File format (see data/policies/README.md)::

    ---
    product_id: FMI-COMP
    version: 2025.1
    title: FMI Comprehensive Car Insurance
    effective_from: 2025-07-01
    ---
    # Document title                (ignored)
    ## 3 Excess                     (part heading)
    ### 3.3 Windscreen excess       (clause heading)
    Clause text ...

Every numbered section that has text becomes a ``PolicyClause`` with a stable citation
ID ``PRODUCT@VERSION#SECTION`` (e.g. ``FMI-COMP@2025.1#3.3``) plus its source file and
line number, so any statement in a report can be traced to the exact wording.

Parsing is strict. A malformed policy file raises ``PolicyDataError`` instead of quietly
dropping clauses: a silently missing exclusion is worse than a loud failure.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict, computed_field

from claims_assistant.claim_schema import POLICY_VERSION_PATTERN, PRODUCT_ID_PATTERN, check_iso_date
from claims_assistant.config import PROJECT_ROOT

logger = logging.getLogger(__name__)

_HEADING = re.compile(r"(#{2,3})\s+([0-9]+(?:\.[0-9]+)?)\s+(\S.*?)\s*")
_CITATION_ID = re.compile(
    r"(?P<product>[A-Z]{2,6}-[A-Z]{2,8})@(?P<version>[0-9]{4}\.[0-9]{1,2})#(?P<section>[0-9]+(?:\.[0-9]+)?)"
)
_REQUIRED_KEYS = ("product_id", "version", "title")
_ALLOWED_KEYS = frozenset({*_REQUIRED_KEYS, "effective_from"})


class PolicyDataError(Exception):
    """A policy file or folder is missing or malformed."""


class PolicyNotFoundError(LookupError):
    """No policy wording (or clause) exists for the requested identifier."""


def make_citation_id(product_id: str, version: str, section: str) -> str:
    return f"{product_id}@{version}#{section}"


def parse_citation_id(citation_id: str) -> tuple[str, str, str]:
    """Split ``"FMI-COMP@2025.1#3.3"`` into ``("FMI-COMP", "2025.1", "3.3")``."""
    match = _CITATION_ID.fullmatch(citation_id.strip()) if isinstance(citation_id, str) else None
    if match is None:
        raise PolicyNotFoundError(f"'{citation_id}' is not a valid citation ID (e.g. FMI-COMP@2025.1#3.3)")
    return match["product"], match["version"], match["section"]


class PolicyClause(BaseModel):
    """One numbered section of a policy document: the unit of retrieval and citation."""

    model_config = ConfigDict(frozen=True)

    product_id: str
    version: str
    section: str  # e.g. "3.3"
    title: str  # e.g. "Windscreen excess"
    part_title: str  # e.g. "Excess"
    text: str
    source_file: str  # repository-relative path
    line: int  # 1-based line of the clause heading in source_file

    @computed_field
    @property
    def citation_id(self) -> str:
        return make_citation_id(self.product_id, self.version, self.section)


class PolicyDocument(BaseModel):
    """One version of one policy product."""

    model_config = ConfigDict(frozen=True)

    product_id: str
    version: str
    title: str
    effective_from: date | None = None
    source_file: str
    clauses: tuple[PolicyClause, ...]

    @property
    def key(self) -> tuple[str, str]:
        return (self.product_id, self.version)


def parse_policy_markdown(text: str, source_file: str) -> PolicyDocument:
    """Parse one policy file's text. ``source_file`` is only used for messages and citations."""
    lines = text.splitlines()
    meta, body_start = _parse_front_matter(lines, source_file)
    clauses = _parse_clauses(lines, body_start, meta["product_id"], meta["version"], source_file)
    effective_from = date.fromisoformat(meta["effective_from"]) if meta.get("effective_from") else None
    return PolicyDocument(
        product_id=meta["product_id"],
        version=meta["version"],
        title=meta["title"],
        effective_from=effective_from,
        source_file=source_file,
        clauses=clauses,
    )


def _parse_front_matter(lines: list[str], source_file: str) -> tuple[dict[str, str], int]:
    if not lines or lines[0].strip() != "---":
        raise PolicyDataError(f"{source_file}: must start with a '---' front-matter block")
    meta: dict[str, str] = {}
    closed = False
    for index in range(1, len(lines)):
        line = lines[index].strip()
        if line == "---":
            closed = True
            break
        if not line:
            continue
        if line.startswith("#"):
            # A heading inside the front matter means the closing '---' is missing.
            break
        key, separator, value = line.partition(":")
        key, value = key.strip(), value.strip().strip("\"'")
        if not separator:
            raise PolicyDataError(f"{source_file}:{index + 1}: expected 'key: value' in front matter")
        if key not in _ALLOWED_KEYS:
            raise PolicyDataError(f"{source_file}:{index + 1}: unknown front-matter key '{key}'")
        if key in meta:
            raise PolicyDataError(f"{source_file}:{index + 1}: front-matter key '{key}' appears twice")
        meta[key] = value
    if not closed:
        raise PolicyDataError(f"{source_file}: front-matter block is never closed with '---'")

    missing = [key for key in _REQUIRED_KEYS if not meta.get(key)]
    if missing:
        raise PolicyDataError(f"{source_file}: front matter is missing {', '.join(missing)}")
    if PRODUCT_ID_PATTERN.fullmatch(meta["product_id"]) is None:
        raise PolicyDataError(f"{source_file}: invalid product_id '{meta['product_id']}'")
    if POLICY_VERSION_PATTERN.fullmatch(meta["version"]) is None:
        raise PolicyDataError(f"{source_file}: invalid version '{meta['version']}'")
    if meta.get("effective_from") and check_iso_date(meta["effective_from"]) is not None:
        raise PolicyDataError(f"{source_file}: effective_from must be a YYYY-MM-DD date")
    return meta, index + 1


def _parse_clauses(
    lines: list[str], start: int, product_id: str, version: str, source_file: str
) -> tuple[PolicyClause, ...]:
    sections: list[dict] = []
    current: dict | None = None
    part_number: str | None = None
    part_title = ""

    for index in range(start, len(lines)):
        line = lines[index]
        heading = _HEADING.fullmatch(line.rstrip())
        if heading:
            hashes, number, title = heading.groups()
            if len(hashes) == 2:
                if "." in number:
                    raise PolicyDataError(f"{source_file}:{index + 1}: part headings (##) must be whole numbers")
                part_number, part_title = number, title
                section_part_title = title
            else:
                if part_number is None or not number.startswith(f"{part_number}."):
                    raise PolicyDataError(
                        f"{source_file}:{index + 1}: section {number} is not inside part {part_number}"
                    )
                section_part_title = part_title
            current = {"number": number, "title": title, "part_title": section_part_title,
                       "line": index + 1, "body": []}
            sections.append(current)
        elif line.lstrip().startswith("#"):
            current = None  # an unnumbered heading (e.g. the document title) ends a section
        elif current is not None:
            current["body"].append(line)

    clauses: list[PolicyClause] = []
    seen: set[str] = set()
    for section in sections:
        if section["number"] in seen:
            raise PolicyDataError(f"{source_file}:{section['line']}: section {section['number']} appears twice")
        seen.add(section["number"])
        text = " ".join(part.strip() for part in section["body"] if part.strip())
        if not text:
            continue  # a part heading with no text of its own
        clauses.append(PolicyClause(
            product_id=product_id, version=version, section=section["number"], title=section["title"],
            part_title=section["part_title"], text=text, source_file=source_file, line=section["line"],
        ))
    if not clauses:
        raise PolicyDataError(f"{source_file}: no numbered clauses with text were found")
    return tuple(clauses)


class PolicyLibrary:
    """All loaded policy documents, addressable by (product, version) or citation ID."""

    def __init__(self, documents: Iterable[PolicyDocument]) -> None:
        self._documents: dict[tuple[str, str], PolicyDocument] = {}
        for document in documents:
            if document.key in self._documents:
                other = self._documents[document.key].source_file
                raise PolicyDataError(
                    f"policy {document.product_id}@{document.version} is defined twice "
                    f"({other} and {document.source_file})"
                )
            self._documents[document.key] = document
        self._clauses = {
            clause.citation_id: clause for document in self._documents.values() for clause in document.clauses
        }

    @classmethod
    def from_directory(cls, directory: Path | str) -> PolicyLibrary:
        """Load every ``*.md`` file in ``directory`` except README.md."""
        directory = Path(directory)
        if not directory.is_dir():
            raise PolicyDataError(f"policy folder not found: {directory}")
        files = sorted(path for path in directory.glob("*.md") if path.name.lower() != "readme.md")
        if not files:
            raise PolicyDataError(f"no policy files (*.md) found in {directory}")
        documents = []
        for path in files:
            try:
                text = path.read_text(encoding="utf-8-sig")
            except (OSError, UnicodeDecodeError) as exc:
                raise PolicyDataError(f"could not read policy file {path}: {exc}") from exc
            documents.append(parse_policy_markdown(text, _display_path(path)))
        library = cls(documents)
        logger.info("Loaded %d policy document(s) with %d clause(s) from %s",
                    len(library), len(library._clauses), directory)
        return library

    def documents(self) -> list[PolicyDocument]:
        return [self._documents[key] for key in sorted(self._documents)]

    def has_policy(self, product_id: str, version: str) -> bool:
        return (product_id, version) in self._documents

    def get_document(self, product_id: str, version: str) -> PolicyDocument:
        try:
            return self._documents[(product_id, version)]
        except KeyError:
            raise PolicyNotFoundError(f"no policy wording for {product_id}@{version}") from None

    def clauses_for(self, product_id: str, version: str) -> tuple[PolicyClause, ...]:
        return self.get_document(product_id, version).clauses

    def get_clause(self, citation_id: str) -> PolicyClause:
        parse_citation_id(citation_id)  # raises for malformed IDs
        try:
            return self._clauses[citation_id.strip()]
        except KeyError:
            raise PolicyNotFoundError(f"no clause with citation ID {citation_id}") from None

    def __len__(self) -> int:
        return len(self._documents)


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name
