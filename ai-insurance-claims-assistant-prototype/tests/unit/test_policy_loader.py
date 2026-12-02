"""Parsing fictional policy Markdown into citable clauses."""

from __future__ import annotations

from pathlib import Path

import pytest

from claims_assistant.policies import (
    PolicyDataError,
    PolicyLibrary,
    PolicyNotFoundError,
    parse_citation_id,
    parse_policy_markdown,
)

VALID = """---
product_id: TST-COMP
version: 2025.1
title: Test Policy
effective_from: 2025-07-01
---

# Test policy (document title is ignored)

> Notice text before the first numbered section is ignored.

## 1 Cover

### 1.1 Theft
We cover theft of your car.

### 1.2 Fire
We cover fire damage.
Second line of the fire clause.

## 2 Exclusions

Part 2 introduction text.

### 2.1 Racing
We do not cover racing.
"""


def test_parses_clauses_with_citation_ids() -> None:
    document = parse_policy_markdown(VALID, "test.md")

    assert document.key == ("TST-COMP", "2025.1")
    assert document.title == "Test Policy"
    assert document.effective_from.isoformat() == "2025-07-01"
    # "## 1 Cover" has no text of its own, so it is not a clause; "## 2" has text, so it is.
    assert [clause.citation_id for clause in document.clauses] == [
        "TST-COMP@2025.1#1.1",
        "TST-COMP@2025.1#1.2",
        "TST-COMP@2025.1#2",
        "TST-COMP@2025.1#2.1",
    ]


def test_clause_text_part_title_and_line_number() -> None:
    clauses = {clause.section: clause for clause in parse_policy_markdown(VALID, "test.md").clauses}
    source_lines = VALID.splitlines()

    fire = clauses["1.2"]
    assert fire.title == "Fire"
    assert fire.part_title == "Cover"
    assert fire.text == "We cover fire damage. Second line of the fire clause."
    assert fire.source_file == "test.md"
    assert source_lines[fire.line - 1] == "### 1.2 Fire"


def _replace(old: str, new: str) -> str:
    assert old in VALID
    return VALID.replace(old, new, 1)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        pytest.param(VALID.split("---", 2)[2], "front-matter", id="no-front-matter"),
        pytest.param(_replace("effective_from: 2025-07-01\n---", "effective_from: 2025-07-01"), "never closed", id="unclosed"),
        pytest.param(_replace("title: Test Policy\n", ""), "missing title", id="missing-title"),
        pytest.param(_replace("title: Test Policy", "title: Test Policy\ncolour: red"), "unknown front-matter key", id="unknown-key"),
        pytest.param(_replace("product_id: TST-COMP", "product_id: comp"), "invalid product_id", id="bad-product"),
        pytest.param(_replace("version: 2025.1", "version: 2025"), "invalid version", id="bad-version"),
        pytest.param(_replace("effective_from: 2025-07-01", "effective_from: 2025/07/01"), "effective_from", id="bad-date"),
        pytest.param(_replace("### 1.2 Fire", "### 1.1 Fire"), "appears twice", id="duplicate-section"),
        pytest.param(_replace("### 2.1 Racing", "### 3.1 Racing"), "not inside part", id="section-outside-part"),
        pytest.param(_replace("## 1 Cover", "## 1.5 Cover"), "whole numbers", id="decimal-part"),
        pytest.param(VALID.split("# Test policy")[0], "no numbered clauses", id="no-clauses"),
    ],
)
def test_malformed_policy_files_are_rejected(text: str, message: str) -> None:
    with pytest.raises(PolicyDataError, match=message):
        parse_policy_markdown(text, "test.md")


# --------------------------------------------------------------------------
# Library
# --------------------------------------------------------------------------


def _write_policy(folder: Path, name: str, version: str = "2025.1", product: str = "TST-COMP") -> None:
    text = VALID.replace("version: 2025.1", f"version: {version}").replace("product_id: TST-COMP", f"product_id: {product}")
    (folder / name).write_text(text, encoding="utf-8")


def test_library_loads_every_markdown_file_except_readme(tmp_path: Path) -> None:
    _write_policy(tmp_path, "a.md", version="2024.1")
    _write_policy(tmp_path, "b.md", version="2025.1")
    (tmp_path / "README.md").write_text("Not a policy", encoding="utf-8")

    library = PolicyLibrary.from_directory(tmp_path)

    assert len(library) == 2
    assert [document.version for document in library.documents()] == ["2024.1", "2025.1"]
    assert library.has_policy("TST-COMP", "2024.1")
    assert not library.has_policy("TST-COMP", "2023.1")


def test_the_same_policy_version_in_two_files_is_rejected(tmp_path: Path) -> None:
    _write_policy(tmp_path, "a.md")
    _write_policy(tmp_path, "b.md")

    with pytest.raises(PolicyDataError, match="defined twice"):
        PolicyLibrary.from_directory(tmp_path)


def test_missing_or_empty_policy_folder_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(PolicyDataError, match="not found"):
        PolicyLibrary.from_directory(tmp_path / "missing")
    with pytest.raises(PolicyDataError, match="no policy files"):
        PolicyLibrary.from_directory(tmp_path)


def test_clause_lookup_by_citation_id(tmp_path: Path) -> None:
    _write_policy(tmp_path, "a.md")
    library = PolicyLibrary.from_directory(tmp_path)

    assert library.get_clause("TST-COMP@2025.1#1.2").title == "Fire"
    with pytest.raises(PolicyNotFoundError, match="no clause"):
        library.get_clause("TST-COMP@2025.1#9.9")
    with pytest.raises(PolicyNotFoundError, match="not a valid citation ID"):
        library.get_clause("section 1.2")
    with pytest.raises(PolicyNotFoundError, match="no policy wording"):
        library.clauses_for("TST-COMP", "2030.1")


def test_parse_citation_id() -> None:
    assert parse_citation_id("FMI-COMP@2025.1#3.3") == ("FMI-COMP", "2025.1", "3.3")
    with pytest.raises(PolicyNotFoundError):
        parse_citation_id("FMI-COMP#3.3")
