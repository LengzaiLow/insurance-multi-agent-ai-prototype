"""Structural boundaries: production code never depends on the evaluation package or its data."""

from __future__ import annotations

import ast
from pathlib import Path

from ops_lab.config import PROJECT_ROOT, Settings

SRC = PROJECT_ROOT / "src" / "ops_lab"
EVALUATION_DATA = PROJECT_ROOT / "data" / "evaluation"


def imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            found.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            found.add(node.module)
            found.update(f"{node.module}.{alias.name}" for alias in node.names)
    return found


def production_modules() -> list[Path]:
    return [p for p in SRC.rglob("*.py") if "evaluation" not in p.relative_to(SRC).parts]


def test_no_production_module_imports_the_evaluation_package() -> None:
    offenders = [str(p.relative_to(SRC)) for p in production_modules()
                 if any(m == "ops_lab.evaluation" or m.startswith("ops_lab.evaluation.") for m in imported_modules(p))]
    assert production_modules() and offenders == []


def test_no_production_module_names_the_evaluation_data_folder() -> None:
    offenders = [str(p.relative_to(SRC)) for p in production_modules()
                 if "data/evaluation" in p.read_text(encoding="utf-8").replace("\\", "/")
                 or '"evaluation"' in p.read_text(encoding="utf-8")]
    assert offenders == []


def test_the_knowledge_base_folder_does_not_contain_the_evaluation_data() -> None:
    knowledge = Settings().knowledge_dir.resolve()
    assert knowledge == (PROJECT_ROOT / "data" / "knowledge").resolve()
    assert knowledge not in EVALUATION_DATA.resolve().parents and EVALUATION_DATA.resolve() != knowledge
    assert not EVALUATION_DATA.resolve().is_relative_to(knowledge)
