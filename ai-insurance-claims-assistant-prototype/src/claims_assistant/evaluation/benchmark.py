"""Load the hand-labelled evaluation benchmark and the labelled retrieval query set."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from claims_assistant.config import PROJECT_ROOT

DEFAULT_BENCHMARK = PROJECT_ROOT / "evaluation" / "benchmark.json"
DEFAULT_QUERY_SET = PROJECT_ROOT / "evaluation" / "retrieval_queries.json"


class BenchmarkCase(BaseModel):
    model_config = ConfigDict(frozen=True)

    claim_id: str
    expected_missing: list[str]
    expected_invalid: list[str]
    relevant_sections: list[str]  # citation IDs
    notes: str = ""


class Benchmark(BaseModel):
    model_config = ConfigDict(frozen=True)

    description: str
    as_of: date
    labelled_on: date
    cases: list[BenchmarkCase]


class LabelledQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    policy: str  # "FMI-COMP@2025.1"
    query: str
    relevant_sections: list[str]  # section numbers within that policy
    note: str = ""


def load_benchmark(path: Path = DEFAULT_BENCHMARK) -> Benchmark:
    return Benchmark.model_validate_json(Path(path).read_text(encoding="utf-8"))


def load_query_set(path: Path = DEFAULT_QUERY_SET) -> list[LabelledQuery]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [LabelledQuery.model_validate(item) for item in data["queries"]]
