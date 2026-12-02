"""Shared pytest fixtures."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from claims_assistant.claims_repository import ClaimsRepository
from claims_assistant.config import PROJECT_ROOT

SAMPLE_CLAIMS_PATH = PROJECT_ROOT / "data" / "claims" / "claims.json"

# A fully complete collision claim, defined here rather than read from the
# sample file so unit tests do not depend on the sample data.
_COMPLETE_COLLISION: dict[str, Any] = {
    "claim_id": "CLM-9001",
    "policy": {"policy_number": "PN-100001", "product_id": "FMI-COMP", "version": "2025.1"},
    "claimant": {"name": "Test Claimant", "phone": "(03) 5550 0001", "email": "test.claimant@example.com"},
    "incident": {
        "date": "2026-08-14",
        "time": "17:40",
        "location": "Box Hill, VIC",
        "type": "collision",
        "description": "Rear-ended while stopped at a red light. No injuries.",
    },
    "vehicle": {"registration": "SYN001", "make": "Toyota", "model": "Corolla", "year": 2019},
    "driver": {"name": "Test Claimant", "is_policyholder": True},
    "third_party": {
        "involved": True,
        "name": "Other Driver",
        "vehicle_registration": "XQZ001",
        "insurer": "Example General Insurance (fictional)",
    },
    "date_reported": "2026-08-15",
    "estimated_repair_cost_aud": 3850.0,
    "supporting_documents": ["photos", "repair_quote"],
}


@pytest.fixture
def as_of() -> date:
    """Fixed assessment date so date-dependent results never drift over time."""
    return date(2026, 11, 11)


@pytest.fixture
def complete_record() -> dict[str, Any]:
    """A complete collision record. Each test gets its own copy to modify."""
    return copy.deepcopy(_COMPLETE_COLLISION)


@pytest.fixture
def sample_claims_path() -> Path:
    return SAMPLE_CLAIMS_PATH


@pytest.fixture
def sample_repository() -> ClaimsRepository:
    return ClaimsRepository.from_json_file(SAMPLE_CLAIMS_PATH)


@pytest.fixture
def write_claims_file(tmp_path: Path) -> Callable[..., Path]:
    """Write JSON (a Python object) or raw text to a temporary claims file."""

    def write(content: Any, name: str = "claims.json") -> Path:
        path = tmp_path / name
        text = content if isinstance(content, str) else json.dumps(content)
        path.write_text(text, encoding="utf-8")
        return path

    return write
