"""The sample dataset end to end: every claim validated against hand-written expectations.

This table is the seed of the Milestone 5 benchmark. If you change
data/claims/claims.json, update EXPECTED here in the same commit.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from claims_assistant.claims_repository import ClaimsRepository
from claims_assistant.validation import MISSING_STATUSES, FieldStatus, validate_claim

pytestmark = pytest.mark.integration

# claim_id -> expected outcome at the fixed assessment date 2026-11-11.
#   missing: field -> how it is missing (absent / null / empty)
#   invalid: field -> rule_id that flagged it
EXPECTED: dict[str, dict[str, Any]] = {
    "CLM-1001": {"complete": True},
    "CLM-1002": {"complete": False, "missing": {"police_report_number": "absent"}},
    "CLM-1003": {"complete": False, "missing": {"claimant.phone": "empty", "vehicle.registration": "null"}},
    "CLM-1004": {
        "complete": False,
        "missing": {"third_party.name": "absent", "third_party.vehicle_registration": "empty"},
        "invalid": {"date_reported": "reported_before_incident"},
    },
    "CLM-1005": {
        "complete": False,
        "invalid": {"incident.date": "invalid_value", "vehicle.year": "invalid_value"},
    },
    "CLM-1006": {"complete": True},
    "CLM-1007": {
        "complete": False,
        "missing": {"driver.name": "absent", "driver.is_policyholder": "absent"},
        "unrecognised": ["priority"],
    },
    "CLM-1008": {
        "complete": False,
        "invalid": {
            "incident.date": "date_in_future",
            "date_reported": "reported_before_incident",
            "estimated_repair_cost_aud": "invalid_value",
            "supporting_documents": "invalid_value",
        },
    },
    "CLM-1009": {"complete": False, "missing": {"policy.version": "absent", "third_party.involved": "null"}},
    "CLM-1010": {"complete": True},
    "CLM-1011": {"complete": True},
    "CLM-1012": {"complete": True},
    "CLM-1013": {"complete": True},
    "CLM-1014": {"complete": True},
    "CLM-1015": {"complete": False, "missing": {"claimant.phone": "null"}, "invalid": {"incident.time": "invalid_value"}},
    "CLM-1016": {"complete": True},
}


def test_expectations_cover_every_sample_claim(sample_repository: ClaimsRepository) -> None:
    assert set(sample_repository.claim_ids()) == set(EXPECTED)


@pytest.mark.parametrize("claim_id", sorted(EXPECTED))
def test_sample_claim_matches_expected_findings(
    sample_repository: ClaimsRepository, as_of: date, claim_id: str
) -> None:
    expected = EXPECTED[claim_id]

    report = validate_claim(sample_repository.get(claim_id), as_of=as_of)

    missing = {f.field_path: str(f.status) for f in report.findings if f.status in MISSING_STATUSES}
    invalid = {f.field_path: f.rule_id for f in report.findings if f.status is FieldStatus.INVALID}
    assert missing == expected.get("missing", {})
    assert invalid == expected.get("invalid", {})
    assert report.unrecognised_fields == expected.get("unrecognised", [])
    assert report.complete is expected["complete"]


# --------------------------------------------------------------------------
# Synthetic-data safeguards
# --------------------------------------------------------------------------


def test_dataset_is_labelled_synthetic(sample_claims_path: Path) -> None:
    payload = json.loads(sample_claims_path.read_text(encoding="utf-8"))

    assert "SYNTHETIC" in payload["_notice"]


def test_sample_emails_use_reserved_example_domains(sample_repository: ClaimsRepository) -> None:
    reserved = {"example.com", "example.org", "example.net"}
    for claim_id in sample_repository.claim_ids():
        email = sample_repository.get(claim_id).get("claimant", {}).get("email")
        if email:
            assert email.rsplit("@", 1)[-1] in reserved, f"{claim_id} uses a non-reserved email domain"


def test_dataset_does_not_name_real_insurer_brands(sample_claims_path: Path) -> None:
    # The project must never present fictional data as a real insurer's.
    text = sample_claims_path.read_text(encoding="utf-8")
    real_brands = re.compile(r"\b(IAG|NRMA|CGU|SGIO|SGIC|WFI|RACV)\b")

    assert real_brands.search(text) is None
