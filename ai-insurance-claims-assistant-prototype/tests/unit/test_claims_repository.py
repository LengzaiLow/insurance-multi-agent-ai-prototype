"""Loading claim files and retrieving claims by ID."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import pytest

from claims_assistant.claims_repository import (
    ClaimNotFoundError,
    ClaimsDataError,
    ClaimsRepository,
    InvalidClaimIdError,
    normalise_claim_id,
)

# --------------------------------------------------------------------------
# Claim IDs
# --------------------------------------------------------------------------


@pytest.mark.parametrize("raw", ["CLM-1002", "clm-1002", "  CLM-1002  ", "Clm-1002\n"])
def test_claim_ids_are_normalised(raw: str) -> None:
    assert normalise_claim_id(raw) == "CLM-1002"


@pytest.mark.parametrize(
    "raw",
    [
        pytest.param("", id="empty"),
        pytest.param("1002", id="no-prefix"),
        pytest.param("CLM-12", id="too-few-digits"),
        pytest.param("CLM-1002; DROP TABLE claims", id="trailing-junk"),
        pytest.param("CLM-١٠٠٢", id="non-ascii-digits"),
        pytest.param(None, id="none"),
        pytest.param(1002, id="number"),
    ],
)
def test_malformed_claim_ids_are_rejected(raw: object) -> None:
    with pytest.raises(InvalidClaimIdError):
        normalise_claim_id(raw)


# --------------------------------------------------------------------------
# Retrieval
# --------------------------------------------------------------------------


def test_sample_dataset_loads_without_issues(sample_repository: ClaimsRepository) -> None:
    assert len(sample_repository) == 16
    assert sample_repository.issues == []
    assert sample_repository.claim_ids()[0] == "CLM-1001"


def test_get_returns_the_matching_record(sample_repository: ClaimsRepository) -> None:
    record = sample_repository.get("clm-1002")

    assert record["claim_id"] == "CLM-1002"
    assert record["incident"]["type"] == "theft"


def test_unknown_claim_id_raises_not_found(sample_repository: ClaimsRepository) -> None:
    with pytest.raises(ClaimNotFoundError, match="CLM-9999"):
        sample_repository.get("CLM-9999")


def test_get_returns_an_independent_copy(sample_repository: ClaimsRepository) -> None:
    first = sample_repository.get("CLM-1001")
    first["vehicle"]["make"] = "Changed by caller"

    assert sample_repository.get("CLM-1001")["vehicle"]["make"] == "Toyota"


def test_membership_check_accepts_any_input(sample_repository: ClaimsRepository) -> None:
    assert "clm-1001" in sample_repository
    assert "CLM-9999" not in sample_repository
    assert "not an id" not in sample_repository


# --------------------------------------------------------------------------
# Record-level problems: skipped and reported, the rest still loads
# --------------------------------------------------------------------------


def test_unusable_records_are_skipped_and_reported() -> None:
    repository = ClaimsRepository.from_records([
        {"claim_id": "CLM-1001"},
        "not an object",
        {"policy": {}},  # no claim_id
        {"claim_id": "bad-id"},
    ])

    assert repository.claim_ids() == ["CLM-1001"]
    assert [issue.record_index for issue in repository.issues] == [1, 2, 3]
    assert repository.issues[2].claim_id == "bad-id"


def test_duplicate_claim_ids_exclude_every_copy() -> None:
    repository = ClaimsRepository.from_records([
        {"claim_id": "CLM-1001", "version": 1},
        {"claim_id": "CLM-1002"},
        {"claim_id": "clm-1001", "version": 2},  # same ID after normalising
    ])

    assert repository.claim_ids() == ["CLM-1002"]
    assert repository.issues[0].claim_id == "CLM-1001"
    with pytest.raises(ClaimNotFoundError, match="appears 2 times"):
        repository.get("CLM-1001")


# --------------------------------------------------------------------------
# File-level problems: refuse to load
# --------------------------------------------------------------------------


def test_missing_file_raises_data_error(tmp_path: Path) -> None:
    with pytest.raises(ClaimsDataError, match="not found"):
        ClaimsRepository.from_json_file(tmp_path / "missing.json")


def test_invalid_json_reports_the_line_number(write_claims_file: Callable[..., Path]) -> None:
    path = write_claims_file('{"claims": [\n  {"claim_id": "CLM-1001",}\n]}')

    with pytest.raises(ClaimsDataError, match="line 2"):
        ClaimsRepository.from_json_file(path)


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param([], id="top-level-list"),
        pytest.param({"claims": {}}, id="claims-not-a-list"),
        pytest.param({"records": []}, id="no-claims-key"),
        pytest.param("just text", id="top-level-string"),
    ],
)
def test_wrong_top_level_structure_raises(write_claims_file: Callable[..., Path], payload: object) -> None:
    path = write_claims_file(json.dumps(payload))

    with pytest.raises(ClaimsDataError, match="'claims' list"):
        ClaimsRepository.from_json_file(path)


def test_non_standard_nan_is_rejected(write_claims_file: Callable[..., Path]) -> None:
    path = write_claims_file('{"claims": [{"claim_id": "CLM-1001", "estimated_repair_cost_aud": NaN}]}')

    with pytest.raises(ClaimsDataError, match="NaN"):
        ClaimsRepository.from_json_file(path)


def test_duplicate_keys_are_rejected(write_claims_file: Callable[..., Path]) -> None:
    # Plain json.loads would silently keep only the second claim_id.
    path = write_claims_file('{"claims": [{"claim_id": "CLM-1001", "claim_id": "CLM-1002"}]}')

    with pytest.raises(ClaimsDataError, match="duplicate key 'claim_id'"):
        ClaimsRepository.from_json_file(path)


def test_utf8_byte_order_mark_is_accepted(tmp_path: Path) -> None:
    path = tmp_path / "claims.json"
    path.write_bytes(b"\xef\xbb\xbf" + json.dumps({"claims": [{"claim_id": "CLM-1001"}]}).encode())

    assert ClaimsRepository.from_json_file(path).claim_ids() == ["CLM-1001"]


def test_empty_claims_list_loads_as_an_empty_repository(write_claims_file: Callable[..., Path]) -> None:
    repository = ClaimsRepository.from_json_file(write_claims_file({"claims": []}))

    assert len(repository) == 0
    assert repository.issues == []
