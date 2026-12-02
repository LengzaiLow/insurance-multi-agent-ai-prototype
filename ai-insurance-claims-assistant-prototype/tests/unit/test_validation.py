"""Deterministic validation: absent, null, empty and invalid are kept distinct."""

from __future__ import annotations

import copy
import json
from datetime import date
from typing import Any

import pytest

from claims_assistant.claim_schema import FieldSpec, Requirement, check_iso_date, check_text
from claims_assistant.validation import (
    FieldStatus,
    ValidationFinding,
    ValidationReport,
    resolve_field,
    validate_claim,
)

_DELETE = object()


def set_path(record: dict[str, Any], path: str, value: Any) -> None:
    """Set (or, with _DELETE, remove) a dotted path such as "incident.date"."""
    *parents, leaf = path.split(".")
    target = record
    for key in parents:
        target = target[key]
    if value is _DELETE:
        del target[leaf]
    else:
        target[leaf] = value


def findings_for(report: ValidationReport, path: str) -> list[ValidationFinding]:
    return [finding for finding in report.findings if finding.field_path == path]


# --------------------------------------------------------------------------
# resolve_field: the four kinds of "missing"
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("record", "path", "expected"),
    [
        pytest.param({"a": 1}, "b", FieldStatus.ABSENT, id="key-absent"),
        pytest.param({"a": None}, "a", FieldStatus.NULL, id="null"),
        pytest.param({"a": ""}, "a", FieldStatus.EMPTY, id="empty-string"),
        pytest.param({"a": " \t "}, "a", FieldStatus.EMPTY, id="whitespace-only"),
        pytest.param({"a": []}, "a", FieldStatus.EMPTY, id="empty-list"),
        pytest.param({"a": {}}, "a", FieldStatus.EMPTY, id="empty-object"),
        pytest.param({"a": False}, "a", FieldStatus.PRESENT, id="false-is-an-answer"),
        pytest.param({"a": 0}, "a", FieldStatus.PRESENT, id="zero-is-an-answer"),
        pytest.param({}, "a.b", FieldStatus.ABSENT, id="parent-absent"),
        pytest.param({"a": None}, "a.b", FieldStatus.NULL, id="parent-null"),
        pytest.param({"a": "text"}, "a.b", FieldStatus.INVALID, id="parent-not-an-object"),
        pytest.param({"a": {"b": "x"}}, "a.b", FieldStatus.PRESENT, id="nested-present"),
    ],
)
def test_resolve_field_classifies_what_it_finds(record: dict[str, Any], path: str, expected: FieldStatus) -> None:
    assert resolve_field(record, path).status is expected


# --------------------------------------------------------------------------
# Complete record and missing required fields
# --------------------------------------------------------------------------


def test_complete_record_has_no_findings(complete_record: dict[str, Any], as_of: date) -> None:
    report = validate_claim(complete_record, as_of=as_of)

    assert report.complete is True
    assert report.findings == []
    assert report.unrecognised_fields == []
    assert {"claim_id", "incident.date", "vehicle.year", "third_party.name"} <= set(report.present_fields)


@pytest.mark.parametrize(
    ("value", "expected_status"),
    [
        pytest.param(_DELETE, FieldStatus.ABSENT, id="absent"),
        pytest.param(None, FieldStatus.NULL, id="null"),
        pytest.param("", FieldStatus.EMPTY, id="empty"),
        pytest.param("   ", FieldStatus.EMPTY, id="whitespace"),
    ],
)
def test_missing_required_field_is_classified(
    complete_record: dict[str, Any], as_of: date, value: Any, expected_status: FieldStatus
) -> None:
    set_path(complete_record, "claimant.phone", value)

    report = validate_claim(complete_record, as_of=as_of)

    [finding] = report.findings
    assert finding.field_path == "claimant.phone"
    assert finding.status is expected_status
    assert finding.requirement is Requirement.REQUIRED
    assert finding.rule_id == "missing_required"
    assert report.complete is False
    assert report.missing_fields == ["claimant.phone"]


# --------------------------------------------------------------------------
# Invalid values
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value"),
    [
        pytest.param("incident.date", "14/09/2026", id="date-day-first"),
        pytest.param("incident.date", "2026-9-14", id="date-unpadded"),
        pytest.param("incident.date", "20260914", id="date-compact-iso"),
        pytest.param("incident.date", "2026-02-30", id="date-not-on-calendar"),
        pytest.param("incident.date", 20260914, id="date-as-number"),
        pytest.param("vehicle.year", "2018", id="year-as-text"),
        pytest.param("vehicle.year", True, id="year-as-boolean"),
        pytest.param("vehicle.year", 2018.0, id="year-as-decimal"),
        pytest.param("vehicle.year", 1899, id="year-too-early"),
        pytest.param("incident.type", "Collision", id="type-wrong-case"),
        pytest.param("incident.type", "flood", id="type-unknown"),
        pytest.param("claimant.phone", "call me after 5", id="phone-not-a-number"),
        pytest.param("claim_id", "CLM-12", id="claim-id-format"),
        pytest.param("vehicle.registration", "SYN 001", id="registration-with-space"),
        pytest.param("driver.is_policyholder", "yes", id="boolean-as-text"),
    ],
)
def test_invalid_required_values_are_flagged(
    complete_record: dict[str, Any], as_of: date, path: str, value: Any
) -> None:
    set_path(complete_record, path, value)

    report = validate_claim(complete_record, as_of=as_of)

    [finding] = findings_for(report, path)
    assert finding.status is FieldStatus.INVALID
    assert finding.rule_id == "invalid_value"
    assert report.complete is False
    assert path not in report.present_fields


def test_compact_dates_are_rejected_even_though_python_accepts_them() -> None:
    # Python 3.11+ parses this happily; the validator insists on YYYY-MM-DD.
    assert date.fromisoformat("20260914") == date(2026, 9, 14)
    assert check_iso_date("20260914") is not None


def test_invalid_optional_value_is_reported_but_does_not_block_completeness(
    complete_record: dict[str, Any], as_of: date
) -> None:
    complete_record["estimated_repair_cost_aud"] = -250

    report = validate_claim(complete_record, as_of=as_of)

    [finding] = report.findings
    assert finding.requirement is Requirement.OPTIONAL
    assert finding.status is FieldStatus.INVALID
    assert report.complete is True
    assert report.invalid_fields == ["estimated_repair_cost_aud"]


@pytest.mark.parametrize("value", [float("nan"), float("inf"), "4,200", True])
def test_repair_cost_must_be_a_finite_non_negative_number(
    complete_record: dict[str, Any], as_of: date, value: Any
) -> None:
    complete_record["estimated_repair_cost_aud"] = value

    report = validate_claim(complete_record, as_of=as_of)

    assert report.invalid_fields == ["estimated_repair_cost_aud"]


def test_unrecognised_document_type_is_named_in_the_finding(complete_record: dict[str, Any], as_of: date) -> None:
    complete_record["supporting_documents"] = ["photos", "selfie"]

    [finding] = validate_claim(complete_record, as_of=as_of).findings

    assert finding.field_path == "supporting_documents"
    assert "selfie" in finding.message


@pytest.mark.parametrize(
    "path",
    ["incident.time", "claimant.email", "estimated_repair_cost_aud", "supporting_documents", "third_party.insurer"],
)
def test_missing_optional_fields_produce_no_findings(complete_record: dict[str, Any], as_of: date, path: str) -> None:
    set_path(complete_record, path, _DELETE)

    report = validate_claim(complete_record, as_of=as_of)

    assert report.findings == []
    assert report.complete is True


def test_parent_with_the_wrong_type_is_a_structural_error(complete_record: dict[str, Any], as_of: date) -> None:
    complete_record["vehicle"] = "Toyota Corolla"

    report = validate_claim(complete_record, as_of=as_of)

    vehicle_findings = [f for f in report.findings if f.field_path.startswith("vehicle.")]
    assert len(vehicle_findings) == 4
    assert {f.rule_id for f in vehicle_findings} == {"invalid_structure"}


# --------------------------------------------------------------------------
# Conditional fields
# --------------------------------------------------------------------------


def test_theft_requires_a_police_report_number(complete_record: dict[str, Any], as_of: date) -> None:
    complete_record["incident"]["type"] = "theft"

    report = validate_claim(complete_record, as_of=as_of)

    [finding] = report.findings
    assert finding.field_path == "police_report_number"
    assert finding.status is FieldStatus.ABSENT
    assert finding.requirement is Requirement.CONDITIONAL
    assert finding.rule_id == "missing_conditional"
    assert "theft or vandalism" in finding.message


def test_collision_does_not_require_a_police_report_number(complete_record: dict[str, Any], as_of: date) -> None:
    assert "police_report_number" not in complete_record

    assert validate_claim(complete_record, as_of=as_of).complete is True


def test_collision_requires_driver_details(complete_record: dict[str, Any], as_of: date) -> None:
    del complete_record["driver"]

    report = validate_claim(complete_record, as_of=as_of)

    assert report.missing_fields == ["driver.name", "driver.is_policyholder"]
    assert all(f.status is FieldStatus.ABSENT for f in report.findings)
    assert all("parent object 'driver' is not present" in f.message for f in report.findings)


def test_glass_claim_needs_neither_driver_nor_third_party(complete_record: dict[str, Any], as_of: date) -> None:
    complete_record["incident"]["type"] = "glass"
    del complete_record["driver"]
    del complete_record["third_party"]

    assert validate_claim(complete_record, as_of=as_of).complete is True


def test_third_party_details_are_required_only_when_involved(complete_record: dict[str, Any], as_of: date) -> None:
    complete_record["third_party"] = {"involved": True}
    involved = validate_claim(complete_record, as_of=as_of)

    complete_record["third_party"] = {"involved": False}
    not_involved = validate_claim(complete_record, as_of=as_of)

    assert involved.missing_fields == ["third_party.name", "third_party.vehicle_registration"]
    assert not_involved.complete is True


def test_null_parent_object_is_reported_as_null(complete_record: dict[str, Any], as_of: date) -> None:
    complete_record["third_party"] = None

    [finding] = validate_claim(complete_record, as_of=as_of).findings

    assert finding.field_path == "third_party.involved"
    assert finding.status is FieldStatus.NULL
    assert "parent object 'third_party' is null" in finding.message


def test_conditional_rules_do_not_fire_when_the_trigger_is_invalid(
    complete_record: dict[str, Any], as_of: date
) -> None:
    complete_record["incident"]["type"] = "flood"
    del complete_record["driver"]

    report = validate_claim(complete_record, as_of=as_of)

    # Only the invalid type is reported; driver details are not demanded
    # because we cannot tell whether this was a collision.
    assert [f.field_path for f in report.findings] == ["incident.type"]


def test_conditional_spec_must_have_a_condition() -> None:
    with pytest.raises(ValueError):
        FieldSpec("x", "X", Requirement.CONDITIONAL, check_text)
    with pytest.raises(ValueError):
        FieldSpec("x", "X", Requirement.REQUIRED, check_text, condition=lambda record: True)


# --------------------------------------------------------------------------
# Cross-field and date rules
# --------------------------------------------------------------------------


def test_report_date_before_incident_date_is_flagged(complete_record: dict[str, Any], as_of: date) -> None:
    complete_record["date_reported"] = "2026-08-13"  # incident was 2026-08-14

    report = validate_claim(complete_record, as_of=as_of)

    [finding] = report.findings
    assert finding.field_path == "date_reported"
    assert finding.rule_id == "reported_before_incident"
    assert report.complete is False
    assert "date_reported" not in report.present_fields


def test_future_dates_depend_on_the_assessment_date(complete_record: dict[str, Any]) -> None:
    complete_record["incident"]["date"] = "2026-12-01"
    complete_record["date_reported"] = "2026-12-02"

    before = validate_claim(complete_record, as_of=date(2026, 11, 11))
    after = validate_claim(complete_record, as_of=date(2026, 12, 5))

    assert {(f.field_path, f.rule_id) for f in before.findings} == {
        ("incident.date", "date_in_future"),
        ("date_reported", "date_in_future"),
    }
    assert after.complete is True


def test_vehicle_year_after_next_model_year_is_flagged(complete_record: dict[str, Any], as_of: date) -> None:
    complete_record["vehicle"]["year"] = 2027  # next year's model is allowed
    assert validate_claim(complete_record, as_of=as_of).complete is True

    complete_record["vehicle"]["year"] = 2028
    [finding] = validate_claim(complete_record, as_of=as_of).findings
    assert finding.rule_id == "year_in_future"


# --------------------------------------------------------------------------
# Report behaviour
# --------------------------------------------------------------------------


def test_unrecognised_fields_are_listed_not_treated_as_errors(complete_record: dict[str, Any], as_of: date) -> None:
    complete_record["priority"] = "urgent"
    complete_record["claimant"]["nickname"] = "JJ"

    report = validate_claim(complete_record, as_of=as_of)

    assert report.unrecognised_fields == ["claimant.nickname", "priority"]
    assert report.complete is True


def test_validation_does_not_modify_the_record(complete_record: dict[str, Any], as_of: date) -> None:
    complete_record["vehicle"]["year"] = "2018"
    snapshot = copy.deepcopy(complete_record)

    validate_claim(complete_record, as_of=as_of)

    assert complete_record == snapshot


def test_validate_claim_rejects_non_object_records(as_of: date) -> None:
    with pytest.raises(TypeError):
        validate_claim(["not", "a", "record"], as_of=as_of)  # type: ignore[arg-type]


def test_report_json_includes_the_derived_fields(complete_record: dict[str, Any], as_of: date) -> None:
    del complete_record["claimant"]["phone"]

    data = json.loads(validate_claim(complete_record, as_of=as_of).model_dump_json())

    assert data["complete"] is False
    assert data["missing_fields"] == ["claimant.phone"]
    assert data["invalid_fields"] == []
    assert data["as_of"] == "2026-11-11"
    assert data["findings"][0]["status"] == "absent"
    assert data["findings"][0]["requirement"] == "required"
