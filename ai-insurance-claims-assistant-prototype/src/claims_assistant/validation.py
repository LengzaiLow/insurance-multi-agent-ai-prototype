"""Deterministic validation of raw claim records.

Validation works on the raw JSON object (a dict), not on a parsed model,
because its job is to describe *how* information is missing:

* ``absent``  - the key is not in the record at all
* ``null``    - the key is present but its value is JSON ``null``
* ``empty``   - an empty or whitespace-only string, ``[]`` or ``{}``
* ``invalid`` - a value is present but has the wrong type or format, or
  contradicts another field (for example, reported before it happened)

A typed Pydantic model of the claim would blur these cases: an ``Optional``
field with a ``None`` default cannot tell "absent" from "null". Pydantic is
used for the *results* instead, so reports are typed and serialise to JSON.

This module finds gaps in data. It never decides coverage, liability or
payment.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, computed_field

from claims_assistant.claim_schema import FIELD_SPECS, FieldSpec, Requirement, describe_type

logger = logging.getLogger(__name__)


class FieldStatus(StrEnum):
    PRESENT = "present"  # a usable value; never appears in a finding
    ABSENT = "absent"
    NULL = "null"
    EMPTY = "empty"
    INVALID = "invalid"


MISSING_STATUSES = frozenset({FieldStatus.ABSENT, FieldStatus.NULL, FieldStatus.EMPTY})


class ValidationFinding(BaseModel):
    """One problem with one field."""

    model_config = ConfigDict(frozen=True)

    field_path: str
    label: str
    status: FieldStatus
    requirement: Requirement
    rule_id: str  # stable identifier, e.g. "missing_required", for tests and metrics
    message: str

    @property
    def blocks_completeness(self) -> bool:
        return self.requirement is not Requirement.OPTIONAL


class ValidationReport(BaseModel):
    """Result of validating one claim record."""

    model_config = ConfigDict(frozen=True)

    claim_id: str | None
    as_of: date
    findings: list[ValidationFinding]
    present_fields: list[str]
    unrecognised_fields: list[str]

    @computed_field
    @property
    def complete(self) -> bool:
        """True when every required and applicable conditional field is present and valid.

        This is a data-completeness signal only. It is not a coverage,
        liability or payment decision.
        """
        return not any(finding.blocks_completeness for finding in self.findings)

    @computed_field
    @property
    def missing_fields(self) -> list[str]:
        return _unique(f.field_path for f in self.findings if f.status in MISSING_STATUSES)

    @computed_field
    @property
    def invalid_fields(self) -> list[str]:
        return _unique(f.field_path for f in self.findings if f.status is FieldStatus.INVALID)


@dataclass(frozen=True)
class ResolvedField:
    """Where a dotted path led inside a record."""

    status: FieldStatus
    value: Any = None
    detail: str = ""


def resolve_field(record: Mapping[str, Any], path: str) -> ResolvedField:
    """Follow a dotted ``path`` such as ``"incident.date"`` and classify what is there."""
    parts = path.split(".")
    current: Any = record
    for depth, key in enumerate(parts):
        parent = ".".join(parts[:depth])
        if current is None:
            return ResolvedField(FieldStatus.NULL, detail=f"parent object '{parent}' is null")
        if not isinstance(current, Mapping):
            return ResolvedField(
                FieldStatus.INVALID,
                value=current,
                detail=f"parent '{parent}' should be an object but is {describe_type(current)}",
            )
        if key not in current:
            reached = ".".join(parts[: depth + 1])
            detail = (
                "not present in the record"
                if reached == path
                else f"parent object '{reached}' is not present"
            )
            return ResolvedField(FieldStatus.ABSENT, detail=detail)
        current = current[key]

    if current is None:
        return ResolvedField(FieldStatus.NULL, detail="value is null")
    if _is_empty(current):
        return ResolvedField(FieldStatus.EMPTY, value=current, detail=_empty_detail(current))
    return ResolvedField(FieldStatus.PRESENT, value=current)


def validate_claim(
    record: Mapping[str, Any],
    *,
    as_of: date | None = None,
    specs: Sequence[FieldSpec] = FIELD_SPECS,
) -> ValidationReport:
    """Check a raw claim record against the field rules.

    ``as_of`` is the assessment date for "not in the future" checks. It
    defaults to today, but anything that needs reproducible output (tests,
    evaluation runs) should pass it explicitly.
    """
    if not isinstance(record, Mapping):
        raise TypeError(f"a claim record must be a JSON object, got {type(record).__name__}")
    as_of = as_of or date.today()

    findings: list[ValidationFinding] = []
    valid_values: dict[str, Any] = {}

    for spec in specs:
        requirement = spec.requirement_for(record)
        resolved = resolve_field(record, spec.path)

        if resolved.status is FieldStatus.PRESENT:
            problem = spec.check(resolved.value)
            if problem is None:
                valid_values[spec.path] = resolved.value
            else:
                findings.append(
                    _finding(spec, requirement, FieldStatus.INVALID, "invalid_value", problem)
                )
        elif resolved.status is FieldStatus.INVALID:
            findings.append(
                _finding(spec, requirement, FieldStatus.INVALID, "invalid_structure", resolved.detail)
            )
        elif requirement is not Requirement.OPTIONAL:
            # Absent, null or empty, and this record needs the field.
            message = resolved.detail
            if requirement is Requirement.CONDITIONAL:
                message += f"; needed because {spec.condition_text}"
            rule_id = "missing_required" if requirement is Requirement.REQUIRED else "missing_conditional"
            findings.append(_finding(spec, requirement, resolved.status, rule_id, message))
        # Optional fields may be absent, null or empty without a finding.

    findings.extend(_cross_field_findings(record, valid_values, specs, as_of))

    flagged = {finding.field_path for finding in findings}
    raw_id = record.get("claim_id")
    report = ValidationReport(
        claim_id=raw_id if isinstance(raw_id, str) else None,
        as_of=as_of,
        findings=findings,
        present_fields=[path for path in valid_values if path not in flagged],
        unrecognised_fields=_unrecognised_fields(record, specs),
    )
    logger.debug(
        "Validated %s: complete=%s, %d finding(s)",
        report.claim_id, report.complete, len(report.findings),
    )
    return report


def _cross_field_findings(
    record: Mapping[str, Any],
    valid_values: Mapping[str, Any],
    specs: Sequence[FieldSpec],
    as_of: date,
) -> list[ValidationFinding]:
    """Rules that compare fields with each other or with the assessment date.

    They only run on values that already passed their own field check, so a
    malformed date produces one clear finding rather than a cascade.
    """
    by_path = {spec.path: spec for spec in specs}
    findings: list[ValidationFinding] = []

    def flag(path: str, rule_id: str, message: str) -> None:
        spec = by_path.get(path)
        if spec is not None:
            findings.append(
                _finding(spec, spec.requirement_for(record), FieldStatus.INVALID, rule_id, message)
            )

    incident_date = _as_date(valid_values.get("incident.date"))
    reported_date = _as_date(valid_values.get("date_reported"))

    if incident_date is not None and incident_date > as_of:
        flag("incident.date", "date_in_future",
             f"{incident_date.isoformat()} is after the assessment date {as_of.isoformat()}")
    if reported_date is not None and reported_date > as_of:
        flag("date_reported", "date_in_future",
             f"{reported_date.isoformat()} is after the assessment date {as_of.isoformat()}")
    if incident_date is not None and reported_date is not None and reported_date < incident_date:
        flag("date_reported", "reported_before_incident",
             f"{reported_date.isoformat()} is earlier than the incident date {incident_date.isoformat()}")

    year = valid_values.get("vehicle.year")
    if year is not None and year > as_of.year + 1:
        flag("vehicle.year", "year_in_future",
             f"{year} is later than the newest possible model year {as_of.year + 1}")

    return findings


def _unrecognised_fields(record: Mapping[str, Any], specs: Sequence[FieldSpec]) -> list[str]:
    """Paths in the record that no rule knows about.

    Listed for the reviewer rather than treated as errors: an unexpected
    field may be harmless, or may be an attempt to smuggle in instructions.
    """
    known = {spec.path for spec in specs}
    containers = {
        ".".join(spec.path.split(".")[:depth])
        for spec in specs
        for depth in range(1, spec.path.count(".") + 1)
    }
    found: list[str] = []

    def walk(obj: Mapping[str, Any], prefix: str) -> None:
        for key, value in obj.items():
            path = f"{prefix}{key}"
            if path in known:
                continue
            if path in containers:
                if isinstance(value, Mapping):
                    walk(value, path + ".")
                continue  # a non-object container is reported by resolve_field
            found.append(path)

    walk(record, "")
    return sorted(found)


def _finding(
    spec: FieldSpec,
    requirement: Requirement,
    status: FieldStatus,
    rule_id: str,
    message: str,
) -> ValidationFinding:
    return ValidationFinding(
        field_path=spec.path,
        label=spec.label,
        status=status,
        requirement=requirement,
        rule_id=rule_id,
        message=message,
    )


def _is_empty(value: Any) -> bool:
    # False and 0 are real answers, not missing information.
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, Mapping)):
        return len(value) == 0
    return False


def _empty_detail(value: Any) -> str:
    if isinstance(value, str):
        return "value is blank (empty or whitespace only)"
    if isinstance(value, list):
        return "value is an empty list"
    return "value is an empty object"


def _as_date(value: Any) -> date | None:
    return date.fromisoformat(value) if isinstance(value, str) else None


def _unique(items: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(items))
