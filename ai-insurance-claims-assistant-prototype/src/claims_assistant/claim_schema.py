"""Declarative rules describing a fictional motor-claim record.

This module holds the *domain knowledge*: which fields a claim record has,
which are required, when conditional fields apply and what an acceptable
value looks like. The generic machinery that applies these rules lives in
``validation.py``, so adding a field is usually a one-line change here.

Requirement levels describe data completeness for claims intake only. They
are not policy terms and say nothing about whether a claim is covered.

Regular expressions use ``[0-9]`` rather than ``\\d`` on purpose: in Python,
``\\d`` also matches non-ASCII digits such as Arabic-Indic numerals.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from enum import StrEnum
from typing import Any

CLAIM_ID_PATTERN = re.compile(r"CLM-[0-9]{4,6}")
PRODUCT_ID_PATTERN = re.compile(r"[A-Z]{2,6}-[A-Z]{2,8}")
POLICY_VERSION_PATTERN = re.compile(r"[0-9]{4}\.[0-9]{1,2}")
EARLIEST_VEHICLE_YEAR = 1950

_POLICY_NUMBER = re.compile(r"PN-[0-9]{6}")
_REGISTRATION = re.compile(r"[A-Z0-9]{2,7}")
_ISO_DATE = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
_TIME_24H = re.compile(r"(?:[01][0-9]|2[0-3]):[0-5][0-9]")
_PHONE = re.compile(r"\+?[0-9 ()-]+")
_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[^@\s]+")


class Requirement(StrEnum):
    """How strongly a field is needed for a complete claim record."""

    REQUIRED = "required"  # always needed
    CONDITIONAL = "conditional"  # needed because a condition on this record holds
    OPTIONAL = "optional"  # useful, but never blocks completeness


class IncidentType(StrEnum):
    COLLISION = "collision"
    THEFT = "theft"
    VANDALISM = "vandalism"
    WEATHER = "weather"
    FIRE = "fire"
    GLASS = "glass"
    OTHER = "other"


class DocumentType(StrEnum):
    PHOTOS = "photos"
    REPAIR_QUOTE = "repair_quote"
    POLICE_REPORT = "police_report"
    TOWING_INVOICE = "towing_invoice"
    WITNESS_STATEMENT = "witness_statement"
    DASHCAM_FOOTAGE = "dashcam_footage"
    OTHER = "other"


# A check receives a value already known to be present and non-empty. It
# returns None when the value is acceptable, or a short explanation if not.
ValueCheck = Callable[[Any], str | None]

# A condition receives the whole raw record and decides whether a
# conditional field applies to it.
Condition = Callable[[Mapping[str, Any]], bool]


def describe_type(value: Any) -> str:
    """Plain-English name of a JSON value's type, for error messages."""
    if value is None:
        return "null"
    if isinstance(value, bool):  # check before int: bool is a subclass of int
        return "true/false"
    if isinstance(value, int):
        return "a whole number"
    if isinstance(value, float):
        return "a decimal number"
    if isinstance(value, str):
        return "text"
    if isinstance(value, list):
        return "a list"
    if isinstance(value, Mapping):
        return "an object"
    return type(value).__name__


def preview(value: Any, limit: int = 40) -> str:
    """Shorten a value for display so long or hostile text cannot flood output."""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


# --------------------------------------------------------------------------
# Value checks
# --------------------------------------------------------------------------


def check_text(value: Any) -> str | None:
    """Any text. Blank text never reaches a check; it is classed as empty first."""
    if not isinstance(value, str):
        return f"expected text, got {describe_type(value)}"
    return None


def check_pattern(pattern: re.Pattern[str], example: str) -> ValueCheck:
    """Build a check that requires text matching ``pattern`` exactly."""

    def check(value: Any) -> str | None:
        if not isinstance(value, str):
            return f"expected text, got {describe_type(value)}"
        if pattern.fullmatch(value) is None:
            return f"'{preview(value)}' does not match the expected format (example: {example})"
        return None

    return check


def check_iso_date(value: Any) -> str | None:
    """A real calendar date written exactly as YYYY-MM-DD."""
    if not isinstance(value, str):
        return f"expected a YYYY-MM-DD date, got {describe_type(value)}"
    # date.fromisoformat() alone is too lenient: since Python 3.11 it also
    # accepts forms such as "20260914" and "2026-W37-1". Require the single
    # unambiguous layout first, then let Python check the calendar.
    if _ISO_DATE.fullmatch(value) is None:
        return f"'{preview(value)}' is not in YYYY-MM-DD format"
    try:
        date.fromisoformat(value)
    except ValueError:
        return f"'{value}' is not a real calendar date"
    return None


check_time = check_pattern(_TIME_24H, "17:45")


def check_phone(value: Any) -> str | None:
    """8-15 digits, optionally with spaces, brackets, hyphens and a leading +."""
    if not isinstance(value, str):
        return f"expected text, got {describe_type(value)}"
    digit_count = sum(character.isdigit() for character in value)
    if _PHONE.fullmatch(value) is None or not 8 <= digit_count <= 15:
        return f"'{preview(value)}' does not look like a phone number"
    return None


def check_email(value: Any) -> str | None:
    """Basic name@domain.tld shape only; it does not prove the address exists."""
    if not isinstance(value, str):
        return f"expected text, got {describe_type(value)}"
    if _EMAIL.fullmatch(value) is None:
        return f"'{preview(value)}' does not look like an email address"
    return None


def check_boolean(value: Any) -> str | None:
    if not isinstance(value, bool):
        return f"expected true or false, got {describe_type(value)}"
    return None


def check_vehicle_year(value: Any) -> str | None:
    # bool is a subclass of int in Python, so True would otherwise pass as 1.
    if isinstance(value, bool) or not isinstance(value, int):
        return f"expected a whole-number year, got {describe_type(value)}"
    if value < EARLIEST_VEHICLE_YEAR:
        return f"{value} is earlier than {EARLIEST_VEHICLE_YEAR}"
    return None


def check_amount(value: Any) -> str | None:
    """A finite, non-negative number."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return f"expected a number, got {describe_type(value)}"
    if not math.isfinite(value):
        return "expected a finite number"
    if value < 0:
        return f"{value} is negative"
    return None


def check_one_of(choices: type[StrEnum]) -> ValueCheck:
    """Build a check that requires one of an enum's values (case-sensitive)."""
    allowed = [member.value for member in choices]

    def check(value: Any) -> str | None:
        if not isinstance(value, str):
            return f"expected text, got {describe_type(value)}"
        if value not in allowed:
            return f"'{preview(value)}' is not one of: {', '.join(allowed)}"
        return None

    return check


def check_document_list(value: Any) -> str | None:
    if not isinstance(value, list):
        return f"expected a list, got {describe_type(value)}"
    allowed = {member.value for member in DocumentType}
    unknown = [preview(item) for item in value if not isinstance(item, str) or item not in allowed]
    if unknown:
        return f"unrecognised document type(s): {', '.join(unknown)}"
    return None


# --------------------------------------------------------------------------
# Conditions for conditional fields
# --------------------------------------------------------------------------


def _incident_type_is(*types: IncidentType) -> Condition:
    wanted = {incident_type.value for incident_type in types}

    def condition(record: Mapping[str, Any]) -> bool:
        incident = record.get("incident")
        if not isinstance(incident, Mapping):
            return False
        value = incident.get("type")
        # isinstance guard: an unhashable value such as a list would make
        # the set membership test raise TypeError.
        return isinstance(value, str) and value in wanted

    return condition


def _third_party_involved(record: Mapping[str, Any]) -> bool:
    third_party = record.get("third_party")
    return isinstance(third_party, Mapping) and third_party.get("involved") is True


_is_collision = _incident_type_is(IncidentType.COLLISION)
_needs_police_report = _incident_type_is(IncidentType.THEFT, IncidentType.VANDALISM)


# --------------------------------------------------------------------------
# Field specifications
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class FieldSpec:
    """One field of the claim record and the rules that apply to it."""

    path: str  # dotted path into the JSON object, e.g. "incident.date"
    label: str  # human-readable name for reports
    requirement: Requirement
    check: ValueCheck
    condition: Condition | None = None  # only for CONDITIONAL fields
    condition_text: str = ""  # plain-English reason, shown in findings

    def __post_init__(self) -> None:
        is_conditional = self.requirement is Requirement.CONDITIONAL
        if is_conditional != (self.condition is not None):
            raise ValueError(
                f"{self.path}: conditional fields need a condition, and only they may have one"
            )

    def requirement_for(self, record: Mapping[str, Any]) -> Requirement:
        """Requirement for this particular record.

        A conditional field stays CONDITIONAL when its condition holds (so
        findings can say *why* it is needed) and becomes OPTIONAL otherwise.
        """
        if self.condition is None:
            return self.requirement
        return Requirement.CONDITIONAL if self.condition(record) else Requirement.OPTIONAL


_REQUIRED = Requirement.REQUIRED
_OPTIONAL = Requirement.OPTIONAL
_CONDITIONAL = Requirement.CONDITIONAL

FIELD_SPECS: tuple[FieldSpec, ...] = (
    FieldSpec("claim_id", "Claim ID", _REQUIRED, check_pattern(CLAIM_ID_PATTERN, "CLM-1001")),
    FieldSpec("policy.policy_number", "Policy number", _REQUIRED, check_pattern(_POLICY_NUMBER, "PN-200145")),
    FieldSpec("policy.product_id", "Policy product ID", _REQUIRED, check_pattern(PRODUCT_ID_PATTERN, "FMI-COMP")),
    FieldSpec("policy.version", "Policy wording version", _REQUIRED, check_pattern(POLICY_VERSION_PATTERN, "2025.1")),
    FieldSpec("claimant.name", "Claimant name", _REQUIRED, check_text),
    FieldSpec("claimant.phone", "Claimant phone number", _REQUIRED, check_phone),
    FieldSpec("claimant.email", "Claimant email address", _OPTIONAL, check_email),
    FieldSpec("incident.date", "Incident date", _REQUIRED, check_iso_date),
    FieldSpec("incident.time", "Incident time", _OPTIONAL, check_time),
    FieldSpec("incident.location", "Incident location", _REQUIRED, check_text),
    FieldSpec("incident.type", "Incident type", _REQUIRED, check_one_of(IncidentType)),
    FieldSpec("incident.description", "Claimant's description of the incident", _REQUIRED, check_text),
    FieldSpec("vehicle.registration", "Vehicle registration", _REQUIRED, check_pattern(_REGISTRATION, "SYN101")),
    FieldSpec("vehicle.make", "Vehicle make", _REQUIRED, check_text),
    FieldSpec("vehicle.model", "Vehicle model", _REQUIRED, check_text),
    FieldSpec("vehicle.year", "Vehicle year", _REQUIRED, check_vehicle_year),
    FieldSpec(
        "driver.name", "Driver at the time of the incident", _CONDITIONAL, check_text,
        condition=_is_collision, condition_text="the incident is a collision",
    ),
    FieldSpec(
        "driver.is_policyholder", "Whether the driver is the policyholder", _CONDITIONAL, check_boolean,
        condition=_is_collision, condition_text="the incident is a collision",
    ),
    FieldSpec(
        "third_party.involved", "Whether a third party was involved", _CONDITIONAL, check_boolean,
        condition=_is_collision, condition_text="the incident is a collision",
    ),
    FieldSpec(
        "third_party.name", "Third party name", _CONDITIONAL, check_text,
        condition=_third_party_involved, condition_text="a third party was involved",
    ),
    FieldSpec(
        "third_party.vehicle_registration", "Third party vehicle registration", _CONDITIONAL,
        check_pattern(_REGISTRATION, "XQZ482"),
        condition=_third_party_involved, condition_text="a third party was involved",
    ),
    FieldSpec("third_party.insurer", "Third party insurer", _OPTIONAL, check_text),
    FieldSpec(
        "police_report_number", "Police report number", _CONDITIONAL, check_text,
        condition=_needs_police_report, condition_text="the incident is a theft or vandalism",
    ),
    FieldSpec("date_reported", "Date reported to the insurer", _REQUIRED, check_iso_date),
    FieldSpec("estimated_repair_cost_aud", "Estimated repair cost (AUD)", _OPTIONAL, check_amount),
    FieldSpec("supporting_documents", "Supporting documents supplied", _OPTIONAL, check_document_list),
)
