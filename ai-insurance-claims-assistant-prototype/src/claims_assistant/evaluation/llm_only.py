"""Ablation: can the LLM alone find missing and invalid claim fields?

The production design delegates this to the deterministic validator. This experiment gives
the model the same field rules in plain English, the claim record and the assessment date,
and asks it to list the problem fields. Comparing its precision/recall with the validator's
measures what the deterministic component contributes.

The claim is sanitised with the same injection filter used by the tools, so the comparison
is about field checking, not about prompt injection.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from datetime import date
from typing import Any

from pydantic import BaseModel, ValidationError

from claims_assistant.llm.client import ChatClient
from claims_assistant.safety import sanitize_payload

FIELD_RULES = """\
Required fields: claim_id (CLM- plus 4-6 digits); policy.policy_number (PN- plus 6 digits); \
policy.product_id (e.g. FMI-COMP); policy.version (YYYY.N, e.g. 2025.1); claimant.name; \
claimant.phone (8-15 digits); incident.date (YYYY-MM-DD, real date, not after the assessment \
date); incident.location; incident.type (one of collision, theft, vandalism, weather, fire, \
glass, other); incident.description; vehicle.registration (2-7 upper-case letters/digits, no \
spaces); vehicle.make; vehicle.model; vehicle.year (whole number from 1950 to the assessment \
year + 1); date_reported (YYYY-MM-DD, not after the assessment date, not before incident.date).
Conditional fields: driver.name, driver.is_policyholder (true/false) and third_party.involved \
(true/false) are required for collisions; third_party.name and third_party.vehicle_registration \
are required when third_party.involved is true; police_report_number is required for theft and \
vandalism.
Optional fields (never "missing", but can be "invalid"): claimant.email; incident.time (24-hour \
HH:MM); third_party.insurer; estimated_repair_cost_aud (number >= 0); supporting_documents \
(list of: photos, repair_quote, police_report, towing_invoice, witness_statement, \
dashcam_footage, other).
A field is missing if it is absent, null, or empty/blank. A field is invalid if it is present \
but has the wrong type or format, or is inconsistent with another field or the assessment date."""


class LLMOnlyFindings(BaseModel):
    missing_fields: list[str] = []
    invalid_fields: list[str] = []


def _prompt(record: Mapping[str, Any], as_of: date) -> list[dict[str, str]]:
    claim, _ = sanitize_payload(dict(record), location="claim")
    return [
        {"role": "system", "content": "You check fictional motor insurance claim records for missing and invalid "
                                      "information. Answer with dotted field paths exactly as written in the rules."},
        {"role": "user", "content": (
            f"Rules:\n{FIELD_RULES}\n\nAssessment date: {as_of.isoformat()}\n\n"
            f"Claim record (JSON):\n{json.dumps(claim, indent=2)}\n\n"
            "List the required or applicable conditional fields that are missing, and every field whose value is "
            "invalid. Reply with JSON only."
        )},
    ]


def llm_only_findings(
    client: ChatClient, record: Mapping[str, Any], as_of: date
) -> tuple[LLMOnlyFindings | None, float, str | None]:
    """Returns (findings or None, latency in ms, error message or None)."""
    started = time.perf_counter()
    result = client.chat(_prompt(record, as_of), response_format=LLMOnlyFindings.model_json_schema())
    latency_ms = (time.perf_counter() - started) * 1000
    try:
        return LLMOnlyFindings.model_validate_json(result.content), latency_ms, None
    except ValidationError as exc:
        return None, latency_ms, f"invalid JSON from model: {exc.errors()[0]['msg']}"
