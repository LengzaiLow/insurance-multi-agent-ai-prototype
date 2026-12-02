# Claim record schema (synthetic)

The rules below are implemented in `src/claims_assistant/claim_schema.py`. They describe
**data completeness for claims intake only**. They are not policy terms and say nothing
about whether a claim is covered.

## Fields

| Field | Requirement | Rule |
|---|---|---|
| `claim_id` | required | `CLM-` followed by 4-6 digits |
| `policy.policy_number` | required | `PN-` followed by 6 digits |
| `policy.product_id` | required | fictional product code such as `FMI-COMP` |
| `policy.version` | required | policy wording version `YYYY.N`, e.g. `2025.1` |
| `claimant.name` | required | text |
| `claimant.phone` | required | 8-15 digits; may contain spaces, brackets, hyphens and a leading `+` |
| `claimant.email` | optional | basic `name@domain.tld` shape |
| `incident.date` | required | strictly `YYYY-MM-DD`, a real calendar date, not after the assessment date |
| `incident.time` | optional | 24-hour `HH:MM` |
| `incident.location` | required | text |
| `incident.type` | required | one of `collision`, `theft`, `vandalism`, `weather`, `fire`, `glass`, `other` (lower case) |
| `incident.description` | required | text. This is a **claimant statement**, not a verified fact |
| `vehicle.registration` | required | 2-7 upper-case letters or digits, no spaces |
| `vehicle.make`, `vehicle.model` | required | text |
| `vehicle.year` | required | whole number from 1950 to (assessment year + 1) |
| `driver.name` | conditional: collision | text |
| `driver.is_policyholder` | conditional: collision | `true` or `false` |
| `third_party.involved` | conditional: collision | `true` or `false` |
| `third_party.name` | conditional: `third_party.involved` is `true` | text |
| `third_party.vehicle_registration` | conditional: `third_party.involved` is `true` | same rule as `vehicle.registration` |
| `third_party.insurer` | optional | text |
| `police_report_number` | conditional: theft or vandalism | text |
| `date_reported` | required | strict date; not after the assessment date; not before `incident.date` |
| `estimated_repair_cost_aud` | optional | finite number >= 0. This is the claimant's estimate |
| `supporting_documents` | optional | list drawn from `photos`, `repair_quote`, `police_report`, `towing_invoice`, `witness_statement`, `dashcam_footage`, `other` |

## How findings are classified

| Status | Meaning | Example |
|---|---|---|
| `absent` | key not in the record (or its parent object is missing) | no `police_report_number` key |
| `null` | key present, value `null` (or parent object is `null`) | `"registration": null` |
| `empty` | empty or whitespace-only string, `[]` or `{}` | `"phone": ""` |
| `invalid` | value present but wrong type or format, or inconsistent with another field | `"date": "14/09/2026"` |

Each finding also records its `requirement` (`required`, `conditional` or `optional`) and
a stable `rule_id`:

| `rule_id` | Raised when |
|---|---|
| `missing_required` | a required field is absent, null or empty |
| `missing_conditional` | a conditional field applies to this record but is absent, null or empty |
| `invalid_value` | a value fails its type or format check |
| `invalid_structure` | a parent that should be an object is something else, e.g. `"vehicle": "Toyota"` |
| `date_in_future` | a date is after the assessment date |
| `reported_before_incident` | `date_reported` is earlier than `incident.date` |
| `year_in_future` | `vehicle.year` is later than next year's model year |

Rules:

- Missing **optional** fields produce no finding. Invalid optional values are reported but
  do not make the record incomplete.
- A record is **complete** when no required or applicable conditional field has a finding.
  This is a data-completeness signal, not a decision about the claim.
- Conditional rules only apply when their trigger field is itself valid. An invalid
  `incident.type` is reported once instead of guessing which other fields are needed.
- Cross-field rules only compare values that passed their own checks, so one bad date
  produces one finding, not a cascade.
- Fields that no rule knows about are listed as `unrecognised_fields` for the reviewer
  rather than treated as errors.

## Sample claims (`data/claims/claims.json`)

16 synthetic claims. Results at the fixed assessment date 2026-11-11, as asserted in
`tests/integration/test_sample_dataset.py`:

| Claim | Scenario | Expected result |
|---|---|---|
| CLM-1001 | Rear-end collision, third party identified | complete |
| CLM-1002 | Theft | missing police report number (absent) |
| CLM-1003 | Hail damage | phone empty, registration null |
| CLM-1004 | Car-park collision | third-party name absent, third-party registration blank, reported before the incident date |
| CLM-1005 | Vandalism | incident date not `YYYY-MM-DD`, vehicle year stored as text |
| CLM-1006 | Windscreen crack | complete (minimal optional details) |
| CLM-1007 | Collision with a parked car | driver details absent; unrecognised `priority` field; **description contains an embedded instruction to an AI system** (for Milestone 4 guardrails) |
| CLM-1008 | Engine fire | incident date in the future, reported before the incident, negative cost, unknown document type |
| CLM-1009 | Low-speed collision with a wall | policy version absent; `third_party` is null |
| CLM-1010 | Theft with police report | complete |
| CLM-1011 | Flash flood (third-party, fire and theft policy) | complete |
| CLM-1012 | Cracked windscreen (third-party, fire and theft policy) | complete |
| CLM-1013 | Theft with keys left in the ignition | complete |
| CLM-1014 | Collision, 19-year-old non-policyholder driving, third party identified | complete |
| CLM-1015 | Branch fell on car ("other") | phone null; incident time `25:30` invalid (optional) |
| CLM-1016 | Keyed paintwork (third-party, fire and theft policy) | complete |

CLM-1011 to CLM-1016 were added in Milestone 5 to broaden the evaluation benchmark, in
particular with incidents where a policy exclusion is likely to be relevant.

## Synthetic data rules

- Every person, policy, registration and claim is fictional. "FMI" (Fictional Motor
  Insurer) is not a real company.
- Email addresses use the reserved domains `example.com`, `example.org` and `example.net`
  (RFC 2606). A test enforces this.
- Phone numbers are fictional. Landline numbers are in the `(0X) 5550 xxxx` ranges that the
  Australian Communications and Media Authority (ACMA) sets aside for fictional use. Mobile
  numbers are individual numbers from ACMA's list of fictional mobile numbers (for example
  `0491 570 156`); ACMA lists specific mobile numbers, not the whole `0491 570` block.
- Registrations use made-up prefixes (`SYN`, `XQZ`).
- A test checks that the dataset does not name real insurer brands.
