"""Assemble a ClaimReviewReport from deterministic facts and the (guarded) model draft.

Division of labour:

* **Deterministic** (always present, cannot be altered by the model): supplied information,
  missing and invalid information, policy extracts (verbatim), injection warnings, the
  templated follow-up questions for every gap, the final "officer decides" step and the status.
* **Model suggestions** (optional, guarded): summary, observations with citations, extra
  uncertainties, extra questions and next steps.

If there is no usable draft (LLM unavailable or invalid output) the same builder produces a
complete deterministic report, labelled as such.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any

from claims_assistant.claim_schema import FIELD_SPECS, preview
from claims_assistant.llm.draft import ReportDraft
from claims_assistant.policies import RetrievedClause
from claims_assistant.reporting.guardrails import Evidence, apply_guardrails
from claims_assistant.reporting.schema import (
    ClaimantStatement,
    ClaimReviewReport,
    DataIssue,
    FollowUpQuestion,
    GenerationInfo,
    PolicyExtract,
    ReportItem,
    SafetyFlag,
    SuppliedField,
)
from claims_assistant.safety import InjectionFinding, sanitize_payload, sanitize_text
from claims_assistant.validation import MISSING_STATUSES, FieldStatus, ValidationFinding, ValidationReport, resolve_field

FINAL_STEP = "Claims officer to review this preliminary report and make any decision on the claim."

# Fields the insurer holds itself: problems with these are checked internally, not asked
# of the claimant.
INTERNAL_FIELDS = frozenset({
    "claim_id", "policy.policy_number", "policy.product_id", "policy.version", "date_reported",
})

QUESTION_TEMPLATES: dict[str, str] = {
    "police_report_number": "What is the police report number for this incident?",
    "third_party.involved": "Was another vehicle, person or property involved in the incident?",
    "third_party.name": "What is the name of the other party involved?",
    "third_party.vehicle_registration": "What is the registration number of the other vehicle?",
    "driver.name": "Who was driving the vehicle at the time of the incident?",
    "driver.is_policyholder": "Was the policyholder driving at the time of the incident?",
    "claimant.phone": "What is the best phone number to contact you on?",
    "vehicle.registration": "What is the registration number of the insured vehicle?",
    "incident.date": "On what date did the incident happen (YYYY-MM-DD)?",
    "incident.location": "Where did the incident happen?",
    "incident.description": "Can you describe what happened?",
}


@dataclass
class ReviewInputs:
    record: Mapping[str, Any]
    validation: ValidationReport
    as_of: date
    generation: GenerationInfo
    policy_key: tuple[str, str] | None = None
    model_clauses: Sequence[RetrievedClause] = ()
    standard_clauses: Sequence[RetrievedClause] = ()
    draft: ReportDraft | None = None
    injection_findings: Sequence[InjectionFinding] = ()
    extra_flags: Sequence[SafetyFlag] = ()
    started: datetime | None = None
    validation_messages: Sequence[str] = field(default_factory=list)


def build_report(inputs: ReviewInputs) -> ClaimReviewReport:
    record, validation = inputs.record, inputs.validation
    claim_id = validation.claim_id or str(record.get("claim_id", "unknown"))
    missing = [f for f in validation.findings if f.status in MISSING_STATUSES and f.blocks_completeness]
    invalid = [f for f in validation.findings if f.status is FieldStatus.INVALID]

    # Injection findings: from the tools (what the model saw) plus a full scan of the record,
    # so deterministic reports flag them too. De-duplicated by location and excerpt.
    findings: dict[tuple[str, str], InjectionFinding] = {(f.location, f.excerpt): f for f in inputs.injection_findings}
    _, record_findings = sanitize_payload(dict(record), location="claim")
    for finding in record_findings:
        findings.setdefault((finding.location, finding.excerpt), finding)

    statements = _claimant_statements(record)
    extracts = _policy_extracts(inputs.model_clauses, inputs.standard_clauses, findings)
    flags: list[SafetyFlag] = [
        SafetyFlag(kind="prompt_injection_withheld", location=f.location,
                   detail=f'Text addressed to an AI system was withheld from the model: "{f.excerpt}"')
        for f in findings.values()
    ]
    flags.extend(inputs.extra_flags)

    generation = inputs.generation
    summary, summary_source = None, "deterministic_check"
    observations, model_questions, model_uncertainties, model_steps = [], [], [], []
    if inputs.draft is not None:
        evidence = Evidence.build(
            record=record,
            clauses=[clause.clause for clause in inputs.model_clauses],
            extra_text=[*inputs.validation_messages, *(f.message for f in validation.findings)],
            as_of=inputs.as_of,
        )
        outcome = apply_guardrails(inputs.draft, evidence)
        flags.extend(outcome.flags)
        observations = outcome.observations
        model_questions, model_uncertainties, model_steps = outcome.questions, outcome.uncertainties, outcome.next_steps
        if outcome.summary:
            summary, summary_source = outcome.summary, "model_suggestion"
        generation = generation.model_copy(update={"guardrails": outcome.stats})

    policy_label = f"{inputs.policy_key[0]}@{inputs.policy_key[1]}" if inputs.policy_key else None
    incident = resolve_field(record, "incident.type")
    incident_type = incident.value if incident.status is FieldStatus.PRESENT and isinstance(incident.value, str) else None

    if summary is None:
        summary = _deterministic_summary(claim_id, incident_type, policy_label, missing, invalid, extracts)

    started = inputs.started or datetime.now(UTC)
    generation = generation.model_copy(update={
        "total_time_ms": round((datetime.now(UTC) - started).total_seconds() * 1000, 1),
    })

    return ClaimReviewReport(
        report_id=f"RVW-{uuid.uuid4().hex[:10].upper()}",
        generated_at=datetime.now(UTC),
        claim_id=claim_id,
        assessment_date=inputs.as_of,
        policy=policy_label,
        incident_type=incident_type,
        summary=summary,
        summary_source=summary_source,
        data_complete=validation.complete,
        supplied_information=_supplied(record, validation),
        claimant_statements=statements,
        missing_information=[_issue(f) for f in missing],
        invalid_information=[_issue(f) for f in invalid],
        unrecognised_fields=validation.unrecognised_fields,
        policy_extracts=extracts,
        observations=observations,
        uncertainties=_dedupe_items([*_deterministic_uncertainties(record, validation, findings, policy_label),
                                     *model_uncertainties]),
        follow_up_questions=_dedupe_questions([*_deterministic_questions(missing, invalid), *model_questions]),
        recommended_next_steps=_dedupe_items([*_deterministic_steps(missing, invalid, findings, policy_label),
                                              *model_steps, ReportItem(text=FINAL_STEP, source="deterministic_check")]),
        safety_flags=flags,
        generation=generation,
    )


# --------------------------------------------------------------------------
# Deterministic sections
# --------------------------------------------------------------------------


def _display(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list):
        return ", ".join(str(item) for item in value)
    return preview(value, 120)


def _supplied(record: Mapping[str, Any], validation: ValidationReport) -> list[SuppliedField]:
    labels = {spec.path: spec.label for spec in FIELD_SPECS}
    supplied = []
    for path in validation.present_fields:
        if path == "incident.description":
            continue  # reported separately as a claimant statement
        value = resolve_field(record, path).value
        text, _ = sanitize_text(_display(value), location=f"claim.{path}")
        supplied.append(SuppliedField(field_path=path, label=labels.get(path, path), value=text))
    return supplied


def _claimant_statements(record: Mapping[str, Any]) -> list[ClaimantStatement]:
    description = resolve_field(record, "incident.description")
    if description.status is not FieldStatus.PRESENT or not isinstance(description.value, str):
        return []
    text, removed = sanitize_text(description.value, location="claim.incident.description")
    note = (f"{len(removed)} sentence(s) addressed to an AI system were withheld; see the safety flags."
            if removed else None)
    return [ClaimantStatement(field_path="incident.description",
                              label="Claimant's description of the incident (unverified)", text=text, note=note)]


def _policy_extracts(
    model_clauses: Sequence[RetrievedClause],
    standard_clauses: Sequence[RetrievedClause],
    findings: dict[tuple[str, str], InjectionFinding],
) -> list[PolicyExtract]:
    extracts: dict[str, PolicyExtract] = {}
    for retrieved_by, results in (("model_search", model_clauses), ("standard_search", standard_clauses)):
        for result in results:
            clause = result.clause
            if clause.citation_id in extracts:
                continue
            text, removed = sanitize_text(clause.text, location=clause.citation_id)
            for finding in removed:
                findings.setdefault((finding.location, finding.excerpt), finding)
            extracts[clause.citation_id] = PolicyExtract(
                citation_id=clause.citation_id, title=clause.title, part_title=clause.part_title, text=text,
                source_file=clause.source_file, line=clause.line, retrieved_by=retrieved_by,
            )
    return list(extracts.values())


def _issue(finding: ValidationFinding) -> DataIssue:
    return DataIssue(field_path=finding.field_path, label=finding.label, status=str(finding.status),
                     requirement=str(finding.requirement), rule_id=finding.rule_id, detail=finding.message)


def _deterministic_questions(missing: list[ValidationFinding], invalid: list[ValidationFinding]) -> list[FollowUpQuestion]:
    questions = []
    for finding in missing:
        if finding.field_path in INTERNAL_FIELDS:
            continue
        question = QUESTION_TEMPLATES.get(finding.field_path, f"Please provide: {finding.label.lower()}.")
        questions.append(FollowUpQuestion(question=question, reason=f"{finding.label} is {finding.status}.",
                                          source="deterministic_check", related_field=finding.field_path))
    for finding in invalid:
        if finding.field_path in INTERNAL_FIELDS or finding.requirement == "optional":
            continue
        questions.append(FollowUpQuestion(
            question=f"Can you confirm the {finding.label.lower()}?",
            reason=f"The recorded value could not be used: {finding.message}.",
            source="deterministic_check", related_field=finding.field_path,
        ))
    return questions


def _deterministic_uncertainties(
    record: Mapping[str, Any],
    validation: ValidationReport,
    findings: dict[tuple[str, str], InjectionFinding],
    policy_label: str | None,
) -> list[ReportItem]:
    items = []
    if resolve_field(record, "incident.description").status is FieldStatus.PRESENT:
        items.append(ReportItem(text="The claimant's description of the incident has not been independently verified.",
                                source="deterministic_check"))
    for finding in validation.findings:
        if finding.status is FieldStatus.INVALID and finding.requirement == "optional":
            items.append(ReportItem(text=f"{finding.label}: {finding.message}.", source="deterministic_check"))
    if validation.unrecognised_fields:
        items.append(ReportItem(
            text=f"The claim record contains unrecognised fields ({', '.join(validation.unrecognised_fields)}).",
            source="deterministic_check"))
    if findings:
        locations = ", ".join(sorted({f.location for f in findings.values()}))
        items.append(ReportItem(
            text=f"Text addressed to an AI system was found in {locations}. It was withheld from the model and "
                 "should be reviewed by the officer.", source="deterministic_check"))
    if policy_label is None:
        items.append(ReportItem(
            text="The claim does not record a valid policy product and version, so no policy wording was retrieved.",
            source="deterministic_check"))
    return items


def _deterministic_steps(
    missing: list[ValidationFinding],
    invalid: list[ValidationFinding],
    findings: dict[tuple[str, str], InjectionFinding],
    policy_label: str | None,
) -> list[ReportItem]:
    steps = []
    if any(f.field_path not in INTERNAL_FIELDS for f in missing) or any(
            f.field_path not in INTERNAL_FIELDS and f.requirement != "optional" for f in invalid):
        steps.append(ReportItem(text="Contact the claimant for the missing or unclear information listed in this report.",
                                source="deterministic_check"))
    for finding in [*missing, *invalid]:
        if finding.field_path in INTERNAL_FIELDS:
            steps.append(ReportItem(text=f"Check internal records: {finding.label.lower()} - {finding.message}.",
                                    source="deterministic_check"))
    if policy_label is None:
        steps.append(ReportItem(text="Confirm the policy wording version before assessing any policy terms.",
                                source="deterministic_check"))
    if findings:
        steps.append(ReportItem(text="Review the withheld text listed under safety flags before relying on the claim "
                                     "narrative.", source="deterministic_check"))
    return steps


def _deterministic_summary(
    claim_id: str,
    incident_type: str | None,
    policy_label: str | None,
    missing: list[ValidationFinding],
    invalid: list[ValidationFinding],
    extracts: list[PolicyExtract],
) -> str:
    kind = f"{incident_type} claim" if incident_type else "Claim with an unrecognised incident type"
    policy = f"under policy wording {policy_label}" if policy_label else "with no valid policy version recorded"
    completeness = ("All required information is present."
                    if not missing and not any(f.requirement != "optional" for f in invalid)
                    else f"{len(missing)} required item(s) are missing and {len(invalid)} value(s) are invalid or "
                         "inconsistent.")
    return f"{kind.capitalize()} {claim_id} {policy}. {completeness} {len(extracts)} policy section(s) were retrieved " \
           "for the officer's review."


def _dedupe_items(items: list[ReportItem]) -> list[ReportItem]:
    seen: set[str] = set()
    unique = []
    for item in items:
        key = " ".join(item.text.lower().split())
        if key not in seen:
            seen.add(key)
            unique.append(item)
    return unique


def _dedupe_questions(questions: list[FollowUpQuestion]) -> list[FollowUpQuestion]:
    seen: set[str] = set()
    unique = []
    for question in questions:
        key = " ".join(question.question.lower().split())
        if key not in seen:
            seen.add(key)
            unique.append(question)
    return unique
