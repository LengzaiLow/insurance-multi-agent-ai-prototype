"""Pure business rules for the process-change workflow.

There is no I/O here, and nothing depends on the engine. These functions decide *what counts*
(is this consultation really complete? did the consolidation keep every finding?). The
engine only decides *when* to ask. A future LangGraph engine would import this module as is.

Two principles:

* **The workflow, not the model, makes the Risk consultation mandatory.** The request
  always contains the mandated control-weakness question and every proposed change. The
  Business Agent can add questions but cannot remove these.
* **Classification can only downgrade.** A consultation the Risk Agent calls "completed"
  is checked against the request. If any question is unanswered, any finding refers to a
  change outside the scope, or the assessment answers a different request, it becomes
  ``incomplete`` or ``failed``. Nothing ever upgrades an incomplete or failed consultation
  to completed.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from ops_lab.contracts import (
    SEVERITY_ORDER,
    ArtifactRef,
    ConsolidatedRecommendation,
    ConsultationQuestion,
    ConsultationQuestionDraft,
    ConsultationRequest,
    ProcessChangeProposal,
    RiskAssessment,
)
from ops_lab.workflows.errors import StepOutputError

MANDATED_QUESTION_ID = "Q-1"
MANDATED_QUESTION = (
    "For each proposed change in scope, identify any weakening or removal of existing controls, "
    "cite the control IDs and guidance sections that apply, and rate the severity of each weakness."
)


def build_consultation_request(
    *,
    proposal: ProcessChangeProposal,
    proposal_ref: ArtifactRef,
    analysis_ref: ArtifactRef,
    agent_questions: Sequence[ConsultationQuestionDraft],
    evidence_ref: ArtifactRef | None = None,
) -> ConsultationRequest:
    """The request is assembled by code: mandated question first, agent questions after."""
    questions = [ConsultationQuestion(question_id=MANDATED_QUESTION_ID, question=MANDATED_QUESTION, mandated=True)]
    for number, draft in enumerate(agent_questions, start=2):
        questions.append(
            ConsultationQuestion(question_id=f"Q-{number}", question=draft.question, rationale=draft.rationale)
        )
    return ConsultationRequest(
        proposal_ref=proposal_ref,
        analysis_ref=analysis_ref,
        questions=tuple(questions),
        changes_in_scope=proposal.change_ids,
        evidence_ref=evidence_ref,
    )


@dataclass(frozen=True)
class ConsultationClassification:
    outcome: str  # "completed" | "incomplete" | "failed"
    assessment: RiskAssessment | None
    reason: str | None
    unanswered_question_ids: tuple[str, ...]
    downgrade_reasons: tuple[str, ...] = ()

    @property
    def downgraded(self) -> bool:
        return bool(self.downgrade_reasons)


def _as_incomplete(assessment: RiskAssessment) -> RiskAssessment:
    # Re-validate rather than model_copy, so the incomplete copy is itself a valid contract.
    data = assessment.model_dump()
    data["completeness"] = "incomplete"
    return RiskAssessment.model_validate(data)


def classify_consultation(
    *, request_message_id: str, request: ConsultationRequest, result: object
) -> ConsultationClassification:
    """Decide what a Risk Agent result really is. It can only stay the same or get worse."""
    outcome = getattr(result, "outcome", None)
    all_questions = request.question_ids

    if outcome == "failed":
        return ConsultationClassification("failed", None, str(result.reason), all_questions)  # type: ignore[attr-defined]

    if outcome == "completed":
        assessment: RiskAssessment | None = result.assessment  # type: ignore[attr-defined]
    elif outcome == "incomplete":
        assessment = result.partial_assessment  # type: ignore[attr-defined]
    else:
        raise StepOutputError(f"unrecognised risk consultation result {type(result).__name__}")

    if assessment is not None and assessment.consultation_request_id != request_message_id:
        return ConsultationClassification(
            "failed", None,
            f"the assessment answers consultation {assessment.consultation_request_id}, not {request_message_id}",
            all_questions, downgrade_reasons=("assessment refers to a different consultation request",),
        )

    if outcome == "incomplete":
        unanswered = tuple(result.unanswered_question_ids) or all_questions  # type: ignore[attr-defined]
        return ConsultationClassification("incomplete", assessment, str(result.reason), unanswered)  # type: ignore[attr-defined]

    assert assessment is not None  # completed always carries an assessment (port contract)
    problems: list[str] = []
    answered = {response.question_id for response in assessment.question_responses}
    unanswered = tuple(q for q in all_questions if q not in answered)
    if unanswered:
        problems.append(f"unanswered consultation questions: {', '.join(unanswered)}")
    unexpected = sorted(answered - set(all_questions))
    if unexpected:
        problems.append(f"answers to questions that were not asked: {', '.join(unexpected)}")
    out_of_scope = sorted(
        {change for finding in assessment.findings for change in finding.affected_change_ids}
        - set(request.changes_in_scope)
    )
    if out_of_scope:
        problems.append(f"findings refer to changes outside the consultation scope: {', '.join(out_of_scope)}")
    covered = ({change for finding in assessment.findings for change in finding.affected_change_ids}
               | {c.change_id for c in assessment.no_finding_changes})
    uncovered = [change for change in request.changes_in_scope if change not in covered]
    if uncovered:
        # M3: found in a live run. A change the Risk Agent never assessed must not pass as "no risk".
        problems.append(f"changes in scope were not assessed: {', '.join(uncovered)}")

    if problems:
        return ConsultationClassification(
            "incomplete", _as_incomplete(assessment), "; ".join(problems), unanswered,
            downgrade_reasons=tuple(problems),
        )
    return ConsultationClassification("completed", assessment, None, ())


# RMP-POLICY 5.1: a critical finding means "the change must not proceed without redesign";
# a high finding means "mitigation is required".
ALLOWED_POSITIONS_BY_SEVERITY: dict[str, frozenset[str]] = {
    "critical": frozenset({"redesign", "withdraw"}),
    "high": frozenset({"proceed_with_mitigation", "redesign", "withdraw"}),
}


def worst_severity_by_change(assessment: RiskAssessment) -> dict[str, str]:
    worst: dict[str, str] = {}
    for finding in assessment.findings:
        for change_id in finding.affected_change_ids:
            current = worst.get(change_id)
            if current is None or SEVERITY_ORDER[finding.severity] > SEVERITY_ORDER[current]:
                worst[change_id] = finding.severity
    return worst


def check_consolidation(
    recommendation: ConsolidatedRecommendation,
    *,
    assessment: RiskAssessment,
    assessment_ref: ArtifactRef,
    proposal_change_ids: Sequence[str] | None = None,
) -> None:
    """The consolidation must reference the exact assessment and every one of its findings.

    Since M3 it must also not *weaken* them. A per-change position may not ignore the
    severity of the findings affecting that change, and may only name changes from the
    proposal.
    """
    if recommendation.risk_assessment_ref != assessment_ref:
        raise StepOutputError("the recommendation does not reference the assessed risk assessment")
    expected = set(assessment.finding_ids)
    referenced = set(recommendation.risk_finding_ids)
    dropped = sorted(expected - referenced)
    invented = sorted(referenced - expected)
    if dropped:
        raise StepOutputError(f"the recommendation dropped risk findings: {', '.join(dropped)}")
    if invented:
        raise StepOutputError(f"the recommendation references unknown findings: {', '.join(invented)}")
    worst = worst_severity_by_change(assessment)
    for change in recommendation.change_recommendations:
        if proposal_change_ids is not None and change.change_id not in proposal_change_ids:
            raise StepOutputError(f"the recommendation positions an unknown change: {change.change_id}")
        severity = worst.get(change.change_id)
        allowed = ALLOWED_POSITIONS_BY_SEVERITY.get(severity or "")
        if allowed is not None and change.position not in allowed:
            raise StepOutputError(
                f"{change.change_id}: position '{change.position}' would weaken a {severity} risk finding "
                f"(allowed: {', '.join(sorted(allowed))}; RMP-POLICY 5.1)"
            )


# ---------------------------------------------------------------------- RMP-POLICY 5.1 severity (M7)
#
# The control-effect clauses of RMP-POLICY 5.1, applied by code. The model still decides which
# controls apply and how each change affects each of them; code takes the key-control flag from
# the trusted catalogue and applies the policy to those classifications. A correct severity here
# is only as correct as the effect classification it starts from.

CONTROL_EFFECTS: tuple[str, ...] = ("removed", "bypassed", "materially_weakened", "partly_weakened", "not_weakened")
_ASCENDING = tuple(sorted(SEVERITY_ORDER, key=SEVERITY_ORDER.__getitem__))  # low .. critical


def allowed_severities(effect: str, *, key_control: bool) -> frozenset[str]:
    """The ratings RMP-POLICY 5.1 allows for one control effect, from its control-effect clauses.

    * critical: a key control is removed or bypassed (removed and bypassed are one clause);
    * high: a key control is materially weakened;
    * medium: a control is partly weakened, or a non-key control is weakened more than partly
      (high needs a significant impact; critical needs a key control or a likely breach of law,
      which the agent cannot establish from this corpus);
    * low: existing controls are adequate (medium for a noticeable impact).
    """
    if effect not in CONTROL_EFFECTS:
        raise ValueError(f"unknown control effect {effect!r}")
    if effect in ("removed", "bypassed") and key_control:
        return frozenset({"critical"})
    if effect == "materially_weakened" and key_control:
        return frozenset({"high"})
    if effect == "not_weakened":
        return frozenset({"low", "medium"})
    return frozenset({"medium", "high"})


@dataclass(frozen=True)
class SeverityDecision:
    severity: str | None  # the rating to store; None when no single rating fits every change
    raised_from: str | None  # the model's rating, when code raised it to the policy minimum
    problems: tuple[str, ...]  # why the rating cannot stand (shown to the model in a repair turn)


def _ordered(values: frozenset[str]) -> str:
    return ", ".join(s for s in _ASCENDING if s in values)


def _pair(change_id: str, control_id: str, effect: str, key_control: bool) -> str:
    return f"{change_id}/{control_id} {effect}" + (" (a key control in the catalogue)" if key_control else "")


def derive_finding_severity(
    model_severity: str, effects: Sequence[tuple[str, str, str, bool]],
) -> SeverityDecision:
    """Apply RMP-POLICY 5.1 to one finding.

    ``effects`` holds one ``(change_id, control_id, effect, key_control)`` per pair the finding
    asserts. Each change is judged on its own pairs, so an effect on one change can never justify
    the rating of another:

    * the rating is raised to the highest policy minimum among all pairs (never lowered);
    * for every change, at least one of that change's pairs must allow the rating.

    A rating that cannot stand gives one repair problem, which names the rating the model wrote
    (never the raised one as if the model had written it) and one of two causes:

    * **incompatible changes**: the minimum set by one change's pair is not allowed for another
      change, so no single rating fits; the finding must be split (or an effect corrected);
    * **cross-change raise**: raising the finding to one change's minimum would lift another
      change above what its own effects (or the model's rating) require; it must be split;
    * **over-rating**: the model's rating is above what some change's effects allow; it must be
      lowered (or an effect corrected).
    """
    if not effects:
        raise ValueError("a finding needs at least one control effect")
    rank = SEVERITY_ORDER.__getitem__
    by_change: dict[str, list[tuple[str, str, str, bool]]] = {}
    for item in effects:
        by_change.setdefault(item[0], []).append(item)

    def minimum(item: tuple[str, str, str, bool]) -> str:
        return min(allowed_severities(item[2], key_control=item[3]), key=rank)

    def allowed_for(change_id: str) -> frozenset[str]:
        return frozenset().union(*(allowed_severities(e, key_control=k) for _, _, e, k in by_change[change_id]))

    def described(change_id: str) -> str:
        pairs = "; ".join(_pair(*item) for item in by_change[change_id][:3])
        return f"{change_id}, whose effects ({pairs}) allow only {_ordered(allowed_for(change_id))}"

    floor = max((minimum(item) for item in effects), key=rank)
    severity = max(model_severity, floor, key=rank)
    incompatible = [c for c in by_change if floor not in allowed_for(c)]
    if incompatible:
        drivers = [item for item in effects if minimum(item) == floor]
        if rank(model_severity) < rank(floor):
            wrote = f"you wrote {model_severity}; policy code raised it to {floor}"
        elif model_severity == floor:
            wrote = f"you wrote {model_severity}, the minimum RMP-POLICY 5.1 requires here"
        else:
            wrote = f"you wrote {model_severity}; RMP-POLICY 5.1 requires at least {floor} here"
        together = ", ".join(sorted({item[0] for item in drivers} | set(incompatible)))
        problem = (
            f"severity: {wrote}, because of {'; '.join(_pair(*item) for item in drivers[:3])}. "
            f"{floor.capitalize()} is not allowed by RMP-POLICY 5.1 for "
            + "; and for ".join(described(c) for c in incompatible[:3])
            + f". {together} need different severities: rewrite this finding as separate findings, each with only "
            "its own affected_change_ids, control_ids, citations, control_effects, severity and severity_rationale. "
            "Keep every change in a finding or in changes_without_findings; the finding you keep keeps its key, each "
            "new finding gets a new key, and answers cite them in finding_keys. If an effect is wrong, correct the "
            "effect instead"
        )
        return SeverityDecision(None, None, (problem,))
    # A raise is justified only for a change whose own effects require it. If raising this finding
    # would lift another change above max(model rating, that change's own minimum), the finding
    # mixes ratings and must be split. This is no ceiling: a change may still carry a higher
    # rating the model gave it, and later evidence-backed bases can count as its own support.
    own = {c: max(model_severity, max((minimum(item) for item in by_change[c]), key=rank), key=rank)
           for c in by_change}
    lifted = [c for c in by_change if own[c] != severity]
    if lifted:  # here severity == floor > model_severity
        drivers = [item for item in effects if minimum(item) == floor]
        problem = (
            f"severity: you wrote {model_severity}; policy code would raise this finding to {floor} because of "
            f"{'; '.join(_pair(*item) for item in drivers[:3])}. That raise is not allowed by RMP-POLICY 5.1 for "
            + "; and for ".join(
                f"{c}, whose own effects ({'; '.join(_pair(*item) for item in by_change[c][:3])}) require only {own[c]}"
                for c in lifted[:3])
            + ": one change's effect cannot raise another change's rating. Rewrite this finding as separate "
            "findings, each with only its own affected_change_ids, control_ids, citations, control_effects, severity "
            "and severity_rationale. Keep every change in a finding or in changes_without_findings; the finding you "
            "keep keeps its key, each new finding gets a new key, and answers cite them in finding_keys. If an effect "
            "is wrong, correct the effect instead"
        )
        return SeverityDecision(None, None, (problem,))
    over = [c for c in by_change if severity not in allowed_for(c)]
    if over:  # here severity == model_severity > floor: the model's own rating is too high
        problem = (
            f"severity: you wrote {model_severity}, which is not allowed by RMP-POLICY 5.1 for "
            + "; and for ".join(described(c) for c in over[:3])
            + ". Lower the severity to one that every change's effects allow, or correct an effect if it is wrong"
        )
        return SeverityDecision(None, None, (problem,))
    return SeverityDecision(severity, model_severity if severity != model_severity else None, ())
