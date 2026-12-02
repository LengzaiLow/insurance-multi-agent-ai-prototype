"""Business Operations Agent on the local model (implements ``BusinessOperationsPort``).

**Analysis** (step ``business_analysis``):
1. Sanitise the proposal.
2. Let qwen3:8b investigate with its knowledge tools.
3. Ask for an ``AnalysisDraft`` and convert it to a ``BusinessAnalysis``, with decision
   language removed.
4. Check the evidence against the session ledger, with one repair turn when needed.

If the draft still cannot be validated, a **labelled deterministic fallback** is returned
(``produced_by="deterministic_fallback"``) so the mandatory Risk consultation still happens.
It is never presented as an AI analysis.

**Consolidation** (step ``business_consolidation``): the same pattern with a
``ConsolidationDraft``. Code, not the model, decides:

* that every risk finding is listed (``risk_finding_ids`` is the assessment's own list);
* that every finding gets a response;
* which findings affect each change.

The step's severity rule is applied here too, so the model gets a repair turn before the
workflow would reject the output.

Model failures (server down, timeout, model missing) raise ``AgentModelError``, which the
engine retries within its attempt budget.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from ops_lab.agents.base import AgentLimits, AgentModelError, AgentRun, Guardrail, sanitise_proposal, validation_problems
from ops_lab.agents.drafts import AnalysisDraft, ConsolidationDraft
from ops_lab.agents.ports import AnalysisInput, ConsolidationInput
from ops_lab.agents.prompts import (
    BUSINESS_ANALYSIS_SYSTEM,
    CONSOLIDATION_SYSTEM,
    analysis_draft_prompt,
    analysis_task,
    consolidation_draft_prompt,
    consolidation_task,
)
from ops_lab.agents.telemetry import AgentTelemetry
from ops_lab.contracts import (
    BusinessAnalysis,
    ChangeRecommendation,
    ConsolidatedRecommendation,
    ConsultationQuestionDraft,
    EvidencedStatement,
    MitigationProposal,
)
from ops_lab.knowledge import KnowledgeSession
from ops_lab.knowledge.evidence import evidence_problems
from ops_lab.llm.client import ChatClient, LLMError
from ops_lab.workflows.errors import StepOutputError
from ops_lab.workflows.rules import ALLOWED_POSITIONS_BY_SEVERITY, check_consolidation, worst_severity_by_change

AGENT_ID = "business-operations"


def _statements(items: list[Any], guard: Guardrail, where: str) -> tuple[EvidencedStatement, ...]:
    return tuple(EvidencedStatement(statement=guard.clean(item.statement, where), citations=tuple(item.citations))
                 for item in items if item.statement.strip())


class OllamaBusinessAgent:
    def __init__(self, client: ChatClient, limits: AgentLimits | None = None) -> None:
        self.client = client
        self.limits = limits or AgentLimits()

    # ------------------------------------------------------------------ analysis

    def analyse_proposal(self, request: AnalysisInput, knowledge: KnowledgeSession,
                         telemetry: AgentTelemetry | None = None) -> BusinessAnalysis:
        run = AgentRun(client=self.client, session=knowledge, telemetry=telemetry, limits=self.limits,
                       agent_id=AGENT_ID, task="analyse_proposal", system_prompt=BUSINESS_ANALYSIS_SYSTEM,
                       include_controls=False)
        proposal, input_notes = sanitise_proposal(request.proposal, run.telemetry)
        built: dict[str, Any] = {}

        def validate(draft: AnalysisDraft) -> list[str]:
            guard = Guardrail(list(input_notes))
            try:
                analysis = BusinessAnalysis(
                    summary=guard.clean(draft.summary, "summary"),
                    intended_benefits=_statements(draft.benefits, guard, "benefits"),
                    drawbacks=_statements(draft.drawbacks, guard, "drawbacks"),
                    assumptions=tuple(guard.clean(a, "assumptions") for a in draft.assumptions),
                    uncertainties=tuple(guard.clean(u, "uncertainties") for u in draft.uncertainties),
                    consultation_questions=tuple(
                        ConsultationQuestionDraft(question=guard.clean(q.question, "consultation question"),
                                                  rationale=guard.clean_optional(q.rationale, "question rationale"))
                        for q in draft.consultation_questions if q.question.strip()),
                    guardrail_notes=tuple(guard.notes[:20]),
                    produced_by="model",
                )
            except ValidationError as exc:
                return validation_problems(exc)
            problems = evidence_problems(knowledge, analysis)
            if not problems:
                built.update(output=analysis, guard=guard)
            return problems

        try:
            run.investigate(analysis_task(proposal, knowledge.as_of))
            result = run.draft(analysis_draft_prompt(list(knowledge.retrieved)), AnalysisDraft, validate)
        except LLMError as exc:
            run.finish("error", exc.code)
            raise AgentModelError(exc.code, AGENT_ID) from exc
        if result.draft is not None:
            run.finish("model", None, built["guard"].removals)
            return built["output"]
        run.finish("fallback", "draft_invalid")
        return self._fallback_analysis(proposal, input_notes)

    @staticmethod
    def _fallback_analysis(proposal: Any, notes: list[str]) -> BusinessAnalysis:
        changes = ", ".join(proposal.change_ids)
        return BusinessAnalysis(
            summary=(
                "Deterministic fallback: the local model's analysis could not be validated, so no AI business "
                f"analysis is included. The proposal lists the changes {changes}. They are passed to the "
                "mandatory Risk consultation unchanged, and a person should complete the business analysis."
            ),
            uncertainties=("No AI analysis of benefits, drawbacks or evidence was produced.",),
            guardrail_notes=tuple([*notes, "deterministic fallback: the model's draft failed validation"][:20]),
            produced_by="deterministic_fallback",
        )

    # ------------------------------------------------------------------ consolidation

    def consolidate(self, request: ConsolidationInput, knowledge: KnowledgeSession,
                    telemetry: AgentTelemetry | None = None) -> ConsolidatedRecommendation:
        run = AgentRun(client=self.client, session=knowledge, telemetry=telemetry, limits=self.limits,
                       agent_id=AGENT_ID, task="consolidate_findings", system_prompt=CONSOLIDATION_SYSTEM,
                       include_controls=False, max_tool_calls=min(4, self.limits.max_tool_calls))
        proposal, input_notes = sanitise_proposal(request.proposal, run.telemetry)
        assessment = request.assessment
        finding_ids = assessment.finding_ids
        change_ids = proposal.change_ids
        worst = worst_severity_by_change(assessment)
        affecting = {c: tuple(f.finding_id for f in assessment.findings if c in f.affected_change_ids) for c in change_ids}
        built: dict[str, Any] = {}

        def validate(draft: ConsolidationDraft) -> list[str]:
            guard = Guardrail(list(input_notes))
            problems: list[str] = []
            responses = {}
            for item in draft.finding_responses:
                if item.finding_id not in finding_ids:
                    problems.append(f"finding_responses: {item.finding_id[:20]} is not a finding of this assessment")
                elif item.response.strip():
                    responses[item.finding_id] = guard.clean(item.response, f"response to {item.finding_id}")
            problems.extend(f"finding_responses: {fid} has no response" for fid in finding_ids if fid not in responses)
            positions = {}
            for item in draft.change_positions:
                if item.change_id not in change_ids:
                    problems.append(f"change_positions: {item.change_id[:20]} is not a change in the proposal")
                else:
                    positions[item.change_id] = item
            problems.extend(f"change_positions: {cid} has no position" for cid in change_ids if cid not in positions)
            if problems:
                return problems
            try:
                recommendation = ConsolidatedRecommendation(
                    risk_assessment_ref=request.assessment_ref,
                    summary=guard.clean(draft.summary, "summary"),
                    benefits=_statements(draft.benefits, guard, "benefits"),
                    risk_finding_ids=finding_ids,  # every finding, always: set by code, not by the model
                    mitigation_proposals=tuple(MitigationProposal(finding_id=fid, response=responses[fid])
                                               for fid in finding_ids),
                    change_recommendations=tuple(
                        ChangeRecommendation(change_id=cid, position=positions[cid].position,
                                             rationale=guard.clean(positions[cid].rationale, f"rationale for {cid}"),
                                             finding_ids=affecting[cid])
                        for cid in change_ids),
                    decision_requested=guard.clean(draft.decision_requested, "decision requested"),
                    guardrail_notes=tuple(guard.notes[:20]),
                    produced_by="model",
                )
            except ValidationError as exc:
                return validation_problems(exc)
            try:
                check_consolidation(recommendation, assessment=assessment, assessment_ref=request.assessment_ref,
                                    proposal_change_ids=change_ids)
            except StepOutputError as exc:
                return [str(exc)]
            problems = evidence_problems(knowledge, recommendation)
            if not problems:
                built.update(output=recommendation, guard=guard)
            return problems

        limits = {c: ", ".join(sorted(ALLOWED_POSITIONS_BY_SEVERITY[s])) for c, s in worst.items()
                  if s in ALLOWED_POSITIONS_BY_SEVERITY}
        try:
            run.investigate(consolidation_task(proposal, request.analysis, assessment))
            result = run.draft(consolidation_draft_prompt(finding_ids, change_ids, list(knowledge.retrieved), limits),
                               ConsolidationDraft, validate)
        except LLMError as exc:
            run.finish("error", exc.code)
            raise AgentModelError(exc.code, AGENT_ID) from exc
        if result.draft is not None:
            run.finish("model", None, built["guard"].removals)
            return built["output"]
        run.finish("fallback", "draft_invalid")
        return self._fallback_consolidation(request, change_ids, affecting, worst, input_notes)

    @staticmethod
    def _fallback_consolidation(request: ConsolidationInput, change_ids: tuple[str, ...],
                                affecting: dict[str, tuple[str, ...]], worst: dict[str, str],
                                notes: list[str]) -> ConsolidatedRecommendation:
        """Conservative and clearly labelled: positions follow risk severity, not a business judgment."""
        conservative = {"critical": "redesign", "high": "proceed_with_mitigation"}
        return ConsolidatedRecommendation(
            risk_assessment_ref=request.assessment_ref,
            summary=("Deterministic fallback: the local model's consolidation could not be validated. Every risk "
                     "finding is listed without a business response, and per-change positions are set "
                     "conservatively from the risk severity (RMP-POLICY 5.1). A person should prepare the business "
                     "response before a decision is made."),
            risk_finding_ids=request.assessment.finding_ids,
            mitigation_proposals=tuple(
                MitigationProposal(finding_id=fid, response="No business response was generated (deterministic "
                                                            "fallback); one is needed before a decision.")
                for fid in request.assessment.finding_ids),
            change_recommendations=tuple(
                ChangeRecommendation(change_id=cid, position=conservative[worst[cid]],
                                     rationale="Set by the deterministic fallback from the risk severity; not a "
                                               "business judgment.", finding_ids=affecting[cid])
                for cid in change_ids if worst.get(cid) in conservative),
            decision_requested="Ask the business owner for a full response to the risk findings before deciding.",
            guardrail_notes=tuple([*notes, "deterministic fallback: the model's draft failed validation"][:20]),
            produced_by="deterministic_fallback",
        )
