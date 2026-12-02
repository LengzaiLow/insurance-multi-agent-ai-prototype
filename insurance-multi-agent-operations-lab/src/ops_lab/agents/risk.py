"""Risk & Compliance Agent on the local model (implements ``RiskCompliancePort``).

1. Sanitise the proposal.
2. Let qwen3:8b investigate with its knowledge tools, including the control catalogue.
3. Ask for a ``RiskDraft`` and convert it.

Code, not the model, assigns finding IDs and the consultation request ID, and decides
``completeness``. An assessment is ``complete`` only if the model says the evidence was
sufficient, every consultation question is answered, and there are findings (or an explicit
no-findings rationale). Otherwise the result is ``RiskConsultationIncomplete``, which the
workflow routes to ``risk_consultation_failed``, away from the approval path.

Verified evidence and model suggestions are kept apart:

* ``citations``, ``control_ids`` and ``evidence`` quotes are verified by code against the
  session ledger, the control catalogue and the passage text;
* ``description``, ``severity_rationale``, ``suggested_mitigations`` and ``model_suggestions``
  are the model's reasoning and suggestions.

Confidential sections may be cited but never quoted, and the whole result is checked for
verbatim confidential text before it can leave the department.

Severity (M7): for every (change, control) pair a finding asserts, the model classifies the
effect (removed, bypassed, materially weakened, partly weakened, not weakened) with a rationale
and citations. Code then applies RMP-POLICY 5.1 using the key-control flag from the trusted
catalogue (``workflows.rules.derive_finding_severity``): an under-rating is raised to the policy
minimum (recorded with the model's original rating and a code note), and a rating that the
stated effects do not allow is sent back for repair. This enforces the policy on the model's
classifications; it does not verify that the classifications, or the controls chosen, are right.

If no draft can be validated, the result is an **incomplete**, labelled deterministic
fallback, never a completed assessment. Model failures raise ``AgentModelError``.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from ops_lab.agents.base import AgentLimits, AgentModelError, AgentRun, Guardrail, sanitise_proposal, validation_problems
from ops_lab.agents.drafts import RiskDraft
from ops_lab.agents.finding_identity import FindingSignature, key_ledger, same_finding, signature, valid_key
from ops_lab.agents.ports import (
    ConsultationInput,
    RiskConsultationCompleted,
    RiskConsultationFailed,
    RiskConsultationIncomplete,
)
from ops_lab.agents.prompts import RISK_SYSTEM, coverage_reminder, risk_draft_prompt, risk_task
from ops_lab.agents.telemetry import AgentTelemetry
from ops_lab.contracts import (
    SEVERITY_ORDER,
    ControlEffect,
    EvidenceQuote,
    NoFindingChange,
    QuestionResponse,
    RiskAssessment,
    RiskFinding,
)
from ops_lab.knowledge import KnowledgeSession
from ops_lab.knowledge.evidence import evidence_problems
from ops_lab.llm.client import ChatClient, LLMError
from ops_lab.workflows.rules import SeverityDecision, allowed_severities, derive_finding_severity

AGENT_ID = "risk-compliance"
# Problems that ask the model to split, remove or re-key findings get the key ledger appended.
_RESTRUCTURING = ("separate findings", "finding key", "remove this whole finding", "remove the finding")


def _pairs(pairs: list[tuple[str, str]] | set[tuple[str, str]]) -> str:
    return ", ".join(f"{change}/{control}" for change, control in sorted(pairs))[:240]
INSUFFICIENT = "the Risk & Compliance Agent reported that the retrieved guidance was not sufficient"


class OllamaRiskAgent:
    def __init__(self, client: ChatClient, limits: AgentLimits | None = None) -> None:
        self.client = client
        self.limits = limits or AgentLimits()

    def assess(self, request: ConsultationInput, knowledge: KnowledgeSession, telemetry: AgentTelemetry | None = None
               ) -> RiskConsultationCompleted | RiskConsultationIncomplete | RiskConsultationFailed:
        run = AgentRun(client=self.client, session=knowledge, telemetry=telemetry, limits=self.limits,
                       agent_id=AGENT_ID, task="assess_consultation", system_prompt=RISK_SYSTEM, include_controls=True)
        proposal, input_notes = sanitise_proposal(request.proposal, run.telemetry)
        consultation = request.request
        question_ids = consultation.question_ids
        scope = set(consultation.changes_in_scope)
        built: dict[str, Any] = {}
        # M7: what each finding key meant in the last draft where it passed (one run, all drafts).
        key_history: dict[str, FindingSignature] = {}

        def validate(draft: RiskDraft) -> list[str]:
            guard = Guardrail(list(input_notes))
            problems: list[str] = []
            pair_effects: dict[tuple[str, str], set[str]] = {}
            known_controls = ", ".join(knowledge.control_ids_seen()) or "(none retrieved)"
            keys = [f.key for f in draft.findings]
            usable = {k for k in keys if valid_key(k) and keys.count(k) == 1}

            def label_of(number: int, finding: Any) -> str:
                name = f"finding {finding.key}" if finding.key in usable else f"findings[{number}]"
                return f"{name} '{finding.title[:60]}'"

            def screened(title: str) -> str:
                # Ledger titles are untrusted model text from any earlier draft: the confidentiality
                # checks applied to stored output decide whether one may be repeated.
                leaked = knowledge.confidential_leaks([title]) or knowledge.confidential_figures([title])
                return "(title withheld: confidential content)" if leaked else title

            # Keys whose findings this repair asks to remove ("remove") or to correct or remove ("pending").
            retiring: dict[str, str] = {}

            def with_ledger(found: list[str]) -> list[str]:
                # Once, on the first problem that restructures findings, so the repair keeps keys. A key
                # being removed is never listed as one to keep: the ledger cannot contradict a removal.
                for index, problem in enumerate(found):
                    if key_history and any(phrase in problem for phrase in _RESTRUCTURING):
                        ledger = key_ledger(key_history, keys, screen=screened, retire=retiring, current=passed)
                        found[index] = f"{problem}. {ledger}"
                        break
                return found

            # Stable keys: valid, unique, and still meaning the same finding as in earlier drafts.
            for number, finding in enumerate(draft.findings, start=1):
                if not valid_key(finding.key):
                    problems.append(f"findings[{number}] '{finding.title[:60]}': finding key {finding.key[:20]!r} is not "
                                    "valid; use a short label such as F1 (a letter, then up to 15 letters, digits, - or _)")
            for key in sorted({k for k in keys if valid_key(k) and keys.count(k) > 1}):
                titles = "; ".join(f"'{f.title[:40]}'" for f in draft.findings if f.key == key)
                problems.append(f"finding key {key} is used by more than one finding ({titles}); give each finding its "
                                "own key")
            passed: dict[str, FindingSignature] = {}
            for number, finding in enumerate(draft.findings, start=1):
                if finding.key not in usable:
                    continue
                now = signature(finding.title, finding.description, [finding.change_id], finding.control_ids)
                before = key_history.get(finding.key)
                if before is not None and not same_finding(before, now):
                    problems.append(f"{label_of(number, finding)}: reuses finding key {finding.key}, which an earlier "
                                    f"draft gave to a different finding ({before.describe()}). Keep a finding's key "
                                    "when you correct it, give a new finding a new key, never renumber keys, and cite "
                                    "the right keys in answers")
                else:
                    passed[finding.key] = now
            key_history.update(passed)  # a rejected reuse keeps the key's earlier meaning
            for number, finding in enumerate(draft.findings, start=1):
                label = label_of(number, finding)
                outside = finding.change_id not in scope
                if outside:
                    problems.append(f"{label}: change_id must be one of {', '.join(sorted(scope))}")
                name = finding.key if finding.key in usable else "its key"
                if not finding.control_ids:
                    if all(e.effect == "not_weakened" for e in finding.control_effects):
                        # No control and, by the model's own effects, no weakness: this draft cannot record
                        # it as a finding. Not a judgement that the change is harmless (impact and legal
                        # bases are not modelled yet), hence the open_questions route below.
                        if finding.key in passed:
                            retiring[finding.key] = "remove"
                        change = finding.change_id
                        problems.append(
                            f"{label} ({change}): control_ids is empty and its effects report no weakened control, but "
                            "a finding here must name a control its change weakens: remove this whole finding (do not "
                            f"keep {name} as a placeholder or add a control just to keep it) and remove {name} from "
                            f"every answer's finding_keys. If no other finding covers {change}, add {change} to "
                            f"changes_without_findings with a reason and citations. If {change} still carries a risk "
                            "that no control covers (customer, financial, regulatory or legal impact), do not call it "
                            "harmless: describe it in open_questions and set evidence_sufficient to false")
                    else:
                        if finding.key in passed:
                            retiring[finding.key] = "pending"
                        problems.append(
                            f"{label}: control_ids is empty; name the control from your tool results ({known_controls}) "
                            "that this change weakens, with a matching effect, but never add a control that does not "
                            "apply just to keep the finding. If no control covers this risk, remove this whole finding "
                            f"and remove {name} from every answer's finding_keys, describe the risk in open_questions "
                            "and set evidence_sufficient to false")
                if not finding.citations:
                    problems.append(f"{label}: citations is empty; cite the sections you retrieved")
                change = finding.change_id
                controls = list(dict.fromkeys(finding.control_ids))
                if controls and not outside:
                    stated = [e.control_id for e in finding.control_effects]
                    missing = {(change, k) for k in controls if k not in stated}
                    extra = {(change, k) for k in stated if k not in controls}
                    duplicated = {(change, k) for k in stated if stated.count(k) > 1}
                    if missing or extra or duplicated:
                        problems.append(
                            f"{label}: control_effects needs exactly one item for each of its control_ids"
                            + (f"; missing {_pairs(missing)}" if missing else "")
                            + (f"; not controls of this finding {_pairs(extra)}" if extra else "")
                            + (f"; duplicated {_pairs(duplicated)}" if duplicated else ""))
                    uncited = {(change, e.control_id) for e in finding.control_effects if not e.citations}
                    if uncited:
                        problems.append(f"{label}: control_effects {_pairs(uncited)} need at least one citation from "
                                        "your retrieved list")
                    if finding.control_effects and all(e.effect == "not_weakened" for e in finding.control_effects):
                        if finding.key in passed:
                            retiring[finding.key] = "pending"
                        problems.append(
                            f"{label}: every control_effect is not_weakened "
                            f"({_pairs({(change, e.control_id) for e in finding.control_effects})}), so this "
                            "finding reports no weakened control. Either (a) if one of its controls really is weakened, "
                            "correct that effect and explain why in its rationale, or (b) remove this whole finding (do "
                            f"not keep {name} as a placeholder), remove {name} from every answer's finding_keys, and add "
                            f"{change} to changes_without_findings with a reason and citations unless another finding "
                            f"covers it. If {change} still carries a risk that no control covers, describe it in "
                            "open_questions and set evidence_sufficient to false")
                for effect in finding.control_effects:
                    pair_effects.setdefault((finding.change_id, effect.control_id), set()).add(effect.effect)
            contradictory = {pair for pair, effects in pair_effects.items() if len(effects) > 1}
            if contradictory:
                problems.append(f"control_effects contradict each other: {_pairs(contradictory)} have different effects "
                                "in different findings; a change has one effect on a control")
            for answer in draft.answers:
                if answer.question_id not in question_ids:
                    problems.append(f"answers: {answer.question_id[:12]} is not a question of this consultation")
                for key in dict.fromkeys(answer.finding_keys):
                    if key not in keys:
                        problems.append(f"answers: {answer.question_id[:12]} cites finding key {key[:20]}, but no "
                                        "finding in this draft has that key; cite only keys of findings in this draft, "
                                        "and remove the key of a finding you removed")
            for item in draft.changes_without_findings:
                if item.change_id not in scope:
                    problems.append(f"changes_without_findings: {item.change_id[:20]} is not in the consultation scope")
                elif not item.citations:
                    problems.append(f"changes_without_findings: {item.change_id} needs at least one citation")
            answered = {a.question_id for a in draft.answers if a.question_id in question_ids and a.answer.strip()}
            unanswered = tuple(q for q in question_ids if q not in answered)
            if draft.evidence_sufficient and unanswered:
                problems.append(f"answers: every question must be answered when evidence_sufficient is true; "
                                f"missing {', '.join(unanswered)}")
            with_findings = {f.change_id for f in draft.findings}
            no_finding = {item.change_id: item for item in draft.changes_without_findings
                          if item.change_id in scope and item.change_id not in with_findings}
            uncovered = [c for c in consultation.changes_in_scope if c not in with_findings and c not in no_finding]
            if draft.evidence_sufficient and uncovered:
                problems.append(f"every change in scope needs a finding or a changes_without_findings entry; "
                                f"missing {', '.join(uncovered)}. Add a changes_without_findings item for each "
                                "(change_id, reason, citations from your retrieved list), or set "
                                "evidence_sufficient to false")
            if problems:
                return with_ledger(problems)
            # RMP-POLICY 5.1 on the model's effect classifications, with key flags from the catalogue.
            # A finding naming an unknown or retired control is left to the evidence check below.
            decisions: dict[int, SeverityDecision] = {}
            severity_notes: list[str] = []
            for number, finding in enumerate(draft.findings, start=1):
                infos = {cid: knowledge.catalogue_control(cid) for cid in dict.fromkeys(finding.control_ids)}
                if any(info is None or info.status != "active" for info in infos.values()):
                    continue
                effects = [(finding.change_id, e.control_id, e.effect, infos[e.control_id].key_control)
                           for e in finding.control_effects]
                decision = derive_finding_severity(finding.severity, effects)
                if decision.problems:
                    problems.extend(f"{label_of(number, finding)}: {p}" for p in decision.problems)
                    continue
                decisions[number] = decision
                if decision.raised_from is not None:
                    drivers = [f"{c}/{k} {e}{' (key control in the catalogue)' if key else ''}" for c, k, e, key in effects
                               if min(allowed_severities(e, key_control=key), key=SEVERITY_ORDER.__getitem__)
                               == decision.severity][:3]
                    # Reviewers see this note: the raise is code's, the control and effect are the model's.
                    severity_notes.append(f"RF-{number}: severity raised by code from {decision.raised_from} to "
                                          f"{decision.severity} (RMP-POLICY 5.1). The control and effect are the "
                                          f"model's, not verified by code: {'; '.join(drivers)}"[:300])
            if problems:  # one change per finding: a severity problem never splits findings, so no ledger
                return problems
            findings_present = bool(draft.findings) or bool(draft.no_material_findings_rationale.strip())
            complete = draft.evidence_sufficient and not unanswered and findings_present and not uncovered
            stored_id = {f.key: f"RF-{number}" for number, f in enumerate(draft.findings, start=1)}
            try:
                assessment = RiskAssessment(
                    consultation_request_id=request.request_message_id,
                    findings=tuple(
                        RiskFinding(
                            finding_id=f"RF-{number}",
                            draft_key=f.key,
                            title=guard.clean(f.title, f"RF-{number} title"),
                            description=guard.clean(f.description, f"RF-{number} description"),
                            affected_change_ids=(f.change_id,),  # stage 2B: exactly one change
                            control_ids=tuple(dict.fromkeys(f.control_ids)),
                            citations=tuple(dict.fromkeys(f.citations)),
                            evidence=tuple(EvidenceQuote(citation_id=q.citation_id, quote=q.quote)
                                           for q in f.evidence_quotes if q.quote.strip()),
                            control_effects=tuple(
                                ControlEffect(change_id=f.change_id, control_id=e.control_id, effect=e.effect,
                                              basis=e.basis,
                                              rationale=guard.clean(e.rationale, f"RF-{number} effect rationale"),
                                              citations=tuple(dict.fromkeys(e.citations)))
                                for e in f.control_effects),
                            severity=decisions[number].severity if number in decisions else f.severity,
                            model_severity=decisions[number].raised_from if number in decisions else None,
                            severity_rationale=guard.clean(f.severity_rationale, f"RF-{number} rationale"),
                            suggested_mitigations=tuple(guard.clean(m, f"RF-{number} mitigation")
                                                        for m in f.suggested_mitigations),
                        )
                        for number, f in enumerate(draft.findings, start=1)),
                    question_responses=tuple(
                        QuestionResponse(question_id=a.question_id, answer=guard.clean(a.answer, f"answer {a.question_id}"),
                                         finding_ids=tuple(dict.fromkeys(stored_id[k] for k in a.finding_keys)))
                        for a in draft.answers if a.question_id in answered),
                    no_material_findings_rationale=(None if draft.findings else
                                                    guard.clean_optional(draft.no_material_findings_rationale,
                                                                         "no-findings rationale")),
                    open_questions=tuple(guard.clean(q, "open questions") for q in draft.open_questions),
                    limitations=tuple(guard.clean(item, "limitations") for item in draft.limitations),
                    model_suggestions=tuple(guard.clean(s, "model suggestions") for s in draft.model_suggestions),
                    no_finding_changes=tuple(
                        NoFindingChange(change_id=cid, rationale=guard.clean(item.reason, f"{cid} no-finding reason"),
                                        citations=tuple(dict.fromkeys(item.citations)))
                        for cid, item in no_finding.items()),
                    guardrail_notes=tuple([*guard.notes, *severity_notes][:20]),
                    completeness="complete" if complete else "incomplete",
                    produced_by="model",
                )
            except ValidationError as exc:
                return validation_problems(exc)
            problems = evidence_problems(knowledge, assessment, check_controls=True, guard_confidential=assessment)
            if not problems and len(decisions) != len(draft.findings):
                # Fail closed: every stored severity must have been checked against RMP-POLICY 5.1.
                problems = ["control_ids: every control of a finding must be an active catalogue control"]
            if not problems:
                built.update(output=assessment, guard=guard, unanswered=unanswered)
            return problems

        try:
            run.investigate(risk_task(proposal, consultation, knowledge.as_of))
            if not run.toolbox.budget_exhausted:
                # The orchestrator's coverage reminder: the model still decides what, if anything, to search.
                run.investigate(coverage_reminder(proposal, consultation.changes_in_scope), max_rounds=3)
            result = run.draft(
                risk_draft_prompt(question_ids, consultation.changes_in_scope, list(knowledge.retrieved),
                                  knowledge.control_ids_seen()),
                RiskDraft, validate)
        except LLMError as exc:
            run.finish("error", exc.code)
            raise AgentModelError(exc.code, AGENT_ID) from exc

        if result.draft is None:
            run.finish("fallback", "draft_invalid")
            return RiskConsultationIncomplete(
                reason="the Risk & Compliance Agent could not produce a verifiable assessment (deterministic fallback)",
                partial_assessment=RiskAssessment(
                    consultation_request_id=request.request_message_id,
                    limitations=("The local model's assessment failed validation, so no findings are reported.",),
                    open_questions=("A Risk Officer must assess this proposal; the retrieval record lists the "
                                    "guidance the agent consulted.",),
                    guardrail_notes=tuple([*input_notes, "deterministic fallback: no AI assessment"][:20]),
                    completeness="incomplete", produced_by="deterministic_fallback",
                ),
                unanswered_question_ids=question_ids,
            )
        assessment: RiskAssessment = built["output"]
        if assessment.completeness == "complete":
            run.finish("model", None, built["guard"].removals)
            return RiskConsultationCompleted(assessment=assessment)
        run.finish("model_incomplete", "evidence_insufficient", built["guard"].removals)
        return RiskConsultationIncomplete(reason=INSUFFICIENT, partial_assessment=assessment,
                                          unanswered_question_ids=built["unanswered"])
