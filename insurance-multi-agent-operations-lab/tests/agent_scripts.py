"""Scripted model behaviour for the Ollama-backed agents (deterministic tests).

Each function returns the list of model responses for one agent step. The tool calls are
executed for real by the agent's toolbox and session; only the model's choices and drafts
are scripted.
"""

from __future__ import annotations

from typing import Any

from fakes import first_sentence, model_json, model_reply, model_tool_call, model_tool_calls

READY = model_reply("READY")

ANALYSIS_DRAFT: dict[str, Any] = {
    "summary": "The proposal targets online form abandonment by shortening the intake form.",
    "benefits": [{"statement": "Abandonment is 41 percent and highest on page 4.",
                  "citations": ["BOP-METRICS@2026.1#2.1"]}],
    "drawbacks": [{"statement": "Fewer fields may need more follow-up calls.", "citations": ["BOP-METRICS@2026.1#4.1"]}],
    "assumptions": ["Customers will finish a shorter form."],
    "uncertainties": ["The effect on fraud is not known to Business Operations."],
    "consultation_questions": [{"question": "Does deferring the police report weaken theft controls?",
                                "rationale": "CHG-2 changes when the number is collected."}],
}


def analysis_script(draft: dict[str, Any] | None = None, *, extra_drafts: list[Any] = ()) -> list[Any]:
    return [
        model_tool_calls(("search_knowledge", {"query": "online claim form abandonment"}),
                         ("get_knowledge_section", {"citation_id": "BOP-METRICS@2026.1#2.1"}),
                         ("get_knowledge_section", {"citation_id": "BOP-METRICS@2026.1#4.1"})),
        READY,
        model_json(draft or ANALYSIS_DRAFT),
        *extra_drafts,
    ]


RISK_READS = ("RCS-FRAUD@2026.1#4.2", "RCF-CTRL@2026.1#5.2", "RCS-CLAIMS-INTAKE@2026.1#3.1", "RCF-CTRL@2026.1#4.1",
              "RCS-CLAIMS-INTAKE@2026.1#5.2", "RCF-CTRL@2026.1#5.1", "RCS-PRIVACY@2026.1#2.1", "RCS-CONDUCT@2026.1#4")


def effect(control_id: str, kind: str, *citations: str, basis: str = "inferred",
           rationale: str = "The change alters what the control checks.") -> dict[str, Any]:
    """One control-effect record (M7), as a well-behaved model would write it: the change is the finding's."""
    return {"control_id": control_id, "effect": kind, "basis": basis, "rationale": rationale,
            "citations": list(citations)}


def risk_draft(question_ids: list[str], **overrides: Any) -> dict[str, Any]:
    draft: dict[str, Any] = {
        "evidence_sufficient": True,
        "findings": [
            {"key": "F1", "title": "Theft claims without a timely police report",
             "description": "Fraud screening is weakened.",
             "change_id": "CHG-2", "control_ids": ["CTL-FRAUD-02"],
             "citations": ["RCS-FRAUD@2026.1#4.2"],
             "evidence_quotes": [{"citation_id": "RCS-FRAUD@2026.1#4.2",
                                  "quote": first_sentence("RCS-FRAUD@2026.1#4.2")}],
             "control_effects": [effect("CTL-FRAUD-02", "materially_weakened", "RCS-FRAUD@2026.1#4.2")],
             "severity": "high", "severity_rationale": "A key fraud control is materially weakened.",
             "suggested_mitigations": ["Require the number within 48 hours."]},
            {"key": "F2", "title": "Existing customers not re-verified", "description": "Account takeover risk.",
             "change_id": "CHG-4", "control_ids": ["CTL-INTAKE-01"],
             "citations": ["RCS-CLAIMS-INTAKE@2026.1#3.1", "RCF-CTRL@2026.1#4.1"],
             "evidence_quotes": [{"citation_id": "RCF-CTRL@2026.1#4.1", "quote": first_sentence("RCF-CTRL@2026.1#4.1")}],
             "control_effects": [effect("CTL-INTAKE-01", "removed", "RCS-CLAIMS-INTAKE@2026.1#3.1",
                                        basis="stated_in_source")],
             "severity": "critical", "severity_rationale": "A key control would be removed.",
             "suggested_mitigations": ["Keep the one-time passcode."]},
            {"key": "F3", "title": "Photo-only evidence",
             "description": "Evidence may be insufficient above the threshold.",
             "change_id": "CHG-3", "control_ids": ["CTL-EVID-03"],
             "citations": ["RCS-CLAIMS-INTAKE@2026.1#5.2"], "evidence_quotes": [],
             "control_effects": [effect("CTL-EVID-03", "partly_weakened", "RCS-CLAIMS-INTAKE@2026.1#5.2")],
             "severity": "medium", "severity_rationale": "Partly weakened.", "suggested_mitigations": []},
        ],
        "changes_without_findings": [
            {"change_id": "CHG-1", "reason": "Data minimisation supports fewer fields.",
             "citations": ["RCS-PRIVACY@2026.1#2.1"]},
            {"change_id": "CHG-5", "reason": "Automated acknowledgements are allowed if they do not imply acceptance.",
             "citations": ["RCS-CONDUCT@2026.1#4"]},
        ],
        "answers": [{"question_id": q, "answer": f"See the findings for {q}.", "finding_keys": ["F1"]}
                    for q in question_ids],
        "open_questions": [], "limitations": ["Fictional guidance only."],
        "model_suggestions": ["Consider a staged rollout."],
    }
    draft.update(overrides)
    return draft


def risk_script(question_ids: list[str], draft: dict[str, Any] | None = None, *, extra_drafts: list[Any] = (),
                reads: tuple[str, ...] = RISK_READS) -> list[Any]:
    return [
        model_tool_calls(("search_knowledge", {"query": "theft police report number"}),
                         *[("get_knowledge_section", {"citation_id": cid}) for cid in reads],
                         ("get_control_information", {"control_id": "CTL-FRAUD-02"})),
        READY,  # ends the investigation
        READY,  # answers the orchestrator's coverage reminder
        model_json(draft or risk_draft(question_ids)),
        *extra_drafts,
    ]


def consolidation_draft(finding_ids: list[str], positions: dict[str, str] | None = None, **overrides: Any) -> dict:
    positions = positions or {"CHG-1": "proceed", "CHG-2": "proceed_with_mitigation", "CHG-3": "proceed_with_mitigation",
                              "CHG-4": "redesign", "CHG-5": "proceed"}
    draft = {
        "summary": "The proposal is revised to keep identity re-verification and a 48 hour police report rule.",
        "benefits": [{"statement": "Abandonment is high on page 4.", "citations": ["BOP-METRICS@2026.1#2.1"]}],
        "finding_responses": [{"finding_id": fid, "response": f"Mitigation planned for {fid}."} for fid in finding_ids],
        "change_positions": [{"change_id": c, "position": p, "rationale": f"Position for {c}."}
                             for c, p in positions.items()],
        "decision_requested": "Decide whether to plan the revised changes.",
    }
    draft.update(overrides)
    return draft


def consolidation_script(finding_ids: list[str], draft: dict | None = None, *, extra_drafts: list[Any] = ()) -> list:
    return [
        model_tool_call("get_knowledge_section", citation_id="BOP-METRICS@2026.1#2.1"),
        READY,
        model_json(draft or consolidation_draft(finding_ids)),
        *extra_drafts,
    ]
