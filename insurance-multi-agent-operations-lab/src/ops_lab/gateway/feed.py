"""The operations feed: recorded workflow activity as safe, sequenced events (protocol ``fmi-ops/1``).

Every operations event is derived from one audit-log event and carries that event's sequence
number (``seq``). The audit log is append-only and hash-chained, so:

* events come in the order they were committed;
* a client resumes with ``after=<last seq seen>`` and receives every later event exactly once,
  with no gaps and no duplicates, after a refresh, a reconnect or a gateway restart;
* nothing here is estimated or simulated. An event exists only because the workflow engine,
  an agent run or a human action recorded it.

**What is never included:** prompts, model text, hidden reasoning, finding descriptions,
evidence quotes, section text, confidential titles or thresholds, rationales, proposal
details, or private reports. Each output field below is copied from a known, metadata-only
field of the audit event (or of the referenced message or artifact), never passed through
wholesale.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass
from typing import Any

from ops_lab.gateway.config import GatewaySettings
from ops_lab.store import AuditEvent, SqliteStore, UnknownRecordError

PROTOCOL = "fmi-ops/1"
WORKFLOW_ID_RE = re.compile(r"^WF-[0-9]{4,6}$")


@dataclass(frozen=True)
class AgentInfo:
    agent_id: str
    name: str
    department: str
    responsibilities: str
    portal: str  # key into the link registry


AGENTS: dict[str, AgentInfo] = {
    "business-operations": AgentInfo(
        "business-operations", "Business Operations Agent", "Business Operations",
        "Analyses process-change proposals, requests the mandatory Risk consultation, and consolidates the Risk "
        "findings into a recommendation for the human Business Approver.", "business"),
    "risk-compliance": AgentInfo(
        "risk-compliance", "Risk & Compliance Agent", "Risk & Compliance",
        "Assesses every proposed change against the control guidance with its authorised knowledge tools, and "
        "returns evidenced findings for the human Risk Reviewer.", "risk"),
    "claims-review": AgentInfo(
        "claims-review", "Claims Review Agent", "Claims Operations",
        "Prepares preliminary claim reviews (Human Review Required) through the existing Claims Assistant. It does "
        "not take part in the Business-Risk proposal workflow.", "claims"),
}
STEP_AGENT = {"business_analysis": "business-operations", "risk_consultation": "risk-compliance",
              "business_consolidation": "business-operations"}
REVIEW_PAGES = {"risk_review": ("risk", "review"), "business_decision": ("business", "decisions")}
# Where a person acts on a workflow in each state that waits for a person (the portal does the acting).
ACTION_PAGES = {
    "awaiting_risk_review": ("risk", "review"),
    "awaiting_business_decision": ("business", "decisions"),
    "risk_consultation_failed": ("risk", "failed"),  # retry: Risk Reviewer or AI Operator
    "business_analysis_failed": ("business", "decisions"),  # retry: AI Operator; withdraw: submitter
    "business_consolidation_failed": ("business", "decisions"),
    "returned_for_revision": ("business", "decisions"),  # resubmit or withdraw: submitter
}
TEXT_LIMIT = 160


def session_key(agent_id: str | None) -> str | None:
    return f"agent:{agent_id}:main" if agent_id in AGENTS else None


def _short(value: Any, limit: int = TEXT_LIMIT) -> str | None:
    if value is None:
        return None
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _agent_of(actor: str | None) -> str | None:
    if actor and actor.startswith("agent:"):
        agent = actor.split(":", 1)[1]
        return agent if agent in AGENTS else None
    return None


class Links:
    """Portal links, built only from the trusted registry plus a validated workflow ID."""

    def __init__(self, settings: GatewaySettings) -> None:
        self.base = {"business": settings.business_portal_url, "risk": settings.risk_portal_url,
                     "claims": settings.claims_viewer_url}

    def portal(self, portal: str, page: str | None = None, workflow_id: str | None = None) -> str:
        params = []
        if page:
            params.append(f"page={page}")
        if workflow_id:
            if not WORKFLOW_ID_RE.fullmatch(workflow_id):
                raise ValueError(f"refusing to link an unvalidated workflow ID {workflow_id!r}")
            params.append(f"workflow={workflow_id}")
        return self.base[portal] + ("/?" + "&".join(params) if params else "/")

    def workflow(self, workflow_id: str) -> str:
        return self.portal("business", "details", workflow_id)

    def review(self, checkpoint: str, workflow_id: str) -> str:
        portal, page = REVIEW_PAGES[checkpoint]
        return self.portal(portal, page, workflow_id)

    def action(self, state: str, workflow_id: str) -> str | None:
        """The portal page where a person acts on a workflow in ``state``; ``None`` if nobody needs to."""
        target = ACTION_PAGES.get(state)
        return self.portal(target[0], target[1], workflow_id) if target else None


def _message_details(store: SqliteStore, message_id: str) -> Any | None:
    try:
        return store.get_message(message_id)
    except UnknownRecordError:
        return None


def _artifact_details(store: SqliteStore, artifact_id: str) -> Any | None:
    try:
        return store.get_artifact(artifact_id)
    except UnknownRecordError:
        return None


def to_ops_event(event: AuditEvent, store: SqliteStore, links: Links) -> dict[str, Any] | None:
    """One audit event -> one operations event, or ``None`` for internal bookkeeping events."""
    d, t = event.data, event.event_type
    wid = event.workflow_id
    out: dict[str, Any] = {"seq": event.seq, "at": event.occurred_at, "workflowId": wid,
                           "revision": d.get("revision"), "kind": None, "agentId": None, "sessionKey": None,
                           "runId": d.get("run_id"), "phase": None, "summary": "", "data": {}, "links": {}}
    agent = _agent_of(event.actor)

    def done(kind: str, summary: str, *, agent_id: str | None = None, phase: str | None = None,
             data: dict | None = None, links_: dict | None = None) -> dict[str, Any]:
        out.update(kind=kind, summary=summary, agentId=agent_id, sessionKey=session_key(agent_id), phase=phase,
                   data={k: v for k, v in (data or {}).items() if v is not None}, links=links_ or {})
        if wid and "workflow" not in out["links"]:
            out["links"]["workflow"] = links.workflow(wid)
        return out

    if t == "workflow.submitted":
        return done("workflow.submitted", f"{wid} submitted by {event.actor.split(':')[-1]}",
                    data={"title": _short(d.get("title"), 120), "submittedBy": event.actor.split(":")[-1]})
    if t == "workflow.resubmitted":
        return done("workflow.resubmitted", f"{wid} resubmitted as revision {d.get('revision')}")
    if t == "workflow.withdrawn":
        return done("workflow.withdrawn", f"{wid} withdrawn by its submitter", data={"from": d.get("from")})
    if t == "retry.requested":
        return done("workflow.retry_requested", f"{wid}: a human asked to retry {d.get('to')}",
                    data={"from": d.get("from"), "to": d.get("to"), "by": event.actor.split(":")[-1]})
    if t == "state.changed":
        transition = f"{d.get('from')} -> {d.get('to')}" if d.get("from") else f"created in {d.get('to')}"
        return done("workflow.state", f"{wid}: {transition}",
                    data={"from": d.get("from"), "to": d.get("to"), "action": d.get("action"), "by": event.actor})
    if t == "step.started":
        step_agent = STEP_AGENT.get(str(d.get("state")))
        return done("agent.started", f"{AGENTS[step_agent].name if step_agent else 'agent'} started {d.get('state')} "
                    f"(attempt {d.get('attempt')})", agent_id=step_agent, phase="start",
                    data={"step": d.get("state"), "attempt": d.get("attempt")})
    if t == "step.succeeded":
        step_agent = STEP_AGENT.get(str(d.get("state")))
        outcome = d.get("outcome")
        return done("agent.step_completed",
                    f"{d.get('state')} finished: {outcome}" + ("" if outcome == "completed" else " (not successful)"),
                    agent_id=step_agent, phase="end" if outcome == "completed" else "error",
                    data={"step": d.get("state"), "outcome": outcome, "successful": outcome == "completed",
                          "attempt": d.get("attempt")})
    if t in ("step.failed", "step.output_rejected"):
        step_agent = STEP_AGENT.get(str(d.get("state")))
        return done("agent.step_failed", f"{d.get('state')} attempt {d.get('attempt')} failed", agent_id=step_agent,
                    phase="error", data={"step": d.get("state"), "attempt": d.get("attempt"),
                                         "rejectedByChecks": t == "step.output_rejected",
                                         "error": _short(d.get("error"), 240)})
    if t == "step.exhausted":
        step_agent = STEP_AGENT.get(str(d.get("state")))
        return done("agent.step_exhausted", f"{d.get('state')} gave up after {d.get('attempts')} attempt(s)",
                    agent_id=step_agent, phase="error", data={"step": d.get("state"), "attempts": d.get("attempts")})
    if t == "step.abandoned":
        step_agent = STEP_AGENT.get(str(d.get("state")))
        return done("agent.step_interrupted", f"{d.get('state')} attempt {d.get('attempt')} was interrupted",
                    agent_id=step_agent, phase="error", data={"step": d.get("state"), "attempt": d.get("attempt")})
    if t == "agent.llm_call":
        return done("agent.model_call", f"model {d.get('phase')} round {d.get('round')}: {d.get('outcome')}",
                    agent_id=agent, data={"phase": d.get("phase"), "round": d.get("round"),
                                          "durationMs": d.get("duration_ms"), "promptTokens": d.get("prompt_tokens"),
                                          "outputTokens": d.get("output_tokens"),
                                          "toolCallsRequested": d.get("tool_calls_requested"),
                                          "outcome": d.get("outcome")})
    if t == "agent.tool_call":
        target = d.get("citation_id") or d.get("control_id") or d.get("query")
        if agent == "risk-compliance" and target == d.get("query") and target:
            # Model-written search text from the department that reads confidential guidance. It was
            # already filtered when recorded (M3 audit_safe_text, a heuristic); the operations
            # centre does not need it, so it is never published. IDs are not content and stay.
            target = "(query not shown)"
        return done("agent.tool", f"{d.get('tool')} -> {d.get('code')}", agent_id=agent,
                    data={"tool": d.get("tool"), "code": d.get("code"), "ok": d.get("ok"), "target": _short(target, 100),
                          "durationMs": d.get("duration_ms")})
    if t == "agent.input_sanitised":
        return done("agent.input_withheld", "the safety filter withheld instruction-like proposal text",
                    agent_id=agent, data={"location": d.get("location"), "pattern": d.get("pattern")})
    if t == "knowledge.access_denied":
        return done("agent.access_denied", f"document access refused ({d.get('code')})", agent_id=agent,
                    data={"target": _short(d.get("target"), 80), "code": d.get("code")})
    if t == "agent.run":
        outcome = d.get("outcome")
        provenance = {"model": "model", "model_incomplete": "incomplete", "fallback": "fallback",
                      "error": "error"}.get(str(outcome), "unknown")
        label = {"model": "model output", "incomplete": "model output, reported incomplete",
                 "fallback": "DETERMINISTIC FALLBACK (not model output)", "error": "no output (error)"}.get(
            provenance, str(outcome))
        return done("agent.finished", f"{AGENTS[agent].name if agent else 'agent'} finished {d.get('task')}: {label}",
                    agent_id=agent, data={"task": d.get("task"), "outcome": outcome, "provenance": provenance,
                                          "reasonCode": d.get("reason_code"), "model": d.get("model"),
                                          "llmCalls": d.get("llm_calls"), "toolCalls": d.get("tool_calls"),
                                          "draftAttempts": d.get("draft_attempts"),
                                          "llmTimeMs": d.get("llm_time_ms")})
    if t == "consultation.downgraded":
        return done("consultation.downgraded", f"consultation classified {d.get('final_outcome')}, not "
                    f"{d.get('claimed_outcome')}", data={"claimed": d.get("claimed_outcome"),
                                                         "final": d.get("final_outcome")})
    if t == "message.recorded":
        return _message_event(d, store, links, done)
    if t == "artifact.recorded":
        return _artifact_event(d, store, done)
    if t == "approval.recorded":
        checkpoint, decision = d.get("checkpoint"), d.get("decision")
        return done("human.decision", f"human {checkpoint}: {decision} by {event.actor.split(':')[-1]}",
                    data={"checkpoint": checkpoint, "decision": decision, "by": event.actor.split(":")[-1]})
    if t in ("approval.refused", "transition.refused"):
        return done("human.action_refused", f"refused: {d.get('code')}",
                    data={"what": d.get("checkpoint") or d.get("action"), "code": d.get("code"),
                          "by": event.actor.split(":")[-1]})
    if t == "integrity.violation":
        return done("integrity.violation", f"{wid} failed integrity verification",
                    data={"detectedBy": d.get("detected_by")})
    return None  # approval.requested is reported through its approval_request message


def _message_event(d: dict, store: SqliteStore, links: Links, done) -> dict[str, Any] | None:
    kind = d.get("message_type")
    if kind not in ("task_assignment", "consultation_request", "consultation_response", "approval_request",
                    "status_notice"):
        return None  # approval_decision messages are reported as human.decision events
    message = _message_details(store, str(d.get("message_id")))
    if message is None:
        return None
    p, envelope = message.payload, message.envelope
    wid = envelope.workflow_id
    if kind == "task_assignment":
        agent = getattr(envelope.recipient, "agent_id", None)
        name = AGENTS[agent].name if agent in AGENTS else agent
        return done("agent.task_assigned", f"orchestrator assigned {p.task} to {name}",
                    agent_id=agent, data={"task": p.task, "step": p.step_state, "attempt": p.attempt,
                                          "messageId": message.message_id})
    if kind == "consultation_request":
        return done("handoff.consultation_requested", "Business Operations Agent -> Risk & Compliance Agent: "
                    f"mandatory consultation ({len(p.questions)} question(s), {len(p.changes_in_scope)} change(s))",
                    agent_id="business-operations",
                    data={"from": "business-operations", "to": "risk-compliance", "questions": len(p.questions),
                          "changesInScope": list(p.changes_in_scope), "messageId": message.message_id})
    if kind == "consultation_response":
        sender = getattr(envelope.sender, "agent_id", None) or "orchestrator"
        return done("handoff.consultation_returned", f"Risk consultation returned to Business: {p.outcome.upper()}"
                    + ("" if p.outcome == "completed" else " (not successful)"), agent_id="risk-compliance",
                    data={"from": sender, "to": "business-operations", "outcome": p.outcome,
                          "successful": p.outcome == "completed", "assessmentRecorded": p.assessment_ref is not None,
                          "unansweredQuestions": len(p.unanswered_question_ids), "messageId": message.message_id})
    if kind == "approval_request":
        link = links.review(p.checkpoint, wid)
        return done("human.review_requested", f"waiting for a human {p.required_role}: {p.checkpoint}",
                    data={"checkpoint": p.checkpoint, "role": p.required_role,
                          "packageSha256": p.package_ref.sha256[:16], "messageId": message.message_id},
                    links_={"review": link})
    if kind == "status_notice":
        return done("workflow.notice", f"notice: {p.notice}", data={"notice": p.notice, "state": p.state})
    return None


def _artifact_event(d: dict, store: SqliteStore, done) -> dict[str, Any] | None:
    kind = d.get("artifact_kind")
    if kind not in ("business_analysis", "risk_assessment", "consolidated_recommendation"):
        return None
    artifact = _artifact_details(store, str(d.get("artifact_id")))
    if artifact is None:
        return None
    content = artifact.content
    agent = artifact.producer.split(":", 1)[1] if artifact.producer.startswith("agent:") else None
    data: dict[str, Any] = {"artifactKind": kind, "artifactId": artifact.artifact_id, "producedBy": content.produced_by}
    label = "model output" if content.produced_by == "model" else "DETERMINISTIC FALLBACK (not model output)"
    if kind == "risk_assessment":
        severities = Counter(f.severity for f in content.findings)
        data.update(completeness=content.completeness, findings=len(content.findings),
                    bySeverity=dict(severities), highestSeverity=content.highest_severity,
                    noFindingChanges=len(content.no_finding_changes))
        summary = (f"Risk assessment recorded ({label}, {content.completeness}): {len(content.findings)} finding(s), "
                   f"highest {content.highest_severity or 'none'}")
    elif kind == "consolidated_recommendation":
        data["positions"] = dict(Counter(c.position for c in content.change_recommendations))
        summary = f"Consolidated recommendation recorded ({label})"
    else:
        summary = f"Business analysis recorded ({label})"
    return done("output.recorded", summary, agent_id=agent, data=data)


def ops_events(store: SqliteStore, links: Links, *, after: int = 0, limit: int = 100,
               workflow_id: str | None = None) -> tuple[list[dict[str, Any]], int]:
    """Operations events after ``after`` (by audit seq), and the cursor to resume from.

    The cursor advances past bookkeeping events too, so a client never re-reads them.
    """
    cursor = after
    out: list[dict[str, Any]] = []
    while len(out) < limit:
        batch = store.events_after(cursor, limit=limit * 2, workflow_id=workflow_id)
        if not batch:
            break
        for event in batch:
            cursor = event.seq
            mapped = to_ops_event(event, store, links)
            if mapped is not None:
                out.append(mapped)
                if len(out) >= limit:
                    break
    return out, cursor
