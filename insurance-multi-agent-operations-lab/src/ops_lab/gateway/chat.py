"""Deterministic chat replies for the Business Operations and Risk & Compliance agents in Hermes3D.

Hermes3D's Custom Runtime talks to agents through chat. For the two workflow agents, chat is a
**read-only window** onto recorded activity:

* every reply is built from the workflow store and the audit log; **no model is called**;
* nothing in chat starts agent work, approves anything or changes a workflow. That happens in
  the department portals (a link is always given);
* text from the records (titles) is Markdown-escaped. Links come only from the trusted registry.

Commands (case-insensitive; anything else gets the status reply):

* ``status`` (the default): what this agent is doing now, and what waits for humans;
* ``workflows``: the workflows that involve this agent;
* ``WF-0001``: one workflow's timeline: hand-offs, agent outcomes, human checkpoints;
* ``help``.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import Any

from ops_lab.app import LabApp, queries
from ops_lab.gateway.feed import AGENTS, STEP_AGENT, Links, ops_events

WORKFLOW_RE = re.compile(r"\bWF-[0-9]{4,6}\b", re.IGNORECASE)
_MD = re.compile(r"([\\`*_\[\]<>|#])")
FOOTER = ("_Read-only monitoring: built from recorded events, no model was run. Decisions are made by people in "
          "the department portals._")
HELP = ("**Commands:** `status`, `workflows`, a workflow ID such as `WF-0001`, or `help`.\n\n"
        "This agent's real work runs in the FMI workflow engine. Submit and review proposals in the portals; "
        "this chat only reports what has been recorded.")


def md(text: Any) -> str:
    """Record text made inert in Hermes3D's Markdown: no links, images, HTML or bare-URL autolinks."""
    escaped = _MD.sub(r"\\\1", " ".join(str(text).split()))
    return escaped.replace("://", r":\/\/").replace("www.", r"www\.")


def _agent_workflows(app: LabApp, agent_id: str) -> list[queries.WorkflowSummary]:
    involved = []
    for summary in queries.list_workflows(app):
        runs = app.store.list_step_runs(summary.workflow_id)
        if any(STEP_AGENT.get(r.state) == agent_id for r in runs) or STEP_AGENT.get(summary.state) == agent_id:
            involved.append(summary)
    return involved


def _status_line(status: dict[str, Any]) -> str:
    s = status["status"]
    if s == "working":
        return (f"**Working** on {status['workflowId']} `{status['step']}` (attempt {status['attempt']}, since "
                f"{status['since'][11:19]} UTC): {status['modelCalls']} model call(s) and {status['toolCalls']} tool "
                "call(s) recorded so far.")
    if s == "waiting":
        if status.get("reason") == "interrupted":
            return (f"**Waiting**: {status['workflowId']} `{status['step']}` was interrupted (no runner is active). "
                    "Starting the runner recovers it.")
        return f"**Waiting** for the runner: {', '.join(status.get('workflowIds', []))}."
    if s == "failed":
        return (f"**Failed**: latest step {status['workflowId']} `{status['step']}` ended "
                f"`{status.get('outcome')}`" + (f" ({status['provenance']})" if status.get("provenance") else "")
                + f". {status['workflowId']} is now `{status.get('workflowState')}`.")
    if s == "completed":
        prov = status.get("provenance")
        note = (" (labelled deterministic fallback, not model output)" if prov == "fallback"
                else " (model output)" if prov == "model" else "")
        now = f" {status['workflowId']} is now `{status['workflowState']}`." if status.get("workflowState") else ""
        return f"**Completed**: latest step {status['workflowId']} `{status['step']}`{note}.{now}"
    return "**Idle**: nothing recorded for this agent yet."


def status_reply(app: LabApp | None, agent_id: str, status: dict[str, Any], links: Links) -> str:
    info = AGENTS[agent_id]
    lines = [f"**{info.name}** ({info.department})", _status_line(status)]
    waiting = []
    if app is not None:
        checkpoint = "risk_review" if agent_id == "risk-compliance" else "business_decision"
        state = "awaiting_risk_review" if agent_id == "risk-compliance" else "awaiting_business_decision"
        waiting = queries.list_workflows(app, states=[state])
    # Where a person must act next on the workflow of the agent's latest step (retry, resubmit, review...).
    action = links.action(status["workflowState"], status["workflowId"]) if status.get("workflowState") else None
    if action and status["workflowId"] not in {w.workflow_id for w in waiting}:
        lines.append(f"[Act on {status['workflowId']} in the portal]({action})")
    if app is not None:
        if waiting:
            role = "Risk Reviewer" if checkpoint == "risk_review" else "Business Approver"
            lines.append(f"**Waiting for a human {role}:**")
            lines += [f"- {w.workflow_id} {md(w.title)}: [Open in the portal]({links.review(checkpoint, w.workflow_id)})"
                      for w in waiting[:5]]
    portal = "risk" if agent_id == "risk-compliance" else "business"
    lines.append(f"[Open the {info.department} portal]({links.portal(portal)})")
    return "\n\n".join(lines + [FOOTER])


def workflows_reply(app: LabApp | None, agent_id: str, links: Links) -> str:
    if app is None:
        return "No workflows yet.\n\n" + FOOTER
    involved = _agent_workflows(app, agent_id)
    if not involved:
        return f"No workflows involve the {AGENTS[agent_id].name} yet.\n\n{FOOTER}"
    rows = [f"- **{w.workflow_id}** rev {w.revision} `{w.state}`: {md(w.title)} ([details]({links.workflow(w.workflow_id)}))"
            for w in involved[-10:]]
    return "\n".join([f"**Workflows involving the {AGENTS[agent_id].name}:**", *rows]) + "\n\n" + FOOTER


def workflow_reply(app: LabApp | None, workflow_id: str, links: Links) -> str:
    workflow = app.store.get_workflow(workflow_id) if app is not None else None
    if workflow is None:
        return f"There is no workflow {md(workflow_id)}.\n\n{HELP}"
    summary = queries.summarise(app, workflow)
    events, _ = ops_events(app.store, links, workflow_id=workflow_id, limit=1000)
    wanted = {"workflow.submitted", "workflow.resubmitted", "agent.started", "agent.finished",
              "handoff.consultation_requested", "handoff.consultation_returned", "human.review_requested",
              "human.decision", "agent.step_failed", "agent.step_exhausted", "agent.step_interrupted",
              "workflow.withdrawn", "workflow.retry_requested", "output.recorded"}
    timeline = [e for e in events if e["kind"] in wanted][-14:]
    header = (f"**{workflow_id}** revision {workflow.revision}: {md(summary.title)}  \n"
              f"State: `{workflow.state}`; waiting for {md(summary.waiting_for)}.")
    lines = ["**Timeline (recorded):**\n" + "\n".join(f"- {e['at'][11:19]} {md(e['summary'])}" for e in timeline)]
    assessments = [e for e in events if e["kind"] == "output.recorded" and e["data"].get("artifactKind") == "risk_assessment"]
    if assessments:
        d = assessments[-1]["data"]
        severities = ", ".join(f"{n} {s}" for s, n in sorted(Counter(d.get("bySeverity", {})).items()))
        made = "model output" if d.get("producedBy") == "model" else "DETERMINISTIC FALLBACK"
        lines.append(f"Latest risk assessment: {d.get('findings')} finding(s) ({severities or 'none'}), completeness "
                     f"`{d.get('completeness')}`, {made}. "
                     "Correctness (control applicability, severity) is for the human Risk Reviewer to judge.")
    review = [e for e in events if e["kind"] == "human.review_requested"]
    if review and workflow.state in ("awaiting_risk_review", "awaiting_business_decision"):
        lines.append(f"[Review it in the portal]({review[-1]['links']['review']})")
    lines.append(f"[Workflow details]({links.workflow(workflow_id)})")
    return "\n\n".join([header, *lines, FOOTER])


def reply(app: LabApp | None, agent_id: str, text: str, status: dict[str, Any], links: Links) -> str:
    command = (text or "").strip().lower()
    match = WORKFLOW_RE.search(text or "")
    if match:
        return workflow_reply(app, match.group(0).upper(), links)
    if command in ("help", "?", "/help"):
        return HELP
    if command in ("workflows", "list", "/workflows"):
        return workflows_reply(app, agent_id, links)
    return status_reply(app, agent_id, status, links)


def claims_status_reply(activity: dict[str, Any] | None, configured: bool, links: Links) -> str:
    if not configured:
        return "The Claims Review Agent is not connected to this gateway (no claims adapter configured)."
    if activity is None:
        return ("The Claims Review Agent's adapter is not reachable. Start it with "
                "`hermes3d-claims-adapter\\start-adapter.ps1` (http://127.0.0.1:7770).")
    state = activity["state"]
    lines = [f"**Claims Review Agent**: `{state}`"
             + (f" ({activity['claimId']})" if activity.get("claimId") else "")]
    if activity.get("startedAt"):
        lines.append(f"Started {activity['startedAt']}" + (f", finished {activity['finishedAt']}"
                                                            if activity.get("finishedAt") else ""))
    if activity.get("modelRounds") or activity.get("toolsUsed"):
        lines.append(f"{activity.get('modelRounds', 0)} model round(s); tools used: "
                     f"{', '.join(activity.get('toolsUsed') or []) or 'none'}")
    for report_id in activity.get("reportIds", [])[:1]:
        lines.append(f"[Open Full Report]({links.base['claims']}/?report={report_id})")
    lines.append("To review a claim, send for example `Review CLM-1004`. The Claims Review Agent works on claims; "
                 "it does not take part in the Business-Risk proposal workflow.")
    return "\n\n".join(lines)
