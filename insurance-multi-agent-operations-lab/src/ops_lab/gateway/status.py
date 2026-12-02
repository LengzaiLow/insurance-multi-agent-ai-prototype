"""Agent status, derived only from what was recorded (and, for claims, what the adapter reports).

Business Operations and Risk & Compliance:

=============  ==================================================================================
``working``    one of the agent's steps is recorded as running AND a runner holds the lock
``waiting``    work is assigned but not being done: a workflow waits in the agent's step for the
               runner (``queued``), or its step was interrupted (``interrupted``)
``failed``     the agent's latest step attempt failed, was exhausted, or ended in an incomplete or
               failed consultation. An incomplete consultation is never shown as success
``completed``  the agent's latest step completed. ``provenance`` says whether that output was
               written by the model or is a labelled deterministic fallback
``idle``       nothing recorded for this agent yet
=============  ==================================================================================

Claims Review: the existing adapter's ``/activity`` state (``working``, ``completed``, ``error``
mapped to ``failed``, ``idle``), or ``unavailable`` if the adapter cannot be reached. The
adapter keeps only its current or last review in memory, so there is no history to replay.
"""

from __future__ import annotations

from typing import Any

from ops_lab.app import LabApp, runner
from ops_lab.gateway.feed import AGENTS, STEP_AGENT, session_key

AGENT_STEPS = {agent: tuple(s for s, a in STEP_AGENT.items() if a == agent) for agent in set(STEP_AGENT.values())}


def _last(events: list, predicate) -> Any | None:
    for event in reversed(events):
        if predicate(event):
            return event
    return None


def workflow_agent_status(app: LabApp, agent_id: str, *, runner_active: bool) -> dict[str, Any]:
    steps = AGENT_STEPS[agent_id]
    info = AGENTS[agent_id]
    base = {"agentId": agent_id, "name": info.name, "department": info.department, "sessionKey": session_key(agent_id),
            "responsibilities": info.responsibilities}
    running = [r for r in app.store.list_step_runs(status="running") if r.state in steps]
    if running:
        run = running[-1]
        events = [e for e in app.store.list_events(run.workflow_id) if e.data.get("run_id") == run.run_id]
        tools = sum(e.event_type == "agent.tool_call" for e in events)
        calls = sum(e.event_type == "agent.llm_call" for e in events)
        if runner_active:
            return {**base, "status": "working", "workflowId": run.workflow_id, "revision": run.revision,
                    "step": run.state, "attempt": run.attempt, "since": run.started_at, "runId": run.run_id,
                    "modelCalls": calls, "toolCalls": tools}
        return {**base, "status": "waiting", "reason": "interrupted", "workflowId": run.workflow_id, "step": run.state,
                "attempt": run.attempt, "since": run.started_at,
                "detail": "the step's process stopped; the next runner start recovers it (one attempt is used)"}
    queued = [w for w in app.store.list_workflows(states=steps)]
    if queued:
        return {**base, "status": "waiting", "reason": "queued", "workflowIds": [w.workflow_id for w in queued],
                "detail": "assigned work is waiting for the runner"}
    finished = [r for r in app.store.list_step_runs() if r.state in steps and r.status != "running"]
    if not finished:
        return {**base, "status": "idle"}
    last = finished[-1]
    events = app.store.list_events(last.workflow_id)
    run_event = _last(events, lambda e: e.event_type == "agent.run" and e.data.get("run_id") == last.run_id)
    provenance = None
    if run_event is not None:
        provenance = {"model": "model", "model_incomplete": "incomplete", "fallback": "fallback",
                      "error": "error"}.get(run_event.data.get("outcome"), "unknown")
    workflow = app.store.get_workflow(last.workflow_id)
    # The agent's own step outcome is not the human verdict: say where the workflow stands now.
    common = {"workflowId": last.workflow_id, "revision": last.revision, "step": last.state, "attempt": last.attempt,
              "at": last.finished_at, "provenance": provenance,
              "workflowState": workflow.state if workflow is not None else None}
    if last.status in ("failed", "abandoned"):
        return {**base, "status": "failed", "outcome": last.status, **common}
    succeeded = _last(events, lambda e: e.event_type == "step.succeeded" and e.data.get("run_id") == last.run_id)
    outcome = succeeded.data.get("outcome") if succeeded else None
    if outcome != "completed":  # an incomplete or failed consultation is a failure, never a success
        return {**base, "status": "failed", "outcome": outcome, **common}
    return {**base, "status": "completed", "outcome": outcome, **common}


def claims_agent_status(activity: dict[str, Any] | None, *, configured: bool) -> dict[str, Any]:
    info = AGENTS["claims-review"]
    base = {"agentId": info.agent_id, "name": info.name, "department": info.department,
            "sessionKey": session_key(info.agent_id), "responsibilities": info.responsibilities,
            "source": "claims adapter /activity (in memory: current or last review only)"}
    if not configured:
        return {**base, "status": "unavailable", "detail": "no claims adapter is configured for this gateway"}
    if activity is None:
        return {**base, "status": "unavailable", "detail": "the claims adapter is not reachable"}
    state = activity.get("state")
    status = {"working": "working", "completed": "completed", "error": "failed", "idle": "idle"}.get(state, "idle")
    return {**base, "status": status, "claimId": activity.get("claimId"), "since": activity.get("startedAt"),
            "at": activity.get("finishedAt")}


def all_agent_statuses(app: LabApp | None, claims_activity: dict | None, *, claims_configured: bool) -> list[dict]:
    statuses = []
    runner_active = bool(app and runner.runner_busy(app.settings.db_path))
    for agent_id in ("business-operations", "risk-compliance"):
        if app is None:
            info = AGENTS[agent_id]
            statuses.append({"agentId": agent_id, "name": info.name, "department": info.department,
                             "sessionKey": session_key(agent_id), "status": "idle",
                             "detail": "no workflow database yet"})
        else:
            statuses.append(workflow_agent_status(app, agent_id, runner_active=runner_active))
    statuses.append(claims_agent_status(claims_activity, configured=claims_configured))
    return statuses
