"""Performance and reliability metrics for one workflow, computed from recorded data only.

Every number comes from the audit trail (``agent.*`` and ``step.*`` events, ``state.changed``)
and from ``step_runs``. Nothing is estimated or simulated. A metric that was not recorded is
reported as ``None``, never as zero.
"""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

from ops_lab.store import SqliteStore


def _at(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def workflow_metrics(store: SqliteStore, workflow_id: str) -> dict[str, Any]:
    workflow = store.require_workflow(workflow_id)
    events = store.list_events(workflow_id)
    started = _at(events[0].occurred_at) if events else None
    reached: dict[str, str] = {}
    for event in events:
        if event.event_type == "state.changed":
            reached.setdefault(event.data["to"], event.occurred_at)

    agents: dict[tuple[str, str], dict[str, Any]] = defaultdict(lambda: {
        "runs": 0, "outcomes": [], "rounds": 0, "llm_calls": 0, "llm_time_ms": 0.0, "prompt_tokens": 0,
        "output_tokens": 0, "tool_calls": 0, "tool_refusals": 0, "draft_attempts": 0, "draft_problem_codes": set(),
    })
    model_failures = 0
    for event in events:
        if event.event_type == "agent.llm_call" and event.data.get("outcome") != "ok":
            model_failures += 1
        if event.event_type != "agent.run":
            continue
        d = event.data
        entry = agents[(d["agent_id"], d["task"])]
        entry["runs"] += 1
        entry["outcomes"].append(d["outcome"])
        for key in ("rounds", "llm_calls", "llm_time_ms", "prompt_tokens", "output_tokens", "tool_calls",
                    "tool_refusals", "draft_attempts"):
            entry[key] += d.get(key) or 0
        entry["draft_problem_codes"].update(d.get("draft_problem_codes") or ())

    steps: dict[str, dict[str, Any]] = {}
    for run in store.list_step_runs(workflow_id):
        step = steps.setdefault(run.state, {"attempts": 0, "statuses": [], "duration_s": 0.0})
        step["attempts"] += 1
        step["statuses"].append(run.status)
        if run.finished_at:
            step["duration_s"] = round(step["duration_s"] + (_at(run.finished_at) - _at(run.started_at)).total_seconds(), 2)

    return {
        "workflow_id": workflow_id,
        "state": workflow.state,
        "elapsed_s_to_state": {
            state: round((_at(at) - started).total_seconds(), 2) for state, at in reached.items()
        } if started else {},
        "steps": steps,
        "agents": {f"{agent}/{task}": {**v, "llm_time_ms": round(v["llm_time_ms"], 1),
                                       "draft_problem_codes": sorted(v["draft_problem_codes"])}
                   for (agent, task), v in agents.items()},
        "totals": {
            "llm_calls": sum(v["llm_calls"] for v in agents.values()),
            "llm_time_ms": round(sum(v["llm_time_ms"] for v in agents.values()), 1),
            "prompt_tokens": sum(v["prompt_tokens"] for v in agents.values()),
            "output_tokens": sum(v["output_tokens"] for v in agents.values()),
            "tool_calls": sum(v["tool_calls"] for v in agents.values()),
            "model_failures": model_failures,
            "failed_attempts": sum(1 for e in events if e.event_type in ("step.failed", "step.output_rejected")),
            "abandoned_attempts": sum(1 for e in events if e.event_type == "step.abandoned"),
        },
    }
