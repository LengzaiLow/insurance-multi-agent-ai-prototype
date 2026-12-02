"""The engine's progress observer (M4): told about committed step events, never able to change them."""

from __future__ import annotations

import pytest
from fakes import Crash, ScriptedBusinessAgent, ScriptedRiskAgent

from ops_lab.workflows import PROCESS_CHANGE_DEFINITION, SqliteWorkflowEngine, build_steps, verify_workflow

pytestmark = pytest.mark.integration


def observed_engine(lab, observer):
    return SqliteWorkflowEngine(lab.store, PROCESS_CHANGE_DEFINITION, build_steps(lab.ports, lab.knowledge), lab.staff,
                                max_attempts=lab.max_attempts, observer=observer)


def test_the_observer_sees_each_step_start_and_finish_after_it_is_committed(lab) -> None:
    seen = []

    def observer(event_type, workflow_id, data):
        # Everything reported has already been committed: the event is in the audit log.
        assert event_type in {e.event_type for e in lab.store.list_events(workflow_id)}
        seen.append((event_type, data.get("state"), data.get("to")))

    wid = lab.submit().workflow_id
    assert observed_engine(lab, observer).run_workflow(wid).state == "awaiting_risk_review"
    assert seen == [
        ("step.started", "business_analysis", None), ("step.succeeded", "business_analysis", "risk_consultation"),
        ("step.started", "risk_consultation", None), ("step.succeeded", "risk_consultation", "business_consolidation"),
        ("step.started", "business_consolidation", None),
        ("step.succeeded", "business_consolidation", "awaiting_risk_review"),
    ]


def test_failures_exhaustion_and_recovery_are_reported(make_lab) -> None:
    lab = make_lab(business=ScriptedBusinessAgent(analyses=[RuntimeError("boom")] * 3))
    seen = []
    wid = lab.submit().workflow_id
    observed_engine(lab, lambda t, w, d: seen.append((t, d))).run_workflow(wid)
    failures = [d for t, d in seen if t == "step.failed"]
    assert [d["attempt"] for d in failures] == [1, 2, 3] and all(d["max_attempts"] == 3 for d in failures)
    assert all(d["error"] == "RuntimeError (details withheld from the audit log)" for d in failures)
    assert seen[-1][0] == "step.exhausted" and seen[-1][1]["to"] == "business_analysis_failed"

    lab2 = make_lab(risk=ScriptedRiskAgent([Crash()]))
    wid2 = lab2.submit().workflow_id
    with pytest.raises(Crash):
        lab2.engine.run_workflow(wid2)
    recovered = []
    observed_engine(lab2, lambda t, w, d: recovered.append((t, w, d["state"]))).recover()
    assert recovered == [("step.abandoned", wid2, "risk_consultation")]


def test_an_observer_that_raises_cannot_break_or_change_a_step(lab) -> None:
    def broken(event_type, workflow_id, data):
        raise ValueError("display failed")

    wid = lab.submit().workflow_id
    assert observed_engine(lab, broken).run_workflow(wid).state == "awaiting_risk_review"
    assert [r.status for r in lab.store.list_step_runs(wid)] == ["succeeded"] * 3
    assert verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid).ok


def test_the_observer_gets_a_copy_it_cannot_use_to_alter_records(lab) -> None:
    def vandal(event_type, workflow_id, data):
        data["state"] = "approved_for_planning"
        data.clear()

    wid = lab.submit().workflow_id
    observed_engine(lab, vandal).run_workflow(wid)
    started = [e for e in lab.store.list_events(wid) if e.event_type == "step.started"]
    assert [e.data["state"] for e in started] == ["business_analysis", "risk_consultation", "business_consolidation"]
    assert verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid).ok
