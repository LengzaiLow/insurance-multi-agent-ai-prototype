"""Workflows survive application restarts: crashes mid-step, crashes mid-commit, pauses at gates."""

from __future__ import annotations

import pytest
from fakes import Crash, ScriptedBusinessAgent, ScriptedRiskAgent

from ops_lab.store import StoreTransaction
from ops_lab.workflows import PROCESS_CHANGE_DEFINITION, WorkflowError, verify_workflow

pytestmark = pytest.mark.integration


def crashing_agents(step: str):
    if step == "business_analysis":
        return dict(business=ScriptedBusinessAgent(analyses=[Crash()]))
    if step == "risk_consultation":
        return dict(risk=ScriptedRiskAgent([Crash()]))
    return dict(business=ScriptedBusinessAgent(consolidations=[Crash()]))


@pytest.mark.parametrize("step", ["business_analysis", "risk_consultation", "business_consolidation"])
def test_crash_during_any_agent_step_resumes_after_restart(make_lab, step) -> None:
    lab = make_lab(**crashing_agents(step))
    wid = lab.submit().workflow_id
    with pytest.raises(Crash):
        lab.engine.run_workflow(wid)
    assert lab.state(wid) == step
    running = lab.store.list_step_runs(wid, status="running")
    assert len(running) == 1 and running[0].state == step

    lab = lab.restart()  # new connection, new engine, fresh agents that behave
    with pytest.raises(WorkflowError, match="call recover"):
        lab.engine.run_workflow(wid)  # refuses to guess while a run is marked running
    recovered = lab.engine.recover()
    assert [r.run_id for r in recovered] == [running[0].run_id]
    assert lab.engine.run_pending()[0].state == "awaiting_risk_review"

    runs = [(r.state, r.attempt, r.status) for r in lab.store.list_step_runs(wid) if r.state == step]
    assert runs == [(step, 1, "abandoned"), (step, 2, "succeeded")]
    assert "step.abandoned" in lab.event_types(wid)
    assert verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid).ok


def test_crash_during_commit_leaves_no_partial_output(make_lab, monkeypatch) -> None:
    lab = make_lab()
    wid = lab.submit().workflow_id
    original = StoreTransaction.insert_message

    def dies_on_consultation_response(self, envelope):
        if envelope.message_type == "consultation_response":
            raise Crash()
        return original(self, envelope)

    monkeypatch.setattr(StoreTransaction, "insert_message", dies_on_consultation_response)
    with pytest.raises(Crash):
        lab.engine.run_workflow(wid)
    monkeypatch.setattr(StoreTransaction, "insert_message", original)

    assert lab.state(wid) == "risk_consultation"
    assert "risk_assessment" not in lab.artifact_kinds(wid)  # inserted, then rolled back
    assert lab.store.list_messages(wid, message_type="consultation_response") == []
    assert lab.store.verify_chain().ok

    lab = lab.restart()
    lab.engine.recover()
    assert lab.engine.run_workflow(wid).state == "awaiting_risk_review"
    assert lab.artifact_kinds(wid).count("risk_assessment") == 1


def test_ordinary_commit_failure_is_a_failed_attempt_not_a_crash(make_lab, monkeypatch) -> None:
    lab = make_lab()
    wid = lab.submit().workflow_id
    original = StoreTransaction.insert_message
    calls = {"n": 0}

    def fails_once(self, envelope):
        if envelope.message_type == "consultation_response" and calls["n"] == 0:
            calls["n"] += 1
            raise OSError("disk full")
        return original(self, envelope)

    monkeypatch.setattr(StoreTransaction, "insert_message", fails_once)
    assert lab.engine.run_workflow(wid).state == "awaiting_risk_review"
    failed = [e for e in lab.store.list_events(wid) if e.event_type == "step.failed"]
    assert failed[0].data["stage"] == "commit" and failed[0].data["error"].startswith("OSError (details withheld")
    assert "disk full" not in failed[0].data["error"]
    assert lab.artifact_kinds(wid).count("risk_assessment") == 1


def test_repeated_crashes_exhaust_the_attempt_budget(make_lab) -> None:
    lab = make_lab(risk=ScriptedRiskAgent([Crash()]))
    wid = lab.submit().workflow_id
    for _ in range(3):
        with pytest.raises(Crash):
            lab.engine.run_workflow(wid)
        lab = lab.restart(risk=ScriptedRiskAgent([Crash()]))
        lab.engine.recover()
    assert lab.engine.run_workflow(wid).state == "risk_consultation_failed"
    assert [r.status for r in lab.store.list_step_runs(wid) if r.state == "risk_consultation"] == ["abandoned"] * 3


def test_restart_while_waiting_for_humans(lab) -> None:
    wid = lab.submit_and_run().workflow_id
    sha_before = lab.package_sha(wid)
    events_before = len(lab.store.list_events())

    lab = lab.restart()
    assert lab.engine.recover() == []
    assert lab.state(wid) == "awaiting_risk_review"
    assert lab.package_sha(wid) == sha_before
    assert len(lab.store.list_events()) == events_before
    lab.risk_decide(wid)

    lab = lab.restart()
    assert lab.state(wid) == "awaiting_business_decision"
    lab.business_decide(wid)

    lab = lab.restart()
    assert lab.state(wid) == "approved_for_planning"
    assert verify_workflow(lab.store, PROCESS_CHANGE_DEFINITION, wid).ok


def test_run_pending_resumes_every_unfinished_workflow(lab) -> None:
    ids = [lab.submit().workflow_id for _ in range(3)]
    lab = lab.restart()
    lab.engine.recover()
    states = {w.workflow_id: w.state for w in lab.engine.run_pending()}
    assert states == {wid: "awaiting_risk_review" for wid in ids}
    assert lab.engine.run_pending() == []  # nothing left for the runner
