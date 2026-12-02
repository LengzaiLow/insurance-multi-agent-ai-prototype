"""The FMI AI Operations Centre gateway, served over real HTTP against a real workflow database.

Workflows are driven by the real engine and services with scripted agents (``tests/fakes.py``).
The gateway only reads what they recorded.
"""

from __future__ import annotations

import json
import threading
import time

import httpx
import pytest
from agent_scripts import analysis_script, risk_draft, risk_script
from fakes import (
    DEFAULT_FINDINGS,
    RISK_OFFICER,
    ScriptedBusinessAgent,
    ScriptedChatClient,
    ScriptedRiskAgent,
    assessment_for,
    incomplete,
    model_json,
    sample_analysis,
)
from gateway_harness import FakeClaimsAdapter, GatewayHarness, hermes3d_agents

from ops_lab.agents.base import AgentLimits
from ops_lab.agents.business import OllamaBusinessAgent
from ops_lab.agents.ports import RiskConsultationCompleted
from ops_lab.agents.risk import OllamaRiskAgent
from ops_lab.app.runner import RunnerLock
from ops_lab.contracts import RiskFinding

pytestmark = pytest.mark.integration

CONFIDENTIAL = "RCS-FRAUD-IND@2026.1#2.2"
SECRET_MARKERS = ("65 or more", "40 to 64", "enhanced desk review", "High weight indicators")


@pytest.fixture
def gateway(db_path, lab):
    harness = GatewayHarness(db_path)
    yield harness
    harness.close()


def kinds(events: list[dict]) -> list[str]:
    return [e["kind"] for e in events]


# ====================================================================== protocol compatibility


def test_the_custom_runtime_contract_gives_hermes3d_three_distinct_agents(gateway) -> None:
    state = gateway.get("/state").json()
    assert [a["id"] for a in hermes3d_agents(state)] == ["business-operations", "risk-compliance", "claims-review"]
    assert state["capabilities"]["protocol"] == "fmi-ops/1" and state["capabilities"]["readOnly"] is True
    health = gateway.get("/health").json()
    assert health["ok"] is True and health["model"]["ready"] is True
    registry = gateway.get("/registry").json()
    assert state["runtime"]["active_model"] in registry["models"]  # Hermes3D's sessions.patch accepts the default model


def test_chat_is_routed_by_the_hermes3d_role_and_session(gateway, lab) -> None:
    lab.submit_and_run()
    business = gateway.reply("business-operations", "status")
    risk = gateway.reply("risk-compliance", "status")
    assert business.startswith("**Business Operations Agent**") and risk.startswith("**Risk & Compliance Agent**")
    by_session = gateway.http.post("/v1/chat/completions", json={
        "session_id": "agent:risk-compliance:main", "messages": [{"role": "user", "content": "status"}]}).json()
    assert by_session["choices"][0]["message"]["content"].startswith("**Risk & Compliance Agent**")
    assert "Unknown agent" in gateway.reply("someone-else", "status")
    assert "no model was run" in business.lower()


def test_requests_are_restricted_to_local_hosts_and_allowed_origins(gateway) -> None:
    assert gateway.get("/state", headers={"Host": "evil.example:7780"}).status_code == 421  # DNS rebinding
    assert gateway.get("/state", headers={"Origin": "http://evil.example"}).status_code == 403
    allowed = gateway.get("/ops/agents", headers={"Origin": "http://localhost:3000"})
    assert allowed.status_code == 200 and allowed.headers["Access-Control-Allow-Origin"] == "http://localhost:3000"
    browser_chat = gateway.http.post("/v1/chat/completions", json={"role": "business-operations", "messages": []},
                                     headers={"Origin": "http://localhost:3000"})
    assert browser_chat.status_code == 403  # chat only through Hermes3D's server-side proxy
    assert gateway.http.post("/v1/chat/completions", content="x", headers={"Content-Type": "text/plain"}).status_code == 415
    assert gateway.http.post("/v1/chat/completions", content=b"{" * 70_000,
                             headers={"Content-Type": "application/json"}).status_code == 400
    assert gateway.http.put("/state").status_code == 405 and gateway.http.delete("/ops/events").status_code == 405
    assert gateway.get("/ops/events", params={"after": "x"}).status_code == 400
    assert gateway.get("/ops/events", params={"workflow": "WF-1; DROP"}).status_code == 400
    assert gateway.get("/nowhere").status_code == 404


def test_rejected_requests_get_their_error_not_a_broken_connection(gateway) -> None:
    # Closing a socket with unread data makes Windows reset the connection, so the client would see
    # "connection aborted" instead of the error. The gateway reads a rejected body before answering.
    cases = [
        (dict(content=b"x" * 5_000, headers={"Content-Type": "text/plain"}), 415),
        (dict(content=b"{" * 70_000, headers={"Content-Type": "application/json"}), 400),
        (dict(json={"role": "business-operations", "messages": [], "pad": "x" * 5_000},
              headers={"Origin": "http://localhost:3000"}), 403),
        (dict(json={"pad": "x" * 5_000}, headers={"Host": "evil.example:7780"}), 421),
    ]
    for _ in range(20):
        for kwargs, status in cases:
            with httpx.Client(base_url=gateway.url, timeout=10) as client:
                assert client.post("/v1/chat/completions", **kwargs).status_code == status
        with httpx.Client(base_url=gateway.url, timeout=10) as client:
            assert client.post("/nowhere", json={"pad": "y" * 5_000}).status_code == 404


# ====================================================================== real events, in order


def test_the_feed_shows_the_real_business_risk_collaboration_in_order(gateway, lab) -> None:
    wid = lab.submit_and_run().workflow_id
    events = gateway.events(workflow=wid)["events"]
    seqs = [e["seq"] for e in events]
    assert seqs == sorted(seqs) and len(set(seqs)) == len(seqs)
    order = [k for k in kinds(events) if k in (
        "workflow.submitted", "agent.started", "handoff.consultation_requested", "handoff.consultation_returned",
        "agent.step_completed", "human.review_requested")]
    assert order == [
        "workflow.submitted",
        "agent.started", "handoff.consultation_requested", "agent.step_completed",  # Business analyses, consults Risk
        "agent.started", "handoff.consultation_returned", "agent.step_completed",  # Risk assesses and returns
        # Business consolidates. The approval request is committed in the same transaction, just
        # before the step's success event.
        "agent.started", "human.review_requested", "agent.step_completed",
    ]
    started = [e for e in events if e["kind"] == "agent.started"]
    assert [e["agentId"] for e in started] == ["business-operations", "risk-compliance", "business-operations"]
    assert all(e["sessionKey"] == f"agent:{e['agentId']}:main" and e["phase"] == "start" and e["runId"] for e in started)
    request = next(e for e in events if e["kind"] == "handoff.consultation_requested")
    assert request["data"]["from"] == "business-operations" and request["data"]["to"] == "risk-compliance"
    assert request["data"]["changesInScope"] == ["CHG-1", "CHG-2", "CHG-3", "CHG-4", "CHG-5"]
    returned = next(e for e in events if e["kind"] == "handoff.consultation_returned")
    assert returned["data"]["outcome"] == "completed" and returned["data"]["successful"] is True
    review = next(e for e in events if e["kind"] == "human.review_requested")
    assert review["data"]["checkpoint"] == "risk_review"
    assert review["links"]["review"].endswith(f"/?page=review&workflow={wid}")
    link = f"[Open in the portal](http://localhost:8511/?page=review&workflow={wid})"
    assert gateway.reply("risk-compliance", "status").count(link) == 1


def test_human_decisions_update_the_view_and_nothing_unapproved_looks_approved(gateway, lab) -> None:
    wid = lab.submit_and_run().workflow_id
    assert not any(e["data"].get("to") == "approved_for_planning" for e in gateway.events()["events"])
    lab.risk_decide(wid, decision="accept_with_conditions", conditions=("Keep identity checks",))
    business = gateway.reply("business-operations", "status")
    assert "Waiting for a human Business Approver" in business and f"?page=decisions&workflow={wid}" in business
    assert business.count(f"?page=decisions&workflow={wid}") == 1  # listed once, not twice
    lab.business_decide(wid, decision="reject", rationale="The benefits do not justify the risk.")
    events = gateway.events(workflow=wid)["events"]
    decisions = [e["data"] for e in events if e["kind"] == "human.decision"]
    assert decisions == [{"checkpoint": "risk_review", "decision": "accept_with_conditions", "by": RISK_OFFICER},
                         {"checkpoint": "business_decision", "decision": "reject", "by": "STF-002"}]
    last_state = [e for e in events if e["kind"] == "workflow.state"][-1]
    assert last_state["data"]["to"] == "rejected" and events[-1]["kind"] == "workflow.notice"
    assert not any(e["data"].get("to") == "approved_for_planning" for e in events)
    assert [w["state"] for w in gateway.get("/ops/workflows").json()["workflows"]] == ["rejected"]
    # An agent's completed step is not the human verdict: the status says where the workflow stands.
    risk = {a["agentId"]: a for a in gateway.get("/ops/agents").json()["agents"]}["risk-compliance"]
    assert risk["status"] == "completed" and risk["workflowState"] == "rejected"
    assert "Act on" not in gateway.reply("risk-compliance", "status")  # a finished workflow needs nobody
    assert f"{wid} is now `rejected`" in gateway.reply("risk-compliance", "status")


# ====================================================================== completion, failure, fallback


def test_an_incomplete_consultation_is_never_shown_as_successful(gateway, make_lab) -> None:
    lab = make_lab(risk=ScriptedRiskAgent([incomplete]))
    wid = lab.submit_and_run().workflow_id
    events = gateway.events(workflow=wid)["events"]
    returned = next(e for e in events if e["kind"] == "handoff.consultation_returned")
    assert returned["data"]["outcome"] == "incomplete" and returned["data"]["successful"] is False
    assert "(not successful)" in returned["summary"]
    risk_step = [e for e in events if e["kind"] == "agent.step_completed" and e["agentId"] == "risk-compliance"][-1]
    assert risk_step["phase"] == "error" and risk_step["data"]["successful"] is False
    assert "human.review_requested" not in kinds(events)
    risk = {a["agentId"]: a for a in gateway.get("/ops/agents").json()["agents"]}["risk-compliance"]
    assert risk["status"] == "failed" and risk["outcome"] == "incomplete"
    assert risk["workflowState"] == "risk_consultation_failed"
    text = gateway.reply("risk-compliance", "status")
    assert "**Failed**" in text and f"[Act on {wid} in the portal](http://localhost:8511/?page=failed&workflow={wid})" in text
    [row] = gateway.get("/ops/workflows").json()["workflows"]
    assert row["links"]["action"] == f"http://localhost:8511/?page=failed&workflow={wid}"


def test_a_returned_proposal_links_its_submitter_to_resubmit_or_withdraw(gateway, lab) -> None:
    wid = lab.submit_and_run().workflow_id
    lab.risk_decide(wid, decision="return_for_revision")
    text = gateway.reply("business-operations", "status")
    assert f"{wid} is now `returned_for_revision`" in text
    assert f"[Act on {wid} in the portal](http://localhost:8510/?page=decisions&workflow={wid})" in text


def test_failed_business_steps_are_reported_as_failures(gateway, make_lab) -> None:
    lab = make_lab(business=ScriptedBusinessAgent(analyses=[RuntimeError("model said SECRET-TEXT")] * 3))
    wid = lab.submit_and_run().workflow_id
    events = gateway.events(workflow=wid)["events"]
    assert kinds(events).count("agent.step_failed") == 3 and "agent.step_exhausted" in kinds(events)
    assert "SECRET-TEXT" not in json.dumps(events)
    business = {a["agentId"]: a for a in gateway.get("/ops/agents").json()["agents"]}["business-operations"]
    assert business["status"] == "failed"


def test_fallbacks_are_labelled_as_fallbacks(gateway, make_lab) -> None:
    client = ScriptedChatClient([*analysis_script(), *risk_script(
        ["Q-1", "Q-2"], {**risk_draft(["Q-1", "Q-2"]), "findings": [{**risk_draft(["Q-1", "Q-2"])["findings"][0],
                                                                      "control_ids": ["CTL-MADEUP-99"]}]},
        extra_drafts=[model_json({**risk_draft(["Q-1", "Q-2"]), "findings": [{**risk_draft(["Q-1", "Q-2"])["findings"][0],
                                                                              "control_ids": ["CTL-MADEUP-99"]}]})] * 2)])
    lab = make_lab(business=OllamaBusinessAgent(client, AgentLimits()), risk=OllamaRiskAgent(client, AgentLimits()))
    wid = lab.submit_and_run().workflow_id
    finished = [e for e in gateway.events(workflow=wid)["events"] if e["kind"] == "agent.finished"]
    assert [(e["agentId"], e["data"]["provenance"]) for e in finished] == [
        ("business-operations", "model"), ("risk-compliance", "fallback")]
    assert "DETERMINISTIC FALLBACK (not model output)" in finished[-1]["summary"]
    recorded = [e for e in gateway.events(workflow=wid)["events"] if e["kind"] == "output.recorded"]
    assert recorded[-1]["data"]["producedBy"] == "deterministic_fallback" and recorded[-1]["data"]["completeness"] == "incomplete"


def test_a_business_fallback_counts_as_completed_but_says_so(gateway, make_lab) -> None:
    lab = make_lab(business=ScriptedBusinessAgent(analyses=[sample_analysis(produced_by="deterministic_fallback")]))
    lab.submit_and_run()
    recorded = [e for e in gateway.events()["events"] if e["kind"] == "output.recorded"]
    assert recorded[0]["data"]["producedBy"] == "deterministic_fallback" and "FALLBACK" in recorded[0]["summary"]


# ====================================================================== agent status: working, waiting, idle


def test_agent_statuses_follow_the_recorded_work(gateway, make_lab, db_path) -> None:
    agents = {a["agentId"]: a for a in gateway.get("/ops/agents").json()["agents"]}
    assert agents["business-operations"]["status"] == "idle"  # nothing recorded yet
    seen = {}

    def risk_agent(request, knowledge):
        # While the Risk Agent works: its step is recorded as running and the runner holds the lock.
        seen["risk"] = {a["agentId"]: a for a in gateway.get("/ops/agents").json()["agents"]}
        return RiskConsultationCompleted(assessment=assessment_for(request))

    lab = make_lab(risk=ScriptedRiskAgent([risk_agent]))
    workflow = lab.submit()
    queued = {a["agentId"]: a for a in gateway.get("/ops/agents").json()["agents"]}
    assert queued["business-operations"]["status"] == "waiting" and queued["business-operations"]["reason"] == "queued"
    with RunnerLock(db_path):
        lab.engine.run_workflow(workflow.workflow_id)
    working = seen["risk"]["risk-compliance"]
    assert working["status"] == "working" and working["workflowId"] == workflow.workflow_id
    assert working["step"] == "risk_consultation" and working["sessionKey"] == "agent:risk-compliance:main"
    assert seen["risk"]["business-operations"]["status"] == "completed"
    done = {a["agentId"]: a for a in gateway.get("/ops/agents").json()["agents"]}
    assert done["risk-compliance"]["status"] == "completed" and done["business-operations"]["status"] == "completed"


# ====================================================================== reconnection and replay


def test_a_cursor_replays_every_later_event_exactly_once(gateway, lab) -> None:
    lab.submit_and_run()
    everything = gateway.events(limit=1000)["events"]
    pages, cursor = [], 0
    while True:
        page = gateway.events(after=cursor, limit=7)
        if not page["events"]:
            break
        pages += page["events"]
        cursor = page["cursor"]
    assert [e["seq"] for e in pages] == [e["seq"] for e in everything]  # no gaps, no duplicates
    again = gateway.events(after=cursor)
    assert again["events"] == [] and again["cursor"] == cursor  # a reconnect with the cursor gets nothing twice
    lab.submit()  # new activity after the cursor
    fresh = gateway.events(after=cursor)["events"]
    assert fresh and all(e["seq"] > cursor for e in fresh)


def test_replay_is_stable_across_gateway_restarts(db_path, lab) -> None:
    lab.submit_and_run()
    first = GatewayHarness(db_path)
    try:
        before = first.events(limit=1000)["events"]
    finally:
        first.close()
    second = GatewayHarness(db_path)
    try:
        assert second.events(limit=1000)["events"] == before
    finally:
        second.close()


def test_a_long_poll_returns_as_soon_as_a_new_event_is_recorded(gateway, lab, db_path) -> None:
    from fakes import STAFF_PATH, sample_proposal

    from ops_lab.contracts import human
    from ops_lab.staff import StaffDirectory
    from ops_lab.store import SqliteStore
    from ops_lab.workflows import PROCESS_CHANGE_DEFINITION, WorkflowService

    def submit_like_another_writer() -> None:  # SQLite connections must stay in the thread that made them
        with SqliteStore(db_path) as store:
            WorkflowService(store, PROCESS_CHANGE_DEFINITION, StaffDirectory.from_json_file(STAFF_PATH)).submit(
                sample_proposal(), actor=human("STF-001"))

    cursor = gateway.events()["cursor"]
    threading.Timer(0.8, submit_like_another_writer).start()
    started = time.monotonic()
    result = gateway.events(after=cursor, wait=10)
    assert result["events"] and 0.5 < time.monotonic() - started < 8
    empty_started = time.monotonic()
    assert gateway.events(after=result["cursor"] + 10_000, wait=1)["events"] == []
    assert time.monotonic() - empty_started < 3


def test_long_polls_are_bounded(db_path, lab) -> None:
    harness = GatewayHarness(db_path, max_long_polls=1, max_wait_seconds=3)
    try:
        blocker = threading.Thread(target=lambda: harness.events(after=10_000, wait=3))
        blocker.start()
        deadline = time.monotonic() + 5
        while harness.gateway._long_polls._value > 0 and time.monotonic() < deadline:  # until the slot is held
            time.sleep(0.02)
        assert harness.get("/ops/events", params={"after": 10_000, "wait": 3}).status_code == 429
        blocker.join()
        assert harness.get("/ops/events", params={"after": 0, "wait": 999}).status_code == 200  # wait is capped
    finally:
        harness.close()


# ====================================================================== confidential information


def test_confidential_text_never_leaves_the_gateway(gateway, make_lab) -> None:
    finding = RiskFinding(**{**DEFAULT_FINDINGS[0].model_dump(), "citations": ("RCS-FRAUD@2026.1#4.2", CONFIDENTIAL)})
    lab = make_lab(risk=ScriptedRiskAgent([lambda request: RiskConsultationCompleted(
        assessment=assessment_for(request, findings=(finding, *DEFAULT_FINDINGS[1:])))]))
    wid = lab.submit_and_run().workflow_id
    everything = json.dumps([gateway.events(limit=1000), gateway.get("/ops/agents").json(),
                             gateway.get("/ops/workflows").json(), gateway.get("/state").json()])
    everything += "".join(gateway.reply(agent, text) for agent in ("business-operations", "risk-compliance")
                          for text in ("status", "workflows", wid))
    for marker in SECRET_MARKERS:
        assert marker not in everything
    assert "Theft claims lodged without a police report number" not in everything  # no finding titles either
    assert "Deferring the police report number" not in everything  # nor descriptions


# ====================================================================== the Claims Review agent


def test_claims_chat_is_forwarded_unchanged_to_the_existing_adapter(db_path, lab) -> None:
    adapter = FakeClaimsAdapter(reply="**CLM-1004 - preliminary review complete**")
    harness = GatewayHarness(db_path, claims_url=adapter.url)
    try:
        sent = harness.chat("claims-review", "Review CLM-1004")
        assert sent.json()["choices"][0]["message"]["content"] == "**CLM-1004 - preliminary review complete**"
        [received] = adapter.received
        assert received["messages"] == [{"role": "user", "content": "Review CLM-1004"}]
        assert received["session_id"] == "agent:claims-review:main" and received["role"] == "claims-review"
    finally:
        harness.close()
        adapter.close()


def test_claims_status_comes_from_the_adapters_real_activity(db_path, lab) -> None:
    adapter = FakeClaimsAdapter(activity={
        "runId": "abc123", "claimId": "CLM-1004", "state": "completed", "startedAt": "2026-11-13T09:00:00+00:00",
        "finishedAt": "2026-11-13T09:00:21+00:00",
        "events": [{"kind": "run.started", "detail": "Review of CLM-1004 started"},
                   {"kind": "llm.response", "detail": "LLM round 1 finished", "tools": ["lookup_policy_clause"]},
                   {"kind": "llm.error", "detail": "LLM round 2 failed: Traceback SECRET-EXCEPTION-TEXT"},
                   {"kind": "report.saved", "detail": "Report RVW-0123456789 saved to RVW-0123456789.json"},
                   {"kind": "run.completed", "detail": "Review completed"}]})
    harness = GatewayHarness(db_path, claims_url=adapter.url)
    try:
        claims = {a["agentId"]: a for a in harness.get("/ops/agents").json()["agents"]}["claims-review"]
        assert claims["status"] == "completed" and claims["claimId"] == "CLM-1004"
        text = harness.reply("claims-review", "status")
        assert "`completed` (CLM-1004)" in text and "lookup_policy_clause" in text
        assert "[Open Full Report](http://localhost:8502/?report=RVW-0123456789)" in text
        assert "SECRET-EXCEPTION-TEXT" not in text and "SECRET-EXCEPTION-TEXT" not in json.dumps(
            harness.get("/ops/agents").json())
        assert adapter.received == []  # a status question never starts a review
        assert "does not take part in the Business-Risk proposal workflow" in text
    finally:
        harness.close()
        adapter.close()


def test_an_unreachable_or_unconfigured_adapter_is_reported_honestly(db_path, lab) -> None:
    down = GatewayHarness(db_path, claims_url="http://127.0.0.1:9")
    off = GatewayHarness(db_path, claims_url=None)
    try:
        assert "not reachable" in down.reply("claims-review", "Review CLM-1004")
        assert {a["agentId"]: a for a in down.get("/ops/agents").json()["agents"]}["claims-review"]["status"] == "unavailable"
        assert down.get("/health").json()["claimsAdapter"] == "not reachable"
        assert "not connected" in off.reply("claims-review", "status")
        assert [a["id"] for a in hermes3d_agents(off.get("/state").json())][-1] == "claims-review"  # identity is stable
    finally:
        down.close()
        off.close()


def test_claims_events_are_not_invented_in_the_workflow_feed(db_path, lab) -> None:
    adapter = FakeClaimsAdapter(activity={"runId": "abc123", "claimId": "CLM-1004", "state": "working",
                                          "startedAt": "2026-11-13T09:00:00+00:00", "finishedAt": None, "events": []})
    harness = GatewayHarness(db_path, claims_url=adapter.url)
    try:
        lab.submit_and_run()
        assert not any(e["agentId"] == "claims-review" for e in harness.events(limit=1000)["events"])
    finally:
        harness.close()
        adapter.close()


# ====================================================================== no duplicate or triggered work


def test_viewers_can_never_trigger_or_duplicate_agent_work(gateway, lab, db_path) -> None:
    workflow = lab.submit()  # queued for the runner, which is not running
    before = (len(lab.store.list_events()), len(lab.store.list_step_runs()), len(lab.store.list_approvals(workflow.workflow_id)))
    attempts = ["run WF-0001", "start", "approve WF-0001", "retry", "accept", "status", "workflows", "WF-0001"]
    codes: list[int] = []

    def viewer() -> None:
        for text in attempts:
            for agent in ("business-operations", "risk-compliance"):
                codes.append(gateway.chat(agent, text).status_code)
            codes.append(gateway.get("/ops/agents").status_code)
            codes.append(gateway.get("/ops/events", params={"after": 0}).status_code)

    threads = [threading.Thread(target=viewer) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes == [200] * (4 * len(attempts) * 4)  # every request answered, none failed
    after = (len(lab.store.list_events()), len(lab.store.list_step_runs()), len(lab.store.list_approvals(workflow.workflow_id)))
    assert after == before and lab.state(workflow.workflow_id) == "business_analysis"


def test_the_gateway_store_refuses_every_write(gateway) -> None:
    from ops_lab.store import ReadOnlyStoreError

    app = gateway.gateway.open_lab()
    try:
        with pytest.raises(ReadOnlyStoreError):
            with app.store.transaction():
                pass
        import sqlite3

        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            app.store._conn.execute("UPDATE workflows SET state = 'approved_for_planning'")
    finally:
        app.close()


def test_the_gateway_works_before_any_workflow_exists(tmp_path) -> None:
    harness = GatewayHarness(tmp_path / "missing" / "opslab.db")
    try:
        assert harness.get("/health").json()["database"] == "no workflows yet"
        assert harness.events()["events"] == []
        assert "Idle" in harness.reply("business-operations", "status")
        assert not (tmp_path / "missing" / "opslab.db").exists()  # the gateway never creates a database
    finally:
        harness.close()


def test_links_never_come_from_records(gateway, make_lab) -> None:
    hostile = {"title": "Click [here](http://evil.example/x) ![img](http://evil.example/p.png)"}
    lab = make_lab()
    from fakes import sample_proposal

    lab.submit_and_run(sample_proposal().model_copy(update=hostile))
    text = gateway.reply("business-operations", "workflows") + gateway.reply("business-operations", "WF-0001")
    assert "](http://evil" not in text and "http://evil" not in text  # no link and no bare-URL autolink
    assert "\\[here\\]" in text  # the reader still sees the text
    assert all(link.startswith(("http://localhost:85", "http://127.0.0.1:85"))
               for link in __import__("re").findall(r"(?<!\\)\]\((http[^)]+)\)", text))  # real (unescaped) links only


def test_the_hermes3d_proxy_timeout_is_respected_for_claims(db_path, lab) -> None:
    harness = GatewayHarness(db_path, claims_url="http://127.0.0.1:9")
    try:
        assert harness.config.claims_timeout_seconds < 300  # Hermes3D's proxy gives up after about 300 s
        assert httpx.get(harness.url + "/health", headers={"Host": f"localhost:{harness.config.port}"}).status_code == 200
    finally:
        harness.close()


# ====================================================================== the reference client (watch)


def test_the_reference_client_survives_a_gateway_restart_without_gaps_or_duplicates(db_path, lab) -> None:
    from ops_lab.gateway.watch import follow

    lab.submit_and_run()
    first = GatewayHarness(db_path)
    port, url = first.config.port, first.url
    total = len(first.events(limit=1000)["events"])
    received, statuses, stop = [], [], threading.Event()
    follower = threading.Thread(target=follow, kwargs=dict(
        base_url=url, wait=1, on_event=received.append, on_status=statuses.append, should_stop=stop.is_set,
        sleep=lambda s: time.sleep(min(s, 0.3))))
    follower.start()
    second = None
    try:
        deadline = time.monotonic() + 15
        while len(received) < total and time.monotonic() < deadline:
            time.sleep(0.1)
        assert len(received) == total
        first.close()  # the gateway goes away...
        time.sleep(1.5)
        lab.submit()  # ...work is recorded while nobody is watching...
        second = GatewayHarness(db_path, port=port)  # ...and a new gateway process comes back
        everything = second.events(limit=1000)["events"]
        deadline = time.monotonic() + 15
        while len(received) < len(everything) and time.monotonic() < deadline:
            time.sleep(0.1)
    finally:
        stop.set()
        follower.join(10)
        if second is not None:
            second.close()
    assert [e["seq"] for e in received] == [e["seq"] for e in everything]  # nothing missed, nothing twice
    assert any(s.startswith("disconnected") for s in statuses)
    assert sum(s.startswith("connected") for s in statuses) == 2
