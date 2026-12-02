"""Unit tests for the M6 operations gateway's building blocks."""

from __future__ import annotations

import re
import sqlite3

import pytest
from pydantic import ValidationError

from ops_lab.config import PROJECT_ROOT
from ops_lab.gateway.chat import md
from ops_lab.gateway.claims import sanitise_activity
from ops_lab.gateway.config import GatewaySettings
from ops_lab.gateway.feed import AGENTS, Links, session_key
from ops_lab.gateway.server import completion, last_user_message, resolve_agent
from ops_lab.store import ReadOnlyStoreError, SqliteStore, UnknownRecordError

GATEWAY = PROJECT_ROOT / "src" / "ops_lab" / "gateway"


# ---------------------------------------------------------------------- configuration


@pytest.mark.parametrize("field", ["claims_adapter_url", "business_portal_url", "risk_portal_url",
                                   "claims_viewer_url"])
@pytest.mark.parametrize("url", ["http://example.com:8510", "ftp://localhost:8510", "http://10.0.0.5:8510",
                                 "javascript:alert(1)"])
def test_every_linked_or_called_url_must_be_local(field, url) -> None:
    with pytest.raises(ValidationError):
        GatewaySettings(**{field: url})


def test_settings_come_from_the_environment() -> None:
    config = GatewaySettings.from_env({"OPSLAB_GATEWAY_PORT": "7790", "OPSLAB_CLAIMS_ADAPTER_URL": "off",
                                       "OPSLAB_RISK_PORTAL_URL": "http://127.0.0.1:9511/"})
    assert config.port == 7790 and config.claims_adapter_url is None
    assert config.risk_portal_url == "http://127.0.0.1:9511"
    assert GatewaySettings().port == 7780 and GatewaySettings().claims_adapter_url == "http://127.0.0.1:7770"


# ---------------------------------------------------------------------- identities and routing


def test_three_distinct_agents_with_hermes3d_session_keys() -> None:
    assert list(AGENTS) == ["business-operations", "risk-compliance", "claims-review"]
    assert session_key("risk-compliance") == "agent:risk-compliance:main" and session_key("nobody") is None
    assert "does not take part in the Business-Risk proposal workflow" in AGENTS["claims-review"].responsibilities


@pytest.mark.parametrize("body, agent", [
    ({"role": "risk-compliance"}, "risk-compliance"),
    ({"session_id": "agent:claims-review:main"}, "claims-review"),
    ({"conversation_id": "agent:business-operations:main"}, "business-operations"),
    ({"role": "admin", "session_id": "agent:admin:main"}, None),
    ({"session_id": "agent:risk-compliance:other"}, None),
    ({}, None),
])
def test_chat_requests_are_routed_by_role_then_session(body, agent) -> None:
    assert resolve_agent(body) == agent


def test_the_last_user_message_is_used_and_bounded() -> None:
    messages = [{"role": "user", "content": "first"}, {"role": "assistant", "content": "x"},
                {"role": "user", "content": [{"type": "text", "text": "WF-0001"}]}]
    assert last_user_message(messages) == "WF-0001"
    assert len(last_user_message([{"role": "user", "content": "x" * 10_000}])) == 4000
    assert last_user_message("nonsense") == ""
    assert completion("hi", "qwen3:8b")["choices"][0]["message"] == {"role": "assistant", "content": "hi"}


# ---------------------------------------------------------------------- links and escaping


def test_portal_links_use_the_registry_and_a_validated_workflow_id() -> None:
    links = Links(GatewaySettings())
    assert links.review("risk_review", "WF-0001") == "http://localhost:8511/?page=review&workflow=WF-0001"
    assert links.review("business_decision", "WF-0002") == "http://localhost:8510/?page=decisions&workflow=WF-0002"
    assert links.workflow("WF-0003") == "http://localhost:8510/?page=details&workflow=WF-0003"
    with pytest.raises(Exception):  # noqa: B017 - never link an unvalidated ID
        links.workflow("WF-1&page=evil")


@pytest.mark.parametrize("state, link", [
    ("awaiting_risk_review", "http://localhost:8511/?page=review&workflow=WF-0001"),
    ("awaiting_business_decision", "http://localhost:8510/?page=decisions&workflow=WF-0001"),
    ("risk_consultation_failed", "http://localhost:8511/?page=failed&workflow=WF-0001"),
    ("business_analysis_failed", "http://localhost:8510/?page=decisions&workflow=WF-0001"),
    ("returned_for_revision", "http://localhost:8510/?page=decisions&workflow=WF-0001"),
    ("business_analysis", None), ("approved_for_planning", None), ("rejected", None), ("withdrawn", None),
])
def test_waiting_workflows_link_to_the_page_where_a_person_acts(state, link) -> None:
    assert Links(GatewaySettings()).action(state, "WF-0001") == link


@pytest.mark.parametrize("raw", ["[x](http://evil.example)", "![i](https://evil.example/p.png)",
                                 "see http://evil.example now", "www.evil.example", "<b>bold</b>", "a | b", "`code`"])
def test_record_text_cannot_form_links_html_or_autolinks(raw) -> None:
    escaped = md(raw)
    assert "](" not in escaped.replace("\\]", "") and "://" not in escaped and "www." not in escaped
    assert not re.search(r"(?<!\\)[<>`|]", escaped)


# ---------------------------------------------------------------------- the claims adapter's activity


def test_claims_activity_is_reduced_to_safe_fields() -> None:
    raw = {"runId": "0123abcd", "claimId": "CLM-1004", "state": "error", "startedAt": "t1", "finishedAt": "t2",
           "events": [{"kind": "llm.response", "detail": "x", "tools": ["lookup_policy_clause", "rm -rf /"]},
                      {"kind": "run.error", "detail": "unexpected Traceback (SECRET) RVW-0123456789"},
                      {"kind": "made.up", "detail": "ignored"}]}
    safe = sanitise_activity(raw)
    assert safe == {"state": "error", "claimId": "CLM-1004", "runId": "0123abcd", "startedAt": "t1", "finishedAt": "t2",
                    "modelRounds": 1, "toolsUsed": ["lookup_policy_clause"], "reportIds": ["RVW-0123456789"]}
    assert "SECRET" not in str(safe)
    hostile = sanitise_activity({"state": "approved", "claimId": "CLM-1004; DROP", "runId": "../../x", "events": "x"})
    assert hostile["state"] == "idle" and hostile["claimId"] is None and hostile["runId"] is None
    assert sanitise_activity("not a dict") is None


# ---------------------------------------------------------------------- the read-only store


def test_a_read_only_store_never_creates_writes_or_migrates(tmp_path) -> None:
    missing = tmp_path / "none.db"
    with pytest.raises(UnknownRecordError):
        SqliteStore(missing, read_only=True)
    assert not missing.exists()
    db = tmp_path / "lab.db"
    SqliteStore(db).close()  # an ordinary store creates and migrates it
    with SqliteStore(db, read_only=True) as store:
        assert store.read_only and store.list_workflows() == []
        with pytest.raises(ReadOnlyStoreError):
            with store.transaction():
                pass
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            store._conn.execute("INSERT INTO workflows (workflow_id) VALUES ('WF-9999')")


def test_events_after_a_cursor(tmp_path) -> None:
    db = tmp_path / "lab.db"
    with SqliteStore(db) as store:
        for i in range(5):
            with store.transaction() as tx:
                tx.append_event("integrity.violation", workflow_id=None, actor="system:orchestrator", data={"i": i})
        assert [e.seq for e in store.events_after(2)] == [3, 4, 5]
        assert [e.seq for e in store.events_after(0, limit=2)] == [1, 2]
        assert store.last_event_seq() == 5 and store.events_after(5) == []


# ---------------------------------------------------------------------- structure


FORBIDDEN_IN_GATEWAY = ("transaction(", "insert_", "update_workflow", "append_event", "finish_step_run",
                        "apply_transition", "sqlite3", ".execute(", "SqliteStore(", "start_background_run",
                        "run_once(", "run_workflow(", "run_pending(", ".recover(", ".decide(", ".submit(",
                        ".resubmit(", ".withdraw(", ".retry(", "from ops_lab.app import actions",
                        "from ops_lab.app.actions", "subprocess")


@pytest.mark.parametrize("path", sorted(GATEWAY.glob("*.py")), ids=lambda p: p.name)
def test_the_gateway_has_no_write_or_action_path(path) -> None:
    source = path.read_text(encoding="utf-8")
    for token in FORBIDDEN_IN_GATEWAY:
        assert token not in source, f"{path.name} uses {token!r}"
    for call in re.findall(r"LabApp\.open\([^)]*\)", source, flags=re.DOTALL):
        assert "read_only=True" in call, f"{path.name}: {call}"


# ---------------------------------------------------------------------- risk agent search text


def _tool_event(actor: str, **data):
    from ops_lab.store.records import AuditEvent

    return AuditEvent(seq=7, event_id="EVT-1", workflow_id="WF-0001", event_type="agent.tool_call", actor=actor,
                      occurred_at="2026-11-13T09:00:00Z", data={"tool": "search_knowledge", "code": "ok", "ok": True,
                                                                **data}, prev_hash="0" * 64, hash="1" * 64)


def test_risk_agent_search_text_is_never_published_but_ids_are() -> None:
    from ops_lab.gateway.feed import to_ops_event

    links = Links(GatewaySettings())
    risk_query = to_ops_event(_tool_event("agent:risk-compliance", query="fraud score of 65 or more"), None, links)
    assert risk_query["data"]["target"] == "(query not shown)" and "65" not in str(risk_query)
    risk_citation = to_ops_event(_tool_event("agent:risk-compliance", citation_id="RCS-FRAUD@2026.1#4.2"), None, links)
    assert risk_citation["data"]["target"] == "RCS-FRAUD@2026.1#4.2"
    business_query = to_ops_event(_tool_event("agent:business-operations", query="form abandonment"), None, links)
    assert business_query["data"]["target"] == "form abandonment"  # Business cannot read confidential Risk text
