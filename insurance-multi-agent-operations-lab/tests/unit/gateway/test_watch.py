"""The reference feed client: cursor handling, deduplication, backoff and protocol checks."""

from __future__ import annotations

import httpx
import pytest

from ops_lab.gateway.watch import ProtocolMismatch, follow, format_event


def event(seq: int) -> dict:
    return {"seq": seq, "at": "2026-11-13T09:00:00+00:00", "workflowId": "WF-0001", "agentId": None,
            "kind": "workflow.state", "summary": f"event {seq}"}


class FakeClient:
    """Plays back scripted gateway responses (or connection errors) and records each request's cursor."""

    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.cursors: list[int] = []

    def get(self, url: str, params: dict) -> httpx.Response:
        self.cursors.append(params["after"])
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        status, payload = step
        return httpx.Response(status, json=payload, request=httpx.Request("GET", url))


def run(script: list) -> tuple[list[int], list[str], FakeClient, list[float]]:
    client, seen, statuses, sleeps = FakeClient(script), [], [], []
    follow("http://127.0.0.1:7780", client=client, on_event=lambda e: seen.append(e["seq"]),
           on_status=statuses.append, should_stop=lambda: not client.script, sleep=sleeps.append)
    return seen, statuses, client, sleeps


def page(events: list[int], cursor: int) -> tuple[int, dict]:
    return 200, {"protocol": "fmi-ops/1", "cursor": cursor, "events": [event(s) for s in events]}


def test_events_are_delivered_once_in_order_and_the_cursor_carries_over() -> None:
    seen, _, client, _ = run([page([1, 2, 3], 3), page([2, 3, 4], 6), page([], 6)])
    assert seen == [1, 2, 3, 4]  # a replayed 2 and 3 are dropped
    assert client.cursors == [0, 3, 6]  # the cursor also moves past events the client never saw (bookkeeping)


def test_reconnects_with_backoff_and_resumes_from_the_cursor() -> None:
    boom = httpx.ConnectError("refused")
    seen, statuses, client, sleeps = run([page([1, 2], 2), boom, boom, boom, page([3], 3)])
    assert seen == [1, 2, 3] and client.cursors == [0, 2, 2, 2, 2]
    assert sleeps == [1.0, 2.0, 4.0]  # exponential backoff
    assert [s.split(";")[0].split(" (")[0] for s in statuses] == ["connected", "disconnected", "connected"]


def test_the_long_poll_limit_backs_off_instead_of_hammering() -> None:
    seen, statuses, _, sleeps = run([(429, {"error": "too many"}), (429, {"error": "too many"}), page([1], 1)])
    assert seen == [1] and sleeps == [1.0, 2.0] and "busy" in statuses[0]


def test_a_different_protocol_stops_the_client() -> None:
    with pytest.raises(ProtocolMismatch):
        run([(200, {"protocol": "other/2", "cursor": 0, "events": []}), page([], 0)])


def test_events_format_as_one_terminal_line() -> None:
    line = format_event({**event(42), "agentId": "risk-compliance"})
    assert line.split() == ["42", "09:00:00Z", "WF-0001", "risk-compliance", "event", "42"]
