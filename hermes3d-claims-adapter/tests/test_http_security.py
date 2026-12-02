"""Security regression tests for the adapter's HTTP surface, over real HTTP on an ephemeral port.

No test here runs the model. ``ReviewService`` is replaced by a spy that records every review it
is asked to start, and ``check_ollama`` is never reached except where it is replaced, so a request
that gets past the guards is visible to the tests without any inference. Snapshot and audit output
go to temporary folders (``tmp_dirs``), which also show that rejected requests write no record.
"""

from __future__ import annotations

import http.client
import json
import threading
from http.server import ThreadingHTTPServer
from typing import ClassVar

import pytest

from claims_assistant.claims_repository import ClaimNotFoundError
from claims_assistant.config import Settings

import adapter

LEAK_MARKER = r"LEAK-MARKER C:\internal\path detail=abc123"  # internal error text that must never reach a client


class SpyReviewService:
    """Stands in for ReviewService: records each review request and starts nothing."""

    started: ClassVar[list[str]] = []
    fail_with: ClassVar[Exception | None] = None

    def __init__(self, *args, **kwargs) -> None:
        pass

    def review(self, claim_id: str, mode: str = "llm"):
        SpyReviewService.started.append(claim_id)
        if SpyReviewService.fail_with is not None:
            raise SpyReviewService.fail_with
        raise ClaimNotFoundError(f"no claim with ID {claim_id}")


@pytest.fixture()
def spy(monkeypatch):
    SpyReviewService.started = []
    SpyReviewService.fail_with = None
    monkeypatch.setattr(adapter, "ReviewService", SpyReviewService)
    return SpyReviewService


@pytest.fixture()
def served(tmp_dirs, spy):
    runtime = adapter.ClaimsRuntime(Settings.from_env())
    server = ThreadingHTTPServer(("127.0.0.1", 0), adapter.make_handler(runtime))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server.server_address[1], runtime
    server.shutdown()
    server.server_close()


def call(port, method, path, *, host=None, headers=None, body=None):
    """Send one request with exactly the given headers (http.client adds no Host of its own)."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        connection.putrequest(method, path, skip_host=True, skip_accept_encoding=True)
        connection.putheader("Host", f"127.0.0.1:{port}" if host is None else host)
        headers = dict(headers or {})
        data = body.encode("utf-8") if isinstance(body, str) else body
        if data is not None and "Content-Length" not in headers:
            headers["Content-Length"] = str(len(data))
        for name, value in headers.items():
            connection.putheader(name, value)
        connection.endheaders(data)
        response = connection.getresponse()
        raw = response.read()
        return response.status, dict(response.getheaders()), (json.loads(raw) if raw else None)
    finally:
        connection.close()


def chat_body(text="Review CLM-1004"):
    return json.dumps({"model": "qwen3:8b", "messages": [{"role": "user", "content": text}]})


JSON = {"Content-Type": "application/json"}


def assert_nothing_ran(spy, tmp_dirs):
    snapshots, audit = tmp_dirs
    assert spy.started == []
    for folder in (snapshots, audit):
        assert not folder.exists() or not any(folder.iterdir())


# ---------------------------------------------------------------------------------- Host (DNS rebinding)


@pytest.mark.parametrize("host", ["attacker.example:{port}", "127.0.0.1.attacker.example:{port}", "127.0.0.1:1",
                                  "localhost", "127.0.0.1", "", "0.0.0.0:{port}", "[::1]:{port}"])
@pytest.mark.parametrize("method", ["GET", "POST"])
def test_disallowed_host_headers_are_refused_before_any_work(served, spy, tmp_dirs, host, method):
    port, _ = served
    path, body, headers = ("/activity", None, None) if method == "GET" else ("/v1/chat/completions", chat_body(), JSON)
    status, response_headers, payload = call(port, method, path, host=host.format(port=port), headers=headers,
                                             body=body)
    assert status == 421
    assert payload == {"error": "unexpected Host header"}
    assert "Access-Control-Allow-Origin" not in response_headers
    assert_nothing_ran(spy, tmp_dirs)


# ---------------------------------------------------------------------------------- browser requests


@pytest.mark.parametrize("headers", [
    {"Origin": "http://attacker.example"},
    {"Origin": "null"},
    {"Origin": "http://localhost:3000"},  # even Hermes3D's own page: only its server-side proxy may call
    {"Sec-Fetch-Site": "cross-site"},     # a browser subresource request that carries no Origin
    {"Sec-Fetch-Site": "same-site"},
    {"Sec-Fetch-Site": "same-origin"},
])
@pytest.mark.parametrize("path", ["/state", "/activity", "/registry", "/health"])
def test_browser_requests_cannot_read_the_get_endpoints(served, spy, tmp_dirs, headers, path):
    port, _ = served
    status, response_headers, payload = call(port, "GET", path, headers=headers)
    assert status == 403
    assert payload == {"error": "browser requests are not accepted"}
    assert "Access-Control-Allow-Origin" not in response_headers
    assert_nothing_ran(spy, tmp_dirs)


@pytest.mark.parametrize("content_type", ["text/plain", "application/json"])
def test_a_cross_site_post_cannot_start_a_review(served, spy, tmp_dirs, content_type):
    port, _ = served
    # text/plain is a CORS "simple" request that a browser sends without a preflight.
    status, _, payload = call(port, "POST", "/v1/chat/completions", body=chat_body(),
                              headers={"Content-Type": content_type, "Origin": "http://attacker.example"})
    assert status == 403 and payload == {"error": "browser requests are not accepted"}
    assert_nothing_ran(spy, tmp_dirs)


# ---------------------------------------------------------------------------------- content type and body


@pytest.mark.parametrize("content_type", [None, "text/plain", "application/x-www-form-urlencoded",
                                          "multipart/form-data; boundary=x", "text/plain; x=application/json",
                                          "application/jsonp", "application/json-seq"])
def test_unsupported_content_types_are_refused(served, spy, tmp_dirs, content_type):
    port, _ = served
    headers = {} if content_type is None else {"Content-Type": content_type}
    status, _, payload = call(port, "POST", "/v1/chat/completions", headers=headers, body=chat_body())
    assert status == 415 and payload == {"error": "expected application/json"}
    assert_nothing_ran(spy, tmp_dirs)


@pytest.mark.parametrize(("body", "length", "expected"), [
    ("{not json", None, (400, "invalid JSON body")),
    (b"\xff\xfe\x00{", None, (400, "invalid JSON body")),
    ("[1, 2]", None, (400, "expected a JSON object with a messages list")),
    ('{"messages": "Review CLM-1004"}', None, (400, "expected a JSON object with a messages list")),
    ('{"prompt": "Review CLM-1004"}', None, (400, "expected a JSON object with a messages list")),
    ("", None, (400, "missing or invalid Content-Length")),
    (chat_body(), "abc", (400, "missing or invalid Content-Length")),
    (chat_body(), "-5", (400, "missing or invalid Content-Length")),
    (chat_body(), "\u00b2", (400, "missing or invalid Content-Length")),  # a digit to str.isdigit, not to int()
    ("{}", str(adapter.MAX_BODY_BYTES + 1), (413, "request body too large")),
])
def test_malformed_requests_are_refused_before_a_review(served, spy, tmp_dirs, body, length, expected):
    port, _ = served
    headers = dict(JSON)
    if length is not None:
        # The declared length cannot be drained, so send headers only: unread bytes at close would make
        # Windows reset the connection, which would test the socket rather than the adapter.
        headers["Content-Length"] = length
        body = None
    status, _, payload = call(port, "POST", "/v1/chat/completions", headers=headers, body=body)
    assert (status, payload["error"]) == expected
    assert_nothing_ran(spy, tmp_dirs)


def test_a_body_without_content_length_is_refused(served, spy, tmp_dirs):
    port, _ = served
    status, _, payload = call(port, "POST", "/v1/chat/completions", headers=JSON)
    assert status == 400 and payload["error"] == "missing or invalid Content-Length"
    assert_nothing_ran(spy, tmp_dirs)


@pytest.mark.parametrize("method", ["PUT", "DELETE", "PATCH", "OPTIONS"])
def test_other_methods_are_not_allowed(served, spy, tmp_dirs, method):
    port, _ = served
    status, response_headers, payload = call(port, method, "/v1/chat/completions", headers=JSON, body=chat_body())
    assert status == 405 and payload == {"error": "method not allowed"}
    assert "Access-Control-Allow-Origin" not in response_headers
    assert_nothing_ran(spy, tmp_dirs)


def test_unknown_paths_are_not_echoed(served):
    port, _ = served
    for method, body in (("GET", None), ("POST", chat_body())):
        status, _, payload = call(port, method, "/%3Cscript%3Ealert(1)", headers=JSON, body=body)
        assert status == 404 and payload == {"error": "unknown path"}


# ---------------------------------------------------------------------------------- legitimate requests


@pytest.mark.parametrize("host", ["127.0.0.1:{port}", "localhost:{port}", "LOCALHOST:{port}"])
def test_local_server_to_server_requests_are_served(served, spy, host):
    port, _ = served
    host = host.format(port=port)
    for path in ("/state", "/registry", "/activity"):
        status, headers, _ = call(port, "GET", path, host=host)
        assert status == 200, path
        assert headers["X-Content-Type-Options"] == "nosniff"
        assert "Access-Control-Allow-Origin" not in headers
    # The shapes Hermes3D's proxy (Node fetch) and the operations gateway (httpx) send.
    for headers in ({"Content-Type": "application/json", "Accept": "application/json"},
                    {"Content-Type": "application/json; charset=utf-8", "Sec-Fetch-Mode": "cors"},
                    {"Content-Type": "Application/JSON"}):
        status, _, payload = call(port, "POST", "/v1/chat/completions", host=host, headers=headers,
                                  body=chat_body("hello"))
        assert status == 200
        assert "Review CLM-1004" in payload["choices"][0]["message"]["content"]
    assert spy.started == []


def test_a_user_opening_a_status_url_in_the_browser_is_served(served):
    # A typed URL is a top-level navigation: no Origin, and Sec-Fetch-Site "none".
    port, _ = served
    status, _, payload = call(port, "GET", "/state", headers={"Sec-Fetch-Site": "none", "Sec-Fetch-Mode": "navigate"})
    assert status == 200 and payload["identity"]["name"] == "Claims Review Agent"


def test_an_accepted_review_request_reaches_the_review_service(served, spy):
    # Positive control for the "nothing ran" assertions above: the same body, sent correctly, does start one.
    port, _ = served
    status, _, payload = call(port, "POST", "/v1/chat/completions", headers=JSON, body=chat_body("Review CLM-1004"))
    assert status == 200
    assert spy.started == ["CLM-1004"]
    assert "no claim with ID CLM-1004" in payload["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------------- unexpected exceptions


def test_an_unexpected_review_error_is_reported_generically(served, spy):
    port, _ = served
    spy.fail_with = RuntimeError(LEAK_MARKER)
    status, _, payload = call(port, "POST", "/v1/chat/completions", headers=JSON, body=chat_body("Review CLM-1004"))
    reply = payload["choices"][0]["message"]["content"]
    assert status == 200
    assert "could not be completed because of an unexpected error" in reply
    assert "LEAK-MARKER" not in reply and "RuntimeError" not in reply and "detail=abc123" not in reply
    activity = json.dumps(call(port, "GET", "/activity")[2])
    assert "LEAK-MARKER" not in activity and "detail=abc123" not in activity
    assert '"state": "error"' in activity


def test_an_unexpected_chat_error_is_a_generic_500(served, monkeypatch):
    port, runtime = served

    def broken(_body):
        raise ValueError(LEAK_MARKER)

    monkeypatch.setattr(runtime, "chat", broken)
    status, _, payload = call(port, "POST", "/v1/chat/completions", headers=JSON, body=chat_body())
    assert status == 500 and payload == {"error": "internal error"}


def test_an_unexpected_health_error_is_a_generic_500(served, monkeypatch):
    port, _ = served

    def broken(_settings):
        raise OSError(LEAK_MARKER)

    monkeypatch.setattr(adapter, "check_ollama", broken)
    status, _, payload = call(port, "GET", "/health")
    assert status == 500 and payload == {"error": "internal error"}


def test_llm_errors_in_the_activity_feed_name_the_type_only():
    tracker = adapter.ActivityTracker()

    class Failing:
        model = "qwen3:8b"

        def chat(self, *args, **kwargs):
            raise ConnectionError(LEAK_MARKER)

    with pytest.raises(ConnectionError):
        adapter.ObservedChatClient(Failing(), tracker).chat([])
    details = [event["detail"] for event in tracker.snapshot()["events"]]
    assert details[-1] == "LLM round 1 failed (ConnectionError)"
    assert all("LEAK-MARKER" not in detail for detail in details)
