"""Hermes3D Custom Runtime adapter for the AI Insurance Claims Assistant (v1).

A small localhost HTTP service that speaks the Hermes3D "custom" runtime contract
(GET /health, GET /state, GET /registry, POST /v1/chat/completions) and forwards claim
review requests to the existing, unmodified ``claims_assistant.review.ReviewService``.

    Hermes3D (browser) -> Hermes3D Next.js proxy /api/runtime/custom
        -> this adapter (127.0.0.1:7770) -> ReviewService -> Ollama qwen3:8b

Run it from a virtual environment where the claims assistant is installed in editable
mode (``pip install -e <claims-assistant-clone>``), e.g. via ``start-adapter.ps1``:

    .venv\\Scripts\\python.exe adapter.py [--port 7770]

Design notes
- Standard library HTTP server only; no new dependencies, no changes to the v1 code.
- Binds to 127.0.0.1 only. No authentication: Hermes3D's custom-runtime proxy does not
  forward a token, and nothing listens on a non-loopback interface.
- Server-to-server only. Its callers are Hermes3D's server-side proxy and the operations lab
  gateway; no browser page needs it. Before any work, every request must carry the Host
  ``127.0.0.1:<port>`` or ``localhost:<port>`` (DNS-rebinding protection), and requests that
  identify themselves as coming from a browser (an ``Origin`` header, or ``Sec-Fetch-Site``
  other than ``none``) are refused. Chat must be ``application/json`` with a well-formed body
  and a ``messages`` list; anything else is rejected before a review can start, so a rejected
  request never runs the model or writes a report. Unexpected errors are logged on the
  console and answered with a generic message, never with exception text.
- The agent never answers free-form questions with the LLM. A message must name a claim
  ID (e.g. "Review CLM-1004"); anything else gets a short usage reply. This keeps every
  answer grounded in the real review pipeline and its guardrails.
- Progress events (LLM rounds, the tools the model actually requested) are captured by
  wrapping the real Ollama client that ReviewService uses - nothing is simulated. They are
  printed to the console and exposed at GET /activity.
- The chat reply is a short summary built deterministically from ClaimReviewReport fields
  (no extra LLM call, no model-written prose), ending with an "Open Full Report" link.
  The exact report JSON is saved to report_snapshots/<report_id>.json and opened read-only
  by report_viewer.py. Links are built only from DEPARTMENT_APPS (trusted, localhost-only
  configuration) plus a validated report ID.
- Reviews run one at a time (a lock), since one local model serves them all.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlencode, urlsplit

from claims_assistant.claims_repository import ClaimNotFoundError, InvalidClaimIdError
from claims_assistant.config import Settings
from claims_assistant.llm.client import OllamaChatClient, check_ollama
from claims_assistant.review import ReviewService

ADAPTER_VERSION = "0.1.0"
AGENT_NAME = "Claims Review Agent"
AGENT_LANE = "claims-review"  # becomes the Hermes3D agent id
AGENT_ROLE = "claims-reviewer"
MAX_BODY_BYTES = 1_000_000
# A rejected request's body is read and discarded, up to this size, before the error is sent: closing a
# socket with unread data makes Windows send a TCP reset, and the client would see a broken connection
# instead of the error. Larger bodies are not read; that connection is just closed.
DRAIN_LIMIT_BYTES = MAX_BODY_BYTES
CONTENT_LENGTH_RE = re.compile(r"[0-9]{1,12}")  # ASCII digits only (str.isdigit accepts other scripts)
CLAIM_ID_RE = re.compile(r"\bCLM-[0-9]{4}\b", re.IGNORECASE)

USAGE_TEXT = (
    f"Hi, I'm the {AGENT_NAME}. I run the AI Insurance Claims Assistant's real preliminary "
    "review pipeline (deterministic validation, policy retrieval, and a local qwen3:8b agent "
    "with tools).\n\n"
    "Ask me to review a claim by its ID, for example:\n\n"
    "- `Review CLM-1004`\n\n"
    "Every report's status is **Human Review Required**: I never approve, reject, determine "
    "liability for, or pay a claim. All claims are fictional sample data."
)

log = logging.getLogger("hermes3d_claims_adapter")

ADAPTER_DIR = Path(__file__).resolve().parent
# Exact JSON of each completed report, named by report ID. Read by report_viewer.py.
SNAPSHOT_DIR = Path(os.environ.get("CLAIMS_REPORT_SNAPSHOT_DIR") or ADAPTER_DIR / "report_snapshots")
REPORT_ID_RE = re.compile(r"^RVW-[0-9A-F]{10}$")
LOCAL_HOSTS = {"localhost", "127.0.0.1"}


# --------------------------------------------------------------------------------------
# Departmental applications (trusted configuration; never taken from model output)
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class DepartmentApp:
    """Where a human employee reviews an agent's detailed output.

    Future agents add an entry here (e.g. "business" -> Business Operations Portal,
    "risk" -> Risk Review Portal, "analytics" -> Analytics Dashboard). Links are built only
    from this configuration plus a validated record ID.
    """

    key: str
    name: str
    base_url: str
    link_label: str
    query_param: str

    def link(self, record_id: str) -> str:
        if not REPORT_ID_RE.fullmatch(record_id):
            raise ValueError(f"refusing to link unvalidated record id {record_id!r}")
        return f"{self.base_url.rstrip('/')}/?{urlencode({self.query_param: record_id})}"


def _local_url(value: str) -> str:
    parts = urlsplit(value)
    if parts.scheme not in ("http", "https") or parts.hostname not in LOCAL_HOSTS:
        raise ValueError(f"department app URL must be http(s) on localhost, got {value!r}")
    return value


DEPARTMENT_APPS: dict[str, DepartmentApp] = {
    "claims": DepartmentApp(
        key="claims",
        name="Claims Review Assistant - report viewer",
        base_url=_local_url(os.environ.get("CLAIMS_REPORT_VIEWER_URL", "http://localhost:8502")),
        link_label="Open Full Report",
        query_param="report",
    ),
}


# --------------------------------------------------------------------------------------
# Real activity tracking
# --------------------------------------------------------------------------------------


@dataclass
class Activity:
    """Live record of the current (or last) review, built from real events only."""

    run_id: str | None = None
    claim_id: str | None = None
    state: str = "idle"  # idle | working | completed | error
    started_at: str | None = None
    finished_at: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "runId": self.run_id,
            "claimId": self.claim_id,
            "state": self.state,
            "startedAt": self.started_at,
            "finishedAt": self.finished_at,
            "events": list(self.events),
        }


class ActivityTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current = Activity()

    def start(self, run_id: str, claim_id: str) -> None:
        with self._lock:
            self._current = Activity(
                run_id=run_id, claim_id=claim_id, state="working", started_at=_now_iso()
            )
        self.event("run.started", f"Review of {claim_id} started")

    def event(self, kind: str, detail: str, **extra: Any) -> None:
        entry = {"at": _now_iso(), "kind": kind, "detail": detail, **extra}
        with self._lock:
            self._current.events.append(entry)
        log.info("[%s] %s", kind, detail)

    def finish(self, state: str, detail: str) -> None:
        self.event("run.completed" if state == "completed" else "run.error", detail)
        with self._lock:
            self._current.state = state
            self._current.finished_at = _now_iso()

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return self._current.to_json()

    @property
    def busy(self) -> bool:
        with self._lock:
            return self._current.state == "working"


class ObservedChatClient:
    """Wraps the real OllamaChatClient and records each real LLM round.

    It does not alter requests or responses; it only observes which tools the model
    asked for and how long each call took.
    """

    def __init__(self, inner: OllamaChatClient, tracker: ActivityTracker) -> None:
        self._inner = inner
        self._tracker = tracker
        self._round = 0
        self.model = inner.model

    def chat(self, messages, *, tools=None, response_format=None):  # noqa: ANN001 - mirrors ChatClient
        self._round += 1
        phase = "drafting report" if response_format is not None else "investigating"
        self._tracker.event("llm.request", f"LLM round {self._round} ({phase}) sent to {self.model}")
        try:
            result = self._inner.chat(messages, tools=tools, response_format=response_format)
        except Exception as exc:
            # /activity is readable by the gateway and Hermes3D: the exception type only, never its text.
            self._tracker.event("llm.error", f"LLM round {self._round} failed ({type(exc).__name__})")
            raise
        requested = [call.name for call in result.tool_calls]
        detail = f"LLM round {self._round} finished in {result.duration_ms / 1000:.1f}s"
        if requested:
            detail += f"; model requested tools: {', '.join(requested)}"
        self._tracker.event("llm.response", detail, tools=requested)
        return result


# --------------------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------------------


class ClaimsRuntime:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.tracker = ActivityTracker()
        self._review_lock = threading.Lock()
        self._started = time.time()

    # ---- metadata surfaces ------------------------------------------------------------

    def health(self) -> dict[str, Any]:
        status = check_ollama(self.settings)
        ready = status.reachable and status.model_available
        return {
            "ok": True,  # the adapter itself is up; Ollama readiness is reported separately
            "status": "ok" if ready else "degraded",
            "ollama": {
                "reachable": status.reachable,
                "model": self.settings.ollama_model,
                "modelAvailable": status.model_available,
                "serverVersion": status.server_version,
            },
            "busy": self.tracker.busy,
            "uptimeSeconds": round(time.time() - self._started, 1),
        }

    def state(self) -> dict[str, Any]:
        # Deliberately no "active" map: Hermes3D would turn each key into a separate agent.
        # "identity" yields exactly one office agent.
        return {
            "profileName": "claims-review",
            "identity": {
                "name": AGENT_NAME,
                "role": AGENT_ROLE,
                "lane": AGENT_LANE,
                "model_id": self.settings.ollama_model,
            },
            "runtime": {
                "name": "AI Insurance Claims Assistant",
                "version": ADAPTER_VERSION,
                "vendor": "local",
                "status": "working" if self.tracker.busy else "idle",
                "active_model": self.settings.ollama_model,
                "governance": "Human Review Required - decision support only",
            },
            "activity": self.tracker.snapshot(),
        }

    def registry(self) -> dict[str, Any]:
        return {
            "models": {
                self.settings.ollama_model: {"provider": "ollama", "host": self.settings.ollama_host}
            }
        }

    # ---- chat ------------------------------------------------------------------------

    def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        text = _last_user_message(body.get("messages"))
        match = CLAIM_ID_RE.search(text or "")
        if not match:
            return _completion(USAGE_TEXT, self.settings.ollama_model)
        claim_id = match.group(0).upper()

        if not self._review_lock.acquire(blocking=False):
            current = self.tracker.snapshot().get("claimId")
            return _completion(
                f"I'm still working on {current}. Please send {claim_id} again when that review "
                "finishes.",
                self.settings.ollama_model,
            )
        try:
            return _completion(self._review(claim_id), self.settings.ollama_model)
        finally:
            self._review_lock.release()

    def _review(self, claim_id: str) -> str:
        run_id = uuid.uuid4().hex[:12]
        self.tracker.start(run_id, claim_id)
        settings = self.settings
        service = ReviewService(
            settings,
            client_factory=lambda: ObservedChatClient(OllamaChatClient(settings), self.tracker),
        )
        started = time.perf_counter()
        try:
            report = service.review(claim_id, mode="llm")
        except (InvalidClaimIdError, ClaimNotFoundError) as exc:
            self.tracker.finish("error", f"{claim_id}: {exc}")
            return f"I couldn't review **{claim_id}**: {exc}"
        except Exception:  # report, never hide, unexpected failures; the details stay in the console log
            log.exception("Review of %s failed (reference %s)", claim_id, run_id)
            self.tracker.finish("error", f"{claim_id}: unexpected error (reference {run_id})")
            return (
                f"The review of **{claim_id}** could not be completed because of an unexpected error "
                f"(reference {run_id}). The details are in the adapter's console log."
            )

        elapsed = time.perf_counter() - started
        snapshot = save_snapshot(report)
        self.tracker.event("report.saved", f"Report {report.report_id} saved to {snapshot.name}")
        for call in report.generation.tool_calls:
            outcome = "ok" if call["ok"] else f"refused ({call['error_kind']})"
            self.tracker.event(
                "tool.executed",
                f"Tool {call['index']}: {call['tool']} {json.dumps(call['arguments'])} -> {outcome}",
                tool=call["tool"],
            )
        self.tracker.finish(
            "completed",
            f"Review of {claim_id} completed in {elapsed:.1f}s ({report.generation.mode}); "
            f"report {report.report_id}, status: {report.status}",
        )
        return build_summary(report, DEPARTMENT_APPS["claims"])


# --------------------------------------------------------------------------------------
# HTTP layer
# --------------------------------------------------------------------------------------


def make_handler(runtime: ClaimsRuntime) -> type[BaseHTTPRequestHandler]:
    """The HTTP surface. Each request passes ``_guard`` before any route does work.

    The rules follow the operations lab gateway, with one difference: the gateway lets
    allowed browser origins read its operations feed, while nothing in a browser needs this
    adapter, so every browser request is refused.
    """

    class Handler(BaseHTTPRequestHandler):
        server_version = f"Hermes3DClaimsAdapter/{ADAPTER_VERSION}"
        timeout = 60  # seconds a client may stall while sending its request; reviews are not affected
        _body_consumed = False

        # ------------------------------------------------------------------ guards

        def _guard(self) -> bool:
            """Refuse DNS rebinding and browser requests. Server-to-server callers pass unchanged."""
            port = self.server.server_address[1]
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                self._send(HTTPStatus.MISDIRECTED_REQUEST, {"error": "unexpected Host header"})
                return False
            fetch_site = (self.headers.get("Sec-Fetch-Site") or "none").strip().lower()
            if self.headers.get("Origin") is not None or fetch_site != "none":
                self._send(HTTPStatus.FORBIDDEN, {"error": "browser requests are not accepted"})
                return False
            return True

        def _read_chat_body(self) -> dict[str, Any] | None:
            """The chat request body, or ``None`` after sending the error. Nothing has run yet."""
            media_type = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
            if media_type != "application/json":
                self._send(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "expected application/json"})
                return None
            length = self._content_length()
            if length is None or length <= 0:
                self._send(HTTPStatus.BAD_REQUEST, {"error": "missing or invalid Content-Length"})
                return None
            if length > MAX_BODY_BYTES:
                self._send(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "request body too large"})
                return None
            self._body_consumed = True
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                self._send(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON body"})
                return None
            if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
                self._send(HTTPStatus.BAD_REQUEST, {"error": "expected a JSON object with a messages list"})
                return None
            return body

        # ------------------------------------------------------------------ methods

        def do_GET(self) -> None:  # noqa: N802
            if not self._guard():
                return
            path = self.path.split("?", 1)[0].rstrip("/") or "/"
            routes = {
                "/health": runtime.health,
                "/state": runtime.state,
                "/registry": runtime.registry,
                "/activity": runtime.tracker.snapshot,
            }
            if path not in routes:
                self._send(HTTPStatus.NOT_FOUND, {"error": "unknown path"})
                return
            try:
                payload = routes[path]()
            except Exception:  # noqa: BLE001 - never echo exception text to a client
                log.exception("GET %s failed", path)
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal error"})
                return
            self._send(HTTPStatus.OK, payload)

        def do_POST(self) -> None:  # noqa: N802
            if not self._guard():
                return
            path = self.path.split("?", 1)[0].rstrip("/")
            if path != "/v1/chat/completions":
                self._send(HTTPStatus.NOT_FOUND, {"error": "unknown path"})
                return
            body = self._read_chat_body()
            if body is None:
                return
            try:
                payload = runtime.chat(body)
            except Exception:  # noqa: BLE001 - never echo exception text to a client
                log.exception("Chat request failed")
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "internal error"})
                return
            self._send(HTTPStatus.OK, payload)

        def _method_not_allowed(self) -> None:
            if self._guard():
                self._send(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "method not allowed"})

        do_PUT = do_DELETE = do_PATCH = do_OPTIONS = do_HEAD = _method_not_allowed  # noqa: N815

        # ------------------------------------------------------------------ output

        def _content_length(self) -> int | None:
            raw = (self.headers.get("Content-Length") or "").strip()
            return int(raw) if CONTENT_LENGTH_RE.fullmatch(raw) else None

        def _discard_body(self) -> None:
            if self._body_consumed:
                return
            self._body_consumed = True
            remaining = self._content_length() or 0
            if remaining > DRAIN_LIMIT_BYTES:
                return
            while remaining > 0:
                chunk = self.rfile.read(min(65_536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)

        def _send(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            data = json.dumps(payload, default=str).encode("utf-8")
            if status >= 400:
                self._discard_body()
                self.close_connection = True
            self.send_response(status)
            if status >= 400:
                self.send_header("Connection", "close")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(data)

        def log_message(self, fmt: str, *args: Any) -> None:
            log.debug("%s - %s", self.address_string(), fmt % args)

    return Handler


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _last_user_message(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    for entry in reversed(messages):
        if isinstance(entry, dict) and entry.get("role") == "user":
            content = entry.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    part.get("text", "") for part in content if isinstance(part, dict)
                )
    return ""


def _completion(text: str, model: str) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:16]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
        ],
    }


def save_snapshot(report: Any) -> Path:
    """Persist the exact report JSON. Its SHA-256 equals the audit log's report_sha256."""
    if not REPORT_ID_RE.fullmatch(report.report_id):
        raise ValueError(f"unexpected report id {report.report_id!r}")
    SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
    data = report.model_dump_json().encode("utf-8")  # same serialisation the audit log hashes
    path = SNAPSHOT_DIR / f"{report.report_id}.json"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    log.info("Saved %s (sha256 %s)", path.name, hashlib.sha256(data).hexdigest()[:12])
    return path


_MD_SPECIAL = re.compile(r"([\\`*_\[\]<>|#])")


def _md(text: str) -> str:
    """Escape Markdown so report text can never form links, images or HTML."""
    return _MD_SPECIAL.sub(r"\\\1", str(text))


def _plural(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


def build_summary(report: Any, app: DepartmentApp) -> str:
    """Compact, deterministic chat summary built only from ClaimReviewReport fields.

    No LLM call and no model-written prose (summary/observations) is included.
    """
    g = report.generation
    missing, invalid = report.missing_information, report.invalid_information
    # Header fields: one per line via Markdown hard breaks ("  \n").
    header = [
        f"**{_md(report.claim_id)} - preliminary review complete**",
        f"**Status:** {_md(report.status)}",
        f"**Data:** {len(missing)} missing, {len(invalid)} invalid field(s) (rule-based)",
    ]
    issues = [*missing, *invalid][:3]
    findings = [f"- {_md(i.label)}: {_md(i.status)} ({_md(i.requirement)})" for i in issues]

    details = []
    cited = sorted({c for o in report.observations for c in o.citations})
    if cited:
        details.append(f"**Clauses cited:** {_md(', '.join(cited[:4]))}")
    elif report.policy_extracts:
        retrieved = [e.citation_id for e in report.policy_extracts][:4]
        details.append(f"**Clauses retrieved:** {_md(', '.join(retrieved))}")
    if report.safety_flags:
        kinds = list(dict.fromkeys(f.kind for f in report.safety_flags))
        extra = f" +{len(kinds) - 3} more" if len(kinds) > 3 else ""
        details.append(f"**Flags:** {_md(', '.join(kinds[:3]))}{extra}")
    if g.fallback_reason:
        details.append("**Note:** rules-only report; AI suggestions were not included.")
    details.append(
        f"**Human action:** claims officer to review the full report"
        f" and {_plural(len(report.follow_up_questions), 'follow-up question')}."
        " No coverage, liability, excess or payment decision has been made."
    )
    mode = "LLM-assisted" if g.mode == "llm_assisted" else "rules only"
    details.append(
        f"**Run:** {_plural(len(g.tool_calls), 'tool call')}, {g.total_time_ms / 1000:.1f} s,"
        f" {_md(g.model or 'no model')} ({mode}), report {_md(report.report_id)}"
    )

    blocks = ["  \n".join(header)]
    if findings:
        blocks.append("**Key findings:**\n" + "\n".join(findings))
    blocks.append("  \n".join(details))
    blocks.append(f"[{app.link_label}]({app.link(report.report_id)})")
    return "\n\n".join(blocks)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=7770)
    parser.add_argument("--verbose", action="store_true", help="also log HTTP requests")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    # Show v1's own tool/agent log lines too (they use INFO).
    logging.getLogger("claims_assistant").setLevel(logging.INFO)

    settings = Settings.from_env()
    runtime = ClaimsRuntime(settings)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(runtime))
    log.info("%s adapter listening on http://127.0.0.1:%d (model %s via %s)",
             AGENT_NAME, args.port, settings.ollama_model, settings.ollama_host)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        log.info("Shutting down")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
