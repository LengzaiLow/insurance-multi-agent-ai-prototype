"""The FMI AI Operations Centre gateway: one Hermes3D Custom Runtime for all three agents.

::

    Hermes3D (:3000) --server-side proxy--> gateway (127.0.0.1:7780)
        GET  /health /state /registry           Custom Runtime contract: three agents
        POST /v1/chat/completions               role=business-operations | risk-compliance:
                                                  deterministic replies from recorded data
                                                role=claims-review: forwarded unchanged to the
                                                  existing Claims Adapter (127.0.0.1:7770)
        GET  /ops/agents /ops/workflows         operations view (protocol fmi-ops/1)
        GET  /ops/events?after=<seq>&wait=<s>   sequenced, replayable event feed

**Business and Risk: read-only by construction.**
- The gateway opens the workflow database read-only: SQLite refuses every write, and the
  store refuses transactions.
- It has no endpoint that submits, runs, retries, decides or withdraws, so viewers cannot
  trigger workflow work. That happens only in the departmental portals and the CLI.

**Claims Review: forwarded.** Claims chat goes unchanged to the existing Claims Adapter, so
``Review CLM-1004`` starts a real claims review there; the adapter allows one at a time.
Claims ``status``, ``activity`` and ``help`` are answered here from ``/activity``, without
starting one.

**Local only.** It binds to 127.0.0.1, rejects any Host header other than its own loopback
name (DNS-rebinding protection), and rejects browser requests from origins not in
``allowed_origins``. Hermes3D calls it server-side, without an Origin header. Bodies are
limited to 64 KB; long polls are bounded in duration and in number.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlsplit

from ops_lab.app import LabApp
from ops_lab.config import Settings
from ops_lab.gateway import chat
from ops_lab.gateway.claims import ClaimsAdapter
from ops_lab.gateway.config import GatewaySettings
from ops_lab.gateway.feed import AGENTS, PROTOCOL, Links, ops_events
from ops_lab.gateway.status import all_agent_statuses
from ops_lab.knowledge import KnowledgeBase
from ops_lab.llm import check_ollama
from ops_lab.store import UnknownRecordError

log = logging.getLogger(__name__)

VERSION = "0.1.0"
MAX_BODY_BYTES = 64_000
# A rejected request's body is read and discarded up to this size before answering. Closing a
# socket with unread data makes Windows send a TCP reset, and the client would see a broken
# connection instead of the error. Larger bodies are not read; that connection is just closed.
DRAIN_LIMIT_BYTES = 1_000_000
SESSION_RE = re.compile(r"^agent:([a-z-]{3,40}):main$")
_MODEL_CACHE_SECONDS = 15.0


class Gateway:
    """Everything the HTTP layer needs. Stateless apart from caches; every request reads fresh data."""

    def __init__(self, settings: Settings, gateway: GatewaySettings, *, claims: ClaimsAdapter | None = None,
                 model_check=check_ollama) -> None:
        self.settings = settings
        self.config = gateway
        self.links = Links(gateway)
        self.claims = claims or ClaimsAdapter(gateway.claims_adapter_url, timeout=gateway.claims_timeout_seconds)
        self._model_check = model_check
        self._model_status: tuple[float, Any] | None = None
        self._knowledge: KnowledgeBase | None = None
        self._long_polls = threading.BoundedSemaphore(gateway.max_long_polls)
        self.started = time.time()

    # ------------------------------------------------------------------ data access (read-only)

    def open_lab(self) -> LabApp | None:
        """A read-only LabApp for one request, or ``None`` if no workflow database exists yet."""
        if self._knowledge is None:
            self._knowledge = KnowledgeBase.from_directory(self.settings.knowledge_dir)
        try:
            return LabApp.open(self.settings, knowledge=self._knowledge, read_only=True)
        except UnknownRecordError:
            return None

    def model_status(self) -> Any:
        now = time.monotonic()
        if self._model_status is None or now - self._model_status[0] > _MODEL_CACHE_SECONDS:
            self._model_status = (now, self._model_check(self.settings))
        return self._model_status[1]

    # ------------------------------------------------------------------ Custom Runtime contract

    def health(self) -> dict[str, Any]:
        status = self.model_status()
        app = self.open_lab()
        try:
            database = "ok" if app is not None else "no workflows yet"
        finally:
            if app is not None:
                app.close()
        claims = self.claims.activity() if self.claims.configured else None
        return {"ok": True, "status": "ok" if status.ready else "degraded", "protocol": PROTOCOL,
                "model": {"name": self.settings.ollama_model, "ready": status.ready, "problem": status.problem},
                "database": database,
                "claimsAdapter": ("not configured" if not self.claims.configured
                                  else "reachable" if claims is not None else "not reachable"),
                "uptimeSeconds": round(time.time() - self.started, 1)}

    def state(self) -> dict[str, Any]:
        model = self.settings.ollama_model
        # Hermes3D turns each key of "active" with a non-empty value into one office agent.
        return {
            "profileName": "fmi-ai-operations-centre",
            "active": {agent_id: model for agent_id in AGENTS},
            "runtime": {"name": "FMI AI Operations Centre", "version": VERSION, "vendor": "local",
                        "status": "ok", "active_model": model,
                        "governance": ("Business and Risk: read-only monitoring. Claims Review chat is forwarded to "
                                       "the Claims Adapter and can start a claims review. Human decisions are "
                                       "made in the department portals.")},
            "agents": [{"id": a.agent_id, "name": a.name, "department": a.department,
                        "responsibilities": a.responsibilities} for a in AGENTS.values()],
            "capabilities": {"protocol": PROTOCOL, "opsEvents": "/ops/events", "opsAgents": "/ops/agents",
                             "readOnly": True},
        }

    def registry(self) -> dict[str, Any]:
        return {"models": {self.settings.ollama_model: {"provider": "ollama", "host": self.settings.ollama_host}}}

    def chat(self, body: dict[str, Any]) -> dict[str, Any]:
        agent_id = resolve_agent(body)
        text = last_user_message(body.get("messages"))
        if agent_id == "claims-review":
            if text.strip().lower() in ("status", "activity", "help"):
                return completion(chat.claims_status_reply(self.claims.activity(), self.claims.configured,
                                                           self.links), self.settings.ollama_model)
            forwarded = self.claims.chat(body)
            if forwarded is not None:
                return forwarded
            return completion(chat.claims_status_reply(None, self.claims.configured, self.links),
                              self.settings.ollama_model)
        if agent_id not in AGENTS:
            return completion("Unknown agent. This runtime serves: " + ", ".join(AGENTS) + ".",
                              self.settings.ollama_model)
        app = self.open_lab()
        try:
            statuses = {s["agentId"]: s for s in all_agent_statuses(app, None, claims_configured=False)}
            return completion(chat.reply(app, agent_id, text, statuses[agent_id], self.links),
                              self.settings.ollama_model)
        finally:
            if app is not None:
                app.close()

    # ------------------------------------------------------------------ operations view

    def ops_agents(self) -> dict[str, Any]:
        app = self.open_lab()
        try:
            claims = self.claims.activity() if self.claims.configured else None
            agents = all_agent_statuses(app, claims, claims_configured=self.claims.configured)
            cursor = app.store.last_event_seq() if app is not None else 0
        finally:
            if app is not None:
                app.close()
        return {"protocol": PROTOCOL, "cursor": cursor, "agents": agents}

    def ops_workflows(self) -> dict[str, Any]:
        from ops_lab.app import queries

        app = self.open_lab()
        if app is None:
            return {"protocol": PROTOCOL, "workflows": []}
        try:
            rows = []
            for s in queries.list_workflows(app):
                action = self.links.action(s.state, s.workflow_id)
                rows.append({"workflowId": s.workflow_id, "revision": s.revision, "state": s.state,
                             "category": s.category, "waitingFor": s.waiting_for, "title": s.title,
                             "submittedBy": s.submitted_by, "updatedAt": s.updated_at,
                             "links": {"workflow": self.links.workflow(s.workflow_id),
                                       **({"action": action} if action else {})}})
            return {"protocol": PROTOCOL, "workflows": rows}
        finally:
            app.close()

    def ops_events(self, *, after: int, limit: int, wait: float, workflow_id: str | None) -> dict[str, Any]:
        limit = max(1, min(limit, self.config.max_events))
        wait = max(0.0, min(wait, self.config.max_wait_seconds))
        if wait > 0 and not self._long_polls.acquire(blocking=False):
            raise TooManyWaiters()
        try:
            deadline = time.monotonic() + wait
            cursor = after
            while True:
                app = self.open_lab()
                try:
                    # Resume from the cursor: bookkeeping events already passed are not rescanned.
                    events, cursor = (ops_events(app.store, self.links, after=cursor, limit=limit, workflow_id=workflow_id)
                                      if app is not None else ([], cursor))
                finally:
                    if app is not None:
                        app.close()
                if events or time.monotonic() >= deadline:
                    return {"protocol": PROTOCOL, "after": after, "cursor": cursor, "events": events}
                time.sleep(0.5)
        finally:
            if wait > 0:
                self._long_polls.release()


class TooManyWaiters(Exception):
    pass


def resolve_agent(body: dict[str, Any]) -> str | None:
    role = body.get("role")
    if isinstance(role, str) and role in AGENTS:
        return role
    for key in ("session_id", "conversation_id"):
        value = body.get(key)
        if isinstance(value, str):
            match = SESSION_RE.fullmatch(value.strip())
            if match and match.group(1) in AGENTS:
                return match.group(1)
    return None


def last_user_message(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    for entry in reversed(messages):
        if isinstance(entry, dict) and entry.get("role") == "user":
            content = entry.get("content")
            if isinstance(content, str):
                return content[:4000]
            if isinstance(content, list):
                return " ".join(p.get("text", "") for p in content if isinstance(p, dict))[:4000]
    return ""


def completion(text: str, model: str) -> dict[str, Any]:
    return {"id": f"chatcmpl-ops-{int(time.time() * 1000)}", "object": "chat.completion", "created": int(time.time()),
            "model": model, "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                         "finish_reason": "stop"}]}


def _int(query: dict[str, list[str]], name: str, default: int) -> int:
    try:
        return int(query.get(name, [str(default)])[0])
    except ValueError:
        raise BadRequest(f"{name} must be an integer") from None


def _float(query: dict[str, list[str]], name: str, default: float) -> float:
    try:
        return float(query.get(name, [str(default)])[0])
    except ValueError:
        raise BadRequest(f"{name} must be a number") from None


class BadRequest(Exception):
    pass


def make_handler(gateway: Gateway) -> type[BaseHTTPRequestHandler]:
    port = gateway.config.port
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    allowed_origins = set(gateway.config.allowed_origins)

    class Handler(BaseHTTPRequestHandler):
        server_version = f"FMIOpsGateway/{VERSION}"
        protocol_version = "HTTP/1.1"
        timeout = 60  # seconds a client may stall while sending a request (long polls do not read the socket)
        _body_consumed = False

        def _discard_body(self) -> None:
            if self._body_consumed or self.command in ("GET", "OPTIONS"):
                return
            self._body_consumed = True
            try:
                remaining = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                return
            if remaining > DRAIN_LIMIT_BYTES:
                return
            while remaining > 0:
                chunk = self.rfile.read(min(65_536, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)

        # -------------------------------------------------------------- guards

        def _guard(self) -> bool:
            host = (self.headers.get("Host") or "").strip().lower()
            if host not in allowed_hosts:
                self._send(HTTPStatus.MISDIRECTED_REQUEST, {"error": "unexpected Host header"})
                return False
            origin = self.headers.get("Origin")
            if origin is not None and origin.rstrip("/") not in allowed_origins:
                self._send(HTTPStatus.FORBIDDEN, {"error": "origin not allowed"})
                return False
            return True

        def do_OPTIONS(self) -> None:  # noqa: N802 - CORS preflight: reads only, from allowed origins
            if not self._guard():
                return
            self.send_response(HTTPStatus.NO_CONTENT)
            self._cors()
            self.send_header("Access-Control-Allow-Methods", "GET")
            self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:  # noqa: N802
            if not self._guard():
                return
            parts = urlsplit(self.path)
            path, query = parts.path.rstrip("/") or "/", parse_qs(parts.query)
            try:
                if path == "/health":
                    self._send(HTTPStatus.OK, gateway.health())
                elif path == "/state":
                    self._send(HTTPStatus.OK, gateway.state())
                elif path == "/registry":
                    self._send(HTTPStatus.OK, gateway.registry())
                elif path == "/ops/agents":
                    self._send(HTTPStatus.OK, gateway.ops_agents())
                elif path == "/ops/workflows":
                    self._send(HTTPStatus.OK, gateway.ops_workflows())
                elif path == "/ops/events":
                    workflow = query.get("workflow", [None])[0]
                    if workflow is not None and not re.fullmatch(r"WF-[0-9]{4,6}", workflow):
                        raise BadRequest("workflow must look like WF-0001")
                    after = _int(query, "after", 0)
                    if after < 0:
                        raise BadRequest("after must be 0 or more")
                    self._send(HTTPStatus.OK, gateway.ops_events(
                        after=after, limit=_int(query, "limit", 100), wait=_float(query, "wait", 0.0),
                        workflow_id=workflow))
                else:
                    self._send(HTTPStatus.NOT_FOUND, {"error": "unknown path"})
            except BadRequest as exc:
                self._send(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            except TooManyWaiters:
                self._send(HTTPStatus.TOO_MANY_REQUESTS, {"error": "too many long polls; retry with wait=0"})
            except Exception as exc:  # noqa: BLE001 - never echo arbitrary exception text
                log.error("GET %s failed (%s)", path, type(exc).__name__)
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"internal error ({type(exc).__name__})"})

        def do_POST(self) -> None:  # noqa: N802
            if not self._guard():
                return
            path = urlsplit(self.path).path.rstrip("/")
            if path != "/v1/chat/completions":
                self._send(HTTPStatus.NOT_FOUND, {"error": "unknown path"})
                return
            if self.headers.get("Origin") is not None:  # chat is for Hermes3D's server-side proxy only
                self._send(HTTPStatus.FORBIDDEN, {"error": "chat is not available to browsers directly"})
                return
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                self._send(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "expected application/json"})
                return
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = -1
            if length <= 0 or length > MAX_BODY_BYTES:
                self._send(HTTPStatus.BAD_REQUEST, {"error": "missing or oversized request body"})
                return
            try:
                self._body_consumed = True
                body = json.loads(self.rfile.read(length))
                if not isinstance(body, dict):
                    raise ValueError("not an object")
            except ValueError:
                self._send(HTTPStatus.BAD_REQUEST, {"error": "invalid JSON body"})
                return
            try:
                self._send(HTTPStatus.OK, gateway.chat(body))
            except Exception as exc:  # noqa: BLE001
                log.error("chat failed (%s)", type(exc).__name__)
                self._send(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": f"internal error ({type(exc).__name__})"})

        def do_PUT(self) -> None:  # noqa: N802
            self._send(HTTPStatus.METHOD_NOT_ALLOWED, {"error": "read-only gateway"})

        do_DELETE = do_PATCH = do_PUT  # noqa: N815

        # -------------------------------------------------------------- output

        def _cors(self) -> None:
            origin = self.headers.get("Origin")
            if origin is not None and origin.rstrip("/") in allowed_origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")

        def _send(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            data = json.dumps(payload, default=str).encode("utf-8")
            if status >= 400 and self.command not in ("GET", "OPTIONS"):
                self._discard_body()
            self.send_response(status)
            if status >= 400 and self.command not in ("GET", "OPTIONS"):
                # Do not reuse the connection after a rejected request: if its body was too large to
                # discard, the unread rest would be parsed as the next request.
                self.close_connection = True
                self.send_header("Connection", "close")
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self._cors()
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, fmt: str, *args: Any) -> None:
            log.debug("%s - %s", self.address_string(), fmt % args)

    return Handler


def make_server(gateway: Gateway) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", gateway.config.port), make_handler(gateway))
    server.daemon_threads = True
    return server
