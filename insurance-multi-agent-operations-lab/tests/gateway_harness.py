"""Run the operations gateway (and a fake Claims Adapter) as real HTTP servers for tests."""

from __future__ import annotations

import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import httpx

from ops_lab.config import Settings
from ops_lab.gateway.config import GatewaySettings
from ops_lab.gateway.server import Gateway, make_server
from ops_lab.llm import OllamaStatus

READY = OllamaStatus("http://localhost:11434", "qwen3:8b", reachable=True, model_available=True, server_version="t")


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Served:
    def __init__(self, server: ThreadingHTTPServer) -> None:
        self.server = server
        self.connections: list[socket.socket] = []
        accept = server.process_request

        def track(request, client_address) -> None:
            self.connections.append(request)
            accept(request, client_address)

        server.process_request = track
        server.handle_error = lambda *args: None  # a connection cut by close() is expected
        self.thread = threading.Thread(target=server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        """Stop like a process exit: no new connections, and open keep-alive connections are cut."""
        self.server.shutdown()
        for connection in self.connections:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        self.server.server_close()


class GatewayHarness:
    """The real gateway, served over HTTP on a free local port, reading the given database."""

    def __init__(self, db: Path, *, claims_url: str | None = None, **config: Any) -> None:
        port = config.pop("port", None) or free_port()
        settings = Settings().model_copy(update={"db_path": db})
        self.config = GatewaySettings(port=port, claims_adapter_url=claims_url, **config)
        self.gateway = Gateway(settings, self.config, model_check=lambda _: READY)
        self.served = Served(make_server(self.gateway))
        self.url = self.served.url
        self.http = httpx.Client(base_url=self.url, timeout=30)

    def get(self, path: str, **kw) -> httpx.Response:
        return self.http.get(path, **kw)

    def chat(self, agent_id: str, text: str, **extra) -> httpx.Response:
        """A request shaped exactly like Hermes3D's CustomRuntimeProvider.callChatSend body."""
        session = f"agent:{agent_id}:main"
        body = {"model": "qwen3:8b", "stream": False, "role": agent_id, "lane": agent_id,
                "conversation_id": session, "session_id": session,
                "messages": [{"role": "user", "content": text}], **extra}
        return self.http.post("/v1/chat/completions", json=body)

    def reply(self, agent_id: str, text: str) -> str:
        """The assistant text, extracted the way Hermes3D's resolveAssistantTextFromResponse does."""
        payload = self.chat(agent_id, text).json()
        return payload["choices"][0]["message"]["content"]

    def events(self, after: int = 0, **params) -> dict:
        return self.get("/ops/events", params={"after": after, **params}).json()

    def close(self) -> None:
        self.http.close()
        self.served.close()


class FakeClaimsAdapter:
    """Stands in for hermes3d-claims-adapter: same paths and payload shapes, records what it receives."""

    def __init__(self, activity: dict[str, Any] | None = None, reply: str = "Claims reply") -> None:
        self.activity = activity or {"runId": None, "claimId": None, "state": "idle", "startedAt": None,
                                     "finishedAt": None, "events": []}
        self.reply = reply
        self.received: list[dict] = []
        harness = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/activity":
                    self._send(200, harness.activity)
                else:
                    self._send(404, {"error": "unknown"})

            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                harness.received.append(body)
                self._send(200, {"id": "chatcmpl-x", "object": "chat.completion", "created": 0, "model": "qwen3:8b",
                                 "choices": [{"index": 0, "message": {"role": "assistant", "content": harness.reply},
                                              "finish_reason": "stop"}]})

            def _send(self, status: int, payload: dict) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args) -> None:
                pass

        self.served = Served(ThreadingHTTPServer(("127.0.0.1", free_port()), Handler))
        self.url = self.served.url

    def close(self) -> None:
        self.served.close()


def hermes3d_agents(state: dict) -> list[dict]:
    """Python port of Hermes3D's buildSyntheticAgents (src/lib/runtime/custom/provider.ts).

    Hermes3D is Copyright (c) 2026 Luke The Dev, MIT licence (see THIRD_PARTY_NOTICES.md at the
    repository root). Re-implemented here only to test compatibility with the Hermes3D client.
    """
    active = state.get("active") if isinstance(state.get("active"), dict) else None
    agents = []
    if active:
        for key, value in active.items():
            role = key.strip()
            has_models = (isinstance(value, str) and value.strip()) or (
                isinstance(value, list) and any(isinstance(v, str) and v.strip() for v in value))
            if role and has_models:
                agents.append({"id": role, "name": " ".join(p[:1].upper() + p[1:] for p in role.replace("_", "-")
                                                             .split("-") if p), "role": role})
    return agents
