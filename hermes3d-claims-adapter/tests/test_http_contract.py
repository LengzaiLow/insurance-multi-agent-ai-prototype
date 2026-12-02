"""The Hermes3D Custom Runtime contract, exercised over real HTTP on an ephemeral port.

No test here triggers an LLM review: /health is not called (it probes Ollama), and the
chat cases either contain no claim ID or name an unknown claim, which fails before any
model call.
"""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from claims_assistant.config import Settings

import adapter


@pytest.fixture()
def base_url(tmp_dirs):
    server = ThreadingHTTPServer(("127.0.0.1", 0), adapter.make_handler(adapter.ClaimsRuntime(Settings.from_env())))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def _get(url):
    with urllib.request.urlopen(url, timeout=10) as response:
        return json.loads(response.read())


def _chat(base_url, text):
    body = json.dumps({"messages": [{"role": "user", "content": text}]}).encode()
    request = urllib.request.Request(
        f"{base_url}/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())["choices"][0]["message"]["content"]


def test_state_exposes_exactly_one_office_agent(base_url):
    state = _get(f"{base_url}/state")
    assert state["identity"]["name"] == "Claims Review Agent"
    assert state["identity"]["lane"] == "claims-review"
    assert "active" not in state  # an "active" map would make Hermes3D create one agent per key


def test_registry_lists_the_configured_model(base_url):
    assert list(_get(f"{base_url}/registry")["models"]) == [Settings.from_env().ollama_model]


def test_chat_without_claim_id_returns_usage(base_url):
    assert "Review CLM-1004" in _chat(base_url, "hello")


def test_unknown_claim_is_reported_without_a_review(base_url, tmp_dirs):
    snapshots, _ = tmp_dirs
    assert "no claim with ID CLM-9999" in _chat(base_url, "Review CLM-9999")
    assert not snapshots.exists() or not any(snapshots.iterdir())


def test_unknown_path_is_404(base_url):
    with pytest.raises(urllib.error.HTTPError) as excinfo:
        urllib.request.urlopen(f"{base_url}/nope", timeout=10)
    assert excinfo.value.code == 404
