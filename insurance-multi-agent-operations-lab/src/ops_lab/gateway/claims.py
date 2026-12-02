"""The Claims Review agent, through the existing Hermes3D Claims Adapter, which is left unchanged.

The gateway does not review claims and contains no claims logic. It:

* forwards Claims Review chat requests to the adapter's ``POST /v1/chat/completions``, body
  unchanged, and returns the adapter's reply unchanged (the adapter runs the real
  ``ReviewService`` and allows one review at a time);
* reads the adapter's ``GET /activity`` for the operations view, and reduces it to state,
  claim ID, timestamps, event kinds, tool names and validated report IDs. The adapter's free-text
  event details are not passed on, because they can contain exception text.
"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx

REPORT_ID_RE = re.compile(r"\bRVW-[0-9A-F]{10}\b")
CLAIM_ID_RE = re.compile(r"^CLM-[0-9]{4}$")
# The adapter's ActivityTracker event kinds (hermes3d-claims-adapter/adapter.py).
KNOWN_KINDS = frozenset({"run.started", "llm.request", "llm.response", "llm.error", "tool.executed",
                         "report.saved", "run.completed", "run.error"})


class ClaimsAdapter:
    def __init__(self, base_url: str | None, *, timeout: float = 290.0, client: Any | None = None) -> None:
        self.base_url = base_url
        self.timeout = timeout
        self._client = client or httpx

    @property
    def configured(self) -> bool:
        return self.base_url is not None

    def activity(self) -> dict[str, Any] | None:
        """The adapter's current or last review, sanitised; ``None`` if it cannot be reached."""
        if not self.base_url:
            return None
        try:
            response = self._client.get(f"{self.base_url}/activity", timeout=3.0)
            response.raise_for_status()
            raw = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        return sanitise_activity(raw)

    def chat(self, body: dict[str, Any]) -> dict[str, Any] | None:
        """Forward a chat request unchanged; ``None`` if the adapter cannot be reached or fails."""
        if not self.base_url:
            return None
        try:
            response = self._client.post(f"{self.base_url}/v1/chat/completions", content=json.dumps(body),
                                         headers={"Content-Type": "application/json"}, timeout=self.timeout)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError):
            return None
        return payload if isinstance(payload, dict) else None


def sanitise_activity(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    claim_id = raw.get("claimId")
    events = raw.get("events") if isinstance(raw.get("events"), list) else []
    kinds, tools, reports = [], [], []
    for event in events[-200:]:
        if not isinstance(event, dict):
            continue
        kind = event.get("kind") or event.get("type")
        if kind in KNOWN_KINDS:
            kinds.append(kind)
        for tool in event.get("tools") or ([event.get("tool")] if event.get("tool") else []):
            if isinstance(tool, str) and re.fullmatch(r"[a-z_]{1,40}", tool):
                tools.append(tool)
        detail = event.get("detail") if isinstance(event.get("detail"), str) else ""
        reports += REPORT_ID_RE.findall(detail)
    state = raw.get("state") if raw.get("state") in ("idle", "working", "completed", "error") else "idle"
    return {
        "state": state,
        "claimId": claim_id if isinstance(claim_id, str) and CLAIM_ID_RE.fullmatch(claim_id) else None,
        "runId": raw.get("runId") if isinstance(raw.get("runId"), str) and re.fullmatch(r"[0-9a-f]{1,32}",
                                                                                            raw.get("runId")) else None,
        "startedAt": raw.get("startedAt") if isinstance(raw.get("startedAt"), str) else None,
        "finishedAt": raw.get("finishedAt") if isinstance(raw.get("finishedAt"), str) else None,
        "modelRounds": kinds.count("llm.response") + kinds.count("llm.error"),
        "toolsUsed": sorted(set(tools)),
        "reportIds": list(dict.fromkeys(reports)),
    }
