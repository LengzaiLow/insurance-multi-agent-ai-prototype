"""Follow the operations feed in a terminal:  python -m ops_lab.gateway.watch [--after SEQ]

This is the reference client for protocol ``fmi-ops/1``, and the behaviour proposed for
Hermes3D's custom provider (docs/gateway.md):

* it long-polls ``GET /ops/events?after=<cursor>&wait=<s>`` and keeps the returned ``cursor``;
* after a dropped connection or a gateway restart it reconnects with exponential backoff and
  resumes from the same cursor. Nothing is missed, because the feed is the persisted audit log;
* it never delivers an event twice: sequence numbers only increase, and an event at or below
  the cursor is dropped;
* it only reads. It sends nothing that could start work.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Callable
from typing import Any

import httpx

from ops_lab.gateway.feed import PROTOCOL


class ProtocolMismatch(Exception):
    pass


def follow(base_url: str, *, after: int = 0, wait: float = 20.0, client: Any | None = None,
           on_event: Callable[[dict], None], on_status: Callable[[str], None] = lambda _: None,
           should_stop: Callable[[], bool] = lambda: False, sleep: Callable[[float], None] = time.sleep,
           max_backoff: float = 30.0, workflow: str | None = None) -> int:
    """Deliver every event after ``after`` exactly once, in order, until ``should_stop()``. Returns the cursor."""
    http = client or httpx.Client(timeout=wait + 15)
    cursor, backoff, connected = after, 1.0, None
    params: dict[str, Any] = {"wait": wait}
    if workflow:
        params["workflow"] = workflow
    while not should_stop():
        try:
            response = http.get(f"{base_url.rstrip('/')}/ops/events", params={**params, "after": cursor})
            if response.status_code == 429:  # the gateway's long-poll limit; back off, don't hammer
                on_status("gateway busy (too many long polls); retrying")
                sleep(backoff)
                backoff = min(backoff * 2, max_backoff)
                continue
            response.raise_for_status()
            payload = response.json()
            if payload.get("protocol") != PROTOCOL:
                raise ProtocolMismatch(f"expected {PROTOCOL}, got {payload.get('protocol')!r}")
        except (httpx.HTTPError, ValueError) as exc:
            if connected is not False:
                on_status(f"disconnected ({type(exc).__name__}); reconnecting from seq {cursor}")
            connected = False
            sleep(backoff)
            backoff = min(backoff * 2, max_backoff)
            continue
        if connected is not True:
            on_status(f"connected; following from seq {cursor}")
        connected, backoff = True, 1.0
        for event in payload.get("events", []):
            seq = event.get("seq")
            if isinstance(seq, int) and seq > cursor:
                on_event(event)
                cursor = seq
        if isinstance(payload.get("cursor"), int):
            cursor = max(cursor, payload["cursor"])
    return cursor


def format_event(event: dict) -> str:
    who = event.get("agentId") or ("human" if str(event.get("kind", "")).startswith("human.") else "workflow")
    return f"{event['seq']:>6}  {event['at'][11:19]}Z  {event.get('workflowId') or '-':<8} {who:<20} {event['summary']}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ops_lab.gateway.watch", description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:7780")
    parser.add_argument("--after", type=int, default=0, help="resume after this sequence number (default 0: all)")
    parser.add_argument("--workflow", default=None, help="only this workflow, e.g. WF-0001")
    args = parser.parse_args(argv)

    def show(text: str) -> None:
        print(text.encode("ascii", "replace").decode("ascii"), flush=True)

    try:
        follow(args.url, after=args.after, workflow=args.workflow, on_event=lambda e: show(format_event(e)),
               on_status=lambda s: show(f"--- {s}"))
    except KeyboardInterrupt:
        pass
    except ProtocolMismatch as exc:
        show(f"--- stopped: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
