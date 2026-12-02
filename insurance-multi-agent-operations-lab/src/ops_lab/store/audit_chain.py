"""Hash-chained audit events.

Each event stores the previous event's hash, and its own hash covers that value plus its
content::

    hash(n) = SHA-256( canonical{ prev_hash: hash(n-1), seq, event_id, workflow_id,
                                  event_type, actor, occurred_at, data_json } )

Editing an event changes its hash. Deleting one breaks the next event's ``prev_hash`` and
leaves a gap in ``seq``. Either is reported by ``verify_events``.

This is tamper-**evidence**, not tamper-proofing. Someone who can rewrite the whole file
could recompute every hash. A production system would anchor the latest hash somewhere
the database writer cannot change. Workflow replay (``ops_lab.workflows.integrity``) adds
a second check: the stored state must be reproducible from the events.
"""

from __future__ import annotations

import json
from collections.abc import Iterable

from ops_lab.canonical import canonical_json, sha256_text
from ops_lab.store.records import AuditEvent, ChainReport

GENESIS_HASH = "0" * 64

EVENT_TYPES = frozenset(
    {
        "workflow.submitted",
        "workflow.resubmitted",
        "workflow.withdrawn",
        "state.changed",
        "step.started",
        "step.succeeded",
        "step.failed",
        "step.output_rejected",
        "step.abandoned",
        "step.exhausted",
        "consultation.downgraded",
        "artifact.recorded",
        "message.recorded",
        "approval.requested",
        "approval.recorded",
        "approval.refused",
        "transition.refused",
        "retry.requested",
        "integrity.violation",
        "knowledge.access_denied",
        "agent.llm_call",
        "agent.tool_call",
        "agent.input_sanitised",
        "agent.run",
    }
)


def event_hash(
    *,
    prev_hash: str,
    seq: int,
    event_id: str,
    workflow_id: str | None,
    event_type: str,
    actor: str,
    occurred_at: str,
    data_json: str,
) -> str:
    material = canonical_json(
        {
            "prev_hash": prev_hash,
            "seq": seq,
            "event_id": event_id,
            "workflow_id": workflow_id,
            "event_type": event_type,
            "actor": actor,
            "occurred_at": occurred_at,
            "data_json": data_json,
        }
    )
    return sha256_text(material)


def verify_events(rows: Iterable[tuple[int, str, str | None, str, str, str, str, str, str]]) -> ChainReport:
    """Verify raw event rows ``(seq, event_id, workflow_id, type, actor, at, data_json, prev, hash)``.

    Rows must be in ascending ``seq`` order and must be the *whole* table: the chain is global.
    """
    expected_prev = GENESIS_HASH
    expected_seq = 1
    checked = 0
    for seq, event_id, workflow_id, event_type, actor, occurred_at, data_json, prev_hash, stored_hash in rows:
        if seq != expected_seq:
            return ChainReport(False, checked, seq, f"sequence gap: expected event {expected_seq}, found {seq}")
        if prev_hash != expected_prev:
            return ChainReport(False, checked, seq, f"event {seq} does not follow event {seq - 1} (chain broken)")
        recomputed = event_hash(
            prev_hash=prev_hash, seq=seq, event_id=event_id, workflow_id=workflow_id,
            event_type=event_type, actor=actor, occurred_at=occurred_at, data_json=data_json,
        )
        if recomputed != stored_hash:
            return ChainReport(False, checked, seq, f"event {seq} content does not match its hash (altered)")
        expected_prev = stored_hash
        expected_seq += 1
        checked += 1
    return ChainReport(True, checked)


def as_event(row: tuple) -> AuditEvent:
    seq, event_id, workflow_id, event_type, actor, occurred_at, data_json, prev_hash, stored_hash = row
    return AuditEvent(
        seq=seq, event_id=event_id, workflow_id=workflow_id, event_type=event_type, actor=actor,
        occurred_at=occurred_at, data=json.loads(data_json), prev_hash=prev_hash, hash=stored_hash,
    )
