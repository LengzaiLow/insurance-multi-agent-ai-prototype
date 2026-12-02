"""Read models returned by the store (plain frozen dataclasses)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ops_lab.contracts import ArtifactContent, ArtifactRef, MessageEnvelope


@dataclass(frozen=True)
class WorkflowRecord:
    workflow_id: str
    workflow_type: str
    revision: int
    state: str
    version: int  # optimistic-concurrency counter, +1 on every change
    retry_epoch: int  # +1 when a human asks for a failed step to be retried
    submitted_by: str
    created_at: str
    updated_at: str


@dataclass(frozen=True)
class StoredArtifact:
    artifact_id: str
    workflow_id: str
    revision: int
    artifact_kind: str
    producer: str
    created_at: str
    sha256: str
    content: ArtifactContent

    @property
    def ref(self) -> ArtifactRef:
        return ArtifactRef(artifact_id=self.artifact_id, artifact_kind=self.artifact_kind, sha256=self.sha256)  # type: ignore[arg-type]


@dataclass(frozen=True)
class StoredMessage:
    seq: int
    envelope: MessageEnvelope
    envelope_sha256: str
    payload_sha256: str

    @property
    def message_id(self) -> str:
        return self.envelope.message_id

    @property
    def payload(self) -> Any:
        return self.envelope.payload


@dataclass(frozen=True)
class ApprovalRecord:
    approval_id: str
    workflow_id: str
    revision: int
    checkpoint: str
    decision: str
    decider_id: str
    decider_roles: tuple[str, ...]
    rationale: str
    conditions: tuple[str, ...]
    request_message_id: str
    reviewed_artifact_id: str
    reviewed_artifact_sha256: str
    staff_directory_sha256: str
    decided_at: str


@dataclass(frozen=True)
class AuditEvent:
    seq: int
    event_id: str
    workflow_id: str | None
    event_type: str
    actor: str
    occurred_at: str
    data: dict[str, Any]
    prev_hash: str
    hash: str


@dataclass(frozen=True)
class StepRun:
    run_id: str
    workflow_id: str
    revision: int
    retry_epoch: int
    state: str
    attempt: int
    status: str
    started_at: str
    finished_at: str | None
    error: str | None


@dataclass(frozen=True)
class ChainReport:
    ok: bool
    checked: int
    first_bad_seq: int | None = None
    problem: str | None = None
