"""SQLite system of record: workflows, artifacts, messages, approvals, step runs, events.

Transactions are explicit::

    with store.transaction() as tx:
        tx.insert_artifact(...)
        tx.update_workflow(...)
        tx.append_event(...)

``BEGIN IMMEDIATE`` takes the write lock at the start, so the transaction is serialised
with any other writer, and the audit chain's "previous hash" cannot race. Everything
inside commits together or not at all. That is what makes a crashed step leave no partial
output behind.

Reads verify integrity. An artifact or message whose stored text no longer matches its
stored SHA-256 raises ``TamperedRecordError`` instead of being returned.

One ``SqliteStore`` owns one connection and is not thread-safe. Each process or thread
opens its own store on the same file. SQLite's locking (WAL mode) handles the rest.
"""

from __future__ import annotations

import json
import logging
import sqlite3
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ops_lab.canonical import canonical_json, content_sha256, sha256_text
from ops_lab.contracts import (
    ARTIFACT_ADAPTER,
    MessageEnvelope,
    check_artifact_producer,
    principal_key,
)
from ops_lab.errors import ControlledError
from ops_lab.ids import format_workflow_id, iso, new_id, utc_now
from ops_lab.store.audit_chain import EVENT_TYPES, GENESIS_HASH, as_event, event_hash, verify_events
from ops_lab.store.records import (
    ApprovalRecord,
    AuditEvent,
    ChainReport,
    StepRun,
    StoredArtifact,
    StoredMessage,
    WorkflowRecord,
)
from ops_lab.store.schema import SCHEMA_V1, SCHEMA_VERSION

logger = logging.getLogger(__name__)

Clock = Callable[[], datetime]


class StoreError(ControlledError):
    """Base class for store problems."""


class UnknownWorkflowError(StoreError, LookupError):
    pass


class UnknownRecordError(StoreError, LookupError):
    pass


class StaleWorkflowError(StoreError):
    """The workflow changed since it was read (optimistic concurrency check failed)."""


class ConstraintViolation(StoreError):
    """A database constraint or governance trigger refused the write."""


class TamperedRecordError(StoreError):
    """Stored content no longer matches its stored hash, or no longer parses."""


_EVENT_COLUMNS = "seq, event_id, workflow_id, event_type, actor, occurred_at, data_json, prev_hash, hash"


class ReadOnlyStoreError(StoreError):
    """A write was attempted on a store opened read-only."""


class SqliteStore:
    def __init__(self, path: Path | str, *, clock: Clock = utc_now, read_only: bool = False) -> None:
        """Open the store. ``read_only=True`` (M6, used by the operations gateway) means:

        * the file must already exist (``mode=rw``: never created) and have the current schema;
        * SQLite itself refuses every write (``PRAGMA query_only``);
        * ``transaction()`` raises ``ReadOnlyStoreError`` before touching the database.
        """
        self.path = str(path)
        self.read_only = read_only
        self.clock = clock
        if read_only:
            if self.path == ":memory:" or not Path(self.path).is_file():
                raise UnknownRecordError(f"no workflow database at {self.path}")
            uri = Path(self.path).resolve().as_uri() + "?mode=rw"
            self._conn = sqlite3.connect(uri, uri=True, isolation_level=None)
            self._conn.execute("PRAGMA busy_timeout = 5000")
            self._conn.execute("PRAGMA query_only = ON")
            self._in_transaction = False
            if self.schema_version != SCHEMA_VERSION:
                version = self.schema_version
                self._conn.close()
                raise StoreError(f"database schema version {version} is not supported (expected {SCHEMA_VERSION})")
            return
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: no implicit transactions; we issue BEGIN/COMMIT ourselves.
        self._conn = sqlite3.connect(self.path, isolation_level=None)
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        if self.path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
        self._in_transaction = False
        self._migrate()

    # ---------------------------------------------------------------- lifecycle

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SqliteStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _migrate(self) -> None:
        version = self._conn.execute("PRAGMA user_version").fetchone()[0]
        if version == SCHEMA_VERSION:
            return
        if version != 0:
            raise StoreError(f"database schema version {version} is not supported (expected {SCHEMA_VERSION})")
        self._conn.executescript(f"BEGIN IMMEDIATE;\n{SCHEMA_V1}\nPRAGMA user_version = {SCHEMA_VERSION};\nCOMMIT;")
        logger.info("Created schema version %d in %s", SCHEMA_VERSION, self.path)

    @property
    def schema_version(self) -> int:
        return int(self._conn.execute("PRAGMA user_version").fetchone()[0])

    def trigger_names(self) -> set[str]:
        rows = self._conn.execute("SELECT name FROM sqlite_master WHERE type = 'trigger'").fetchall()
        return {row[0] for row in rows}

    @contextmanager
    def transaction(self) -> Iterator[StoreTransaction]:
        if self.read_only:
            raise ReadOnlyStoreError("this store was opened read-only; nothing can be written through it")
        if self._in_transaction:
            raise StoreError("nested transactions are not supported")
        self._conn.execute("BEGIN IMMEDIATE")
        self._in_transaction = True
        try:
            yield StoreTransaction(self)
        except sqlite3.IntegrityError as exc:
            self._conn.execute("ROLLBACK")
            raise ConstraintViolation(str(exc)) from exc
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise
        else:
            self._conn.execute("COMMIT")
        finally:
            self._in_transaction = False

    def now(self) -> str:
        return iso(self.clock())

    # ---------------------------------------------------------------- workflows

    def get_workflow(self, workflow_id: str) -> WorkflowRecord | None:
        row = self._conn.execute(
            "SELECT workflow_id, workflow_type, revision, state, version, retry_epoch, submitted_by, "
            "created_at, updated_at FROM workflows WHERE workflow_id = ?",
            (workflow_id,),
        ).fetchone()
        return WorkflowRecord(*row) if row else None

    def require_workflow(self, workflow_id: str) -> WorkflowRecord:
        record = self.get_workflow(workflow_id)
        if record is None:
            raise UnknownWorkflowError(f"unknown workflow {workflow_id!r}")
        return record

    def list_workflows(self, states: Iterable[str] | None = None) -> list[WorkflowRecord]:
        sql = (
            "SELECT workflow_id, workflow_type, revision, state, version, retry_epoch, submitted_by, "
            "created_at, updated_at FROM workflows"
        )
        params: tuple[Any, ...] = ()
        if states is not None:
            wanted = tuple(states)
            if not wanted:
                return []
            sql += f" WHERE state IN ({','.join('?' * len(wanted))})"
            params = wanted
        rows = self._conn.execute(sql + " ORDER BY workflow_id", params).fetchall()
        return [WorkflowRecord(*row) for row in rows]

    # ---------------------------------------------------------------- artifacts

    def get_artifact(self, artifact_id: str) -> StoredArtifact:
        row = self._conn.execute(
            "SELECT artifact_id, workflow_id, revision, artifact_kind, producer, created_at, sha256, content_json "
            "FROM artifacts WHERE artifact_id = ?",
            (artifact_id,),
        ).fetchone()
        if row is None:
            raise UnknownRecordError(f"unknown artifact {artifact_id!r}")
        return self._artifact_from_row(row)

    def list_artifacts(
        self, workflow_id: str, *, revision: int | None = None, kind: str | None = None
    ) -> list[StoredArtifact]:
        sql = (
            "SELECT artifact_id, workflow_id, revision, artifact_kind, producer, created_at, sha256, content_json "
            "FROM artifacts WHERE workflow_id = ?"
        )
        params: list[Any] = [workflow_id]
        if revision is not None:
            sql += " AND revision = ?"
            params.append(revision)
        if kind is not None:
            sql += " AND artifact_kind = ?"
            params.append(kind)
        rows = self._conn.execute(sql + " ORDER BY rowid", params).fetchall()
        return [self._artifact_from_row(row) for row in rows]

    @staticmethod
    def _artifact_from_row(row: Sequence[Any]) -> StoredArtifact:
        artifact_id, workflow_id, revision, kind, producer, created_at, stored_sha, content_json = row
        if sha256_text(content_json) != stored_sha:
            raise TamperedRecordError(f"artifact {artifact_id} does not match its stored SHA-256")
        try:
            content = ARTIFACT_ADAPTER.validate_json(content_json)
        except ValidationError as exc:
            raise TamperedRecordError(f"artifact {artifact_id} no longer parses: {exc}") from exc
        if content.artifact_kind != kind:
            raise TamperedRecordError(f"artifact {artifact_id} kind column disagrees with its content")
        return StoredArtifact(artifact_id, workflow_id, revision, kind, producer, created_at, stored_sha, content)

    # ---------------------------------------------------------------- messages

    def get_message(self, message_id: str) -> StoredMessage:
        row = self._conn.execute(
            "SELECT seq, message_id, envelope_json, envelope_sha256, payload_sha256 FROM messages WHERE message_id = ?",
            (message_id,),
        ).fetchone()
        if row is None:
            raise UnknownRecordError(f"unknown message {message_id!r}")
        return self._message_from_row(row)

    def list_messages(
        self, workflow_id: str, *, revision: int | None = None, message_type: str | None = None
    ) -> list[StoredMessage]:
        sql = "SELECT seq, message_id, envelope_json, envelope_sha256, payload_sha256 FROM messages WHERE workflow_id = ?"
        params: list[Any] = [workflow_id]
        if revision is not None:
            sql += " AND revision = ?"
            params.append(revision)
        if message_type is not None:
            sql += " AND message_type = ?"
            params.append(message_type)
        rows = self._conn.execute(sql + " ORDER BY seq", params).fetchall()
        return [self._message_from_row(row) for row in rows]

    @staticmethod
    def _message_from_row(row: Sequence[Any]) -> StoredMessage:
        seq, message_id, envelope_json, envelope_sha, payload_sha = row
        if sha256_text(envelope_json) != envelope_sha:
            raise TamperedRecordError(f"message {message_id} does not match its stored SHA-256")
        try:
            envelope = MessageEnvelope.model_validate_json(envelope_json)
        except ValidationError as exc:
            # Includes routing violations: a stored message that breaks routing is invalid.
            raise TamperedRecordError(f"message {message_id} no longer validates: {exc}") from exc
        return StoredMessage(seq, envelope, envelope_sha, payload_sha)

    # ---------------------------------------------------------------- approvals

    def list_approvals(self, workflow_id: str, *, revision: int | None = None) -> list[ApprovalRecord]:
        sql = (
            "SELECT approval_id, workflow_id, revision, checkpoint, decision, decider_id, decider_roles_json, "
            "rationale, conditions_json, request_message_id, reviewed_artifact_id, reviewed_artifact_sha256, "
            "staff_directory_sha256, decided_at FROM approvals WHERE workflow_id = ?"
        )
        params: list[Any] = [workflow_id]
        if revision is not None:
            sql += " AND revision = ?"
            params.append(revision)
        rows = self._conn.execute(sql + " ORDER BY rowid", params).fetchall()
        return [_approval_from_row(row) for row in rows]

    def get_approval(self, workflow_id: str, revision: int, checkpoint: str) -> ApprovalRecord | None:
        for record in self.list_approvals(workflow_id, revision=revision):
            if record.checkpoint == checkpoint:
                return record
        return None

    # ---------------------------------------------------------------- step runs

    def list_step_runs(self, workflow_id: str | None = None, *, status: str | None = None) -> list[StepRun]:
        sql = (
            "SELECT run_id, workflow_id, revision, retry_epoch, state, attempt, status, started_at, finished_at, error "
            "FROM step_runs WHERE 1 = 1"
        )
        params: list[Any] = []
        if workflow_id is not None:
            sql += " AND workflow_id = ?"
            params.append(workflow_id)
        if status is not None:
            sql += " AND status = ?"
            params.append(status)
        rows = self._conn.execute(sql + " ORDER BY rowid", params).fetchall()
        return [StepRun(*row) for row in rows]

    def count_failed_attempts(self, workflow_id: str, revision: int, retry_epoch: int, state: str) -> int:
        """Failed and abandoned (crashed) attempts of one step, since the last human retry."""
        row = self._conn.execute(
            "SELECT COUNT(*) FROM step_runs WHERE workflow_id = ? AND revision = ? AND retry_epoch = ? "
            "AND state = ? AND status IN ('failed', 'abandoned')",
            (workflow_id, revision, retry_epoch, state),
        ).fetchone()
        return int(row[0])

    def last_step_error(self, workflow_id: str, revision: int, retry_epoch: int, state: str) -> str | None:
        row = self._conn.execute(
            "SELECT error FROM step_runs WHERE workflow_id = ? AND revision = ? AND retry_epoch = ? AND state = ? "
            "AND status IN ('failed', 'abandoned') ORDER BY rowid DESC LIMIT 1",
            (workflow_id, revision, retry_epoch, state),
        ).fetchone()
        return row[0] if row else None

    # ---------------------------------------------------------------- events

    def list_events(self, workflow_id: str | None = None) -> list[AuditEvent]:
        if workflow_id is None:
            rows = self._conn.execute(f"SELECT {_EVENT_COLUMNS} FROM events ORDER BY seq").fetchall()
        else:
            rows = self._conn.execute(
                f"SELECT {_EVENT_COLUMNS} FROM events WHERE workflow_id = ? ORDER BY seq", (workflow_id,)
            ).fetchall()
        return [as_event(row) for row in rows]

    def events_after(self, after_seq: int, *, limit: int = 100, workflow_id: str | None = None) -> list[AuditEvent]:
        """Events with ``seq > after_seq`` in order, at most ``limit`` (M6: replayable feeds by cursor)."""
        sql = f"SELECT {_EVENT_COLUMNS} FROM events WHERE seq > ?"
        params: list[Any] = [int(after_seq)]
        if workflow_id is not None:
            sql += " AND workflow_id = ?"
            params.append(workflow_id)
        rows = self._conn.execute(sql + " ORDER BY seq LIMIT ?", (*params, max(1, int(limit)))).fetchall()
        return [as_event(row) for row in rows]

    def last_event_seq(self) -> int:
        row = self._conn.execute("SELECT COALESCE(MAX(seq), 0) FROM events").fetchone()
        return int(row[0])

    def verify_chain(self) -> ChainReport:
        rows = self._conn.execute(f"SELECT {_EVENT_COLUMNS} FROM events ORDER BY seq").fetchall()
        return verify_events(rows)


def _approval_from_row(row: Sequence[Any]) -> ApprovalRecord:
    (approval_id, workflow_id, revision, checkpoint, decision, decider_id, roles_json, rationale, conditions_json,
     request_message_id, reviewed_id, reviewed_sha, staff_sha, decided_at) = row
    return ApprovalRecord(
        approval_id=approval_id, workflow_id=workflow_id, revision=revision, checkpoint=checkpoint,
        decision=decision, decider_id=decider_id, decider_roles=tuple(json.loads(roles_json)), rationale=rationale,
        conditions=tuple(json.loads(conditions_json)), request_message_id=request_message_id,
        reviewed_artifact_id=reviewed_id, reviewed_artifact_sha256=reviewed_sha, staff_directory_sha256=staff_sha,
        decided_at=decided_at,
    )


class StoreTransaction:
    """Write operations, only available inside ``SqliteStore.transaction()``."""

    def __init__(self, store: SqliteStore) -> None:
        self._store = store
        self._conn = store._conn

    @property
    def store(self) -> SqliteStore:
        return self._store

    # ---------------------------------------------------------------- workflows

    def next_workflow_id(self) -> str:
        row = self._conn.execute(
            "SELECT COALESCE(MAX(CAST(SUBSTR(workflow_id, 4) AS INTEGER)), 0) FROM workflows"
        ).fetchone()
        return format_workflow_id(int(row[0]) + 1)

    def insert_workflow(self, *, workflow_type: str, state: str, submitted_by: str) -> WorkflowRecord:
        workflow_id = self.next_workflow_id()
        now = self._store.now()
        self._conn.execute(
            "INSERT INTO workflows (workflow_id, workflow_type, revision, state, version, retry_epoch, submitted_by, "
            "created_at, updated_at) VALUES (?, ?, 1, ?, 1, 0, ?, ?, ?)",
            (workflow_id, workflow_type, state, submitted_by, now, now),
        )
        return WorkflowRecord(workflow_id, workflow_type, 1, state, 1, 0, submitted_by, now, now)

    def update_workflow(
        self,
        current: WorkflowRecord,
        *,
        state: str,
        revision: int | None = None,
        retry_epoch: int | None = None,
    ) -> WorkflowRecord:
        """Change state with an optimistic-concurrency check on ``current.version``."""
        updated = replace(
            current,
            state=state,
            revision=current.revision if revision is None else revision,
            retry_epoch=current.retry_epoch if retry_epoch is None else retry_epoch,
            version=current.version + 1,
            updated_at=self._store.now(),
        )
        cursor = self._conn.execute(
            "UPDATE workflows SET state = ?, revision = ?, retry_epoch = ?, version = ?, updated_at = ? "
            "WHERE workflow_id = ? AND version = ?",
            (updated.state, updated.revision, updated.retry_epoch, updated.version, updated.updated_at,
             current.workflow_id, current.version),
        )
        if cursor.rowcount != 1:
            raise StaleWorkflowError(
                f"{current.workflow_id} changed since it was read (expected version {current.version})"
            )
        return updated

    # ---------------------------------------------------------------- artifacts and messages

    def insert_artifact(
        self, *, artifact_id: str, workflow_id: str, revision: int, content: Any, producer: Any
    ) -> StoredArtifact:
        kind = content.artifact_kind
        check_artifact_producer(kind, producer)
        content_json = canonical_json(content)
        digest = sha256_text(content_json)
        producer_key = principal_key(producer)
        created_at = self._store.now()
        self._conn.execute(
            "INSERT INTO artifacts (artifact_id, workflow_id, revision, artifact_kind, producer, created_at, "
            "content_json, sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (artifact_id, workflow_id, revision, kind, producer_key, created_at, content_json, digest),
        )
        self.append_event(
            "artifact.recorded", workflow_id=workflow_id, actor=producer,
            data={"artifact_id": artifact_id, "artifact_kind": kind, "sha256": digest, "revision": revision},
        )
        return StoredArtifact(artifact_id, workflow_id, revision, kind, producer_key, created_at, digest, content)

    def insert_message(self, envelope: MessageEnvelope) -> StoredMessage:
        envelope_json = canonical_json(envelope)
        envelope_sha = sha256_text(envelope_json)
        payload_sha = content_sha256(envelope.payload)
        cursor = self._conn.execute(
            "INSERT INTO messages (message_id, workflow_id, revision, message_type, sender, recipient, correlation_id, "
            "created_at, envelope_json, envelope_sha256, payload_sha256) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (envelope.message_id, envelope.workflow_id, envelope.revision, envelope.message_type,
             principal_key(envelope.sender), principal_key(envelope.recipient), envelope.correlation_id,
             iso(envelope.created_at), envelope_json, envelope_sha, payload_sha),
        )
        self.append_event(
            "message.recorded", workflow_id=envelope.workflow_id, actor=envelope.sender,
            data={
                "message_id": envelope.message_id, "message_type": envelope.message_type,
                "recipient": principal_key(envelope.recipient), "payload_sha256": payload_sha,
                "revision": envelope.revision,
            },
        )
        return StoredMessage(int(cursor.lastrowid or 0), envelope, envelope_sha, payload_sha)

    # ---------------------------------------------------------------- approvals

    def insert_approval(
        self,
        *,
        workflow_id: str,
        revision: int,
        checkpoint: str,
        decision: str,
        decider: Any,
        decider_roles: Sequence[str],
        rationale: str,
        conditions: Sequence[str],
        request_message_id: str,
        reviewed_artifact_id: str,
        reviewed_artifact_sha256: str,
        staff_directory_sha256: str,
    ) -> ApprovalRecord:
        record = ApprovalRecord(
            approval_id=new_id("APR"), workflow_id=workflow_id, revision=revision, checkpoint=checkpoint,
            decision=decision, decider_id=getattr(decider, "staff_id", "?"), decider_roles=tuple(decider_roles),
            rationale=rationale, conditions=tuple(conditions), request_message_id=request_message_id,
            reviewed_artifact_id=reviewed_artifact_id, reviewed_artifact_sha256=reviewed_artifact_sha256,
            staff_directory_sha256=staff_directory_sha256, decided_at=self._store.now(),
        )
        decider_kind = principal_key(decider).split(":", 1)[0]
        self._conn.execute(
            "INSERT INTO approvals (approval_id, workflow_id, revision, checkpoint, decision, decider_kind, decider_id, "
            "decider_roles_json, rationale, conditions_json, request_message_id, reviewed_artifact_id, "
            "reviewed_artifact_sha256, staff_directory_sha256, decided_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (record.approval_id, workflow_id, revision, checkpoint, decision, decider_kind, record.decider_id,
             json.dumps(list(record.decider_roles)), rationale, json.dumps(list(record.conditions)),
             request_message_id, reviewed_artifact_id, reviewed_artifact_sha256, staff_directory_sha256,
             record.decided_at),
        )
        self.append_event(
            "approval.recorded", workflow_id=workflow_id, actor=decider,
            data={
                "approval_id": record.approval_id, "checkpoint": checkpoint, "decision": decision,
                "revision": revision, "reviewed_artifact_sha256": reviewed_artifact_sha256,
            },
        )
        return record

    # ---------------------------------------------------------------- step runs

    def insert_step_run(self, *, workflow: WorkflowRecord, attempt: int) -> StepRun:
        run = StepRun(
            run_id=new_id("RUN"), workflow_id=workflow.workflow_id, revision=workflow.revision,
            retry_epoch=workflow.retry_epoch, state=workflow.state, attempt=attempt, status="running",
            started_at=self._store.now(), finished_at=None, error=None,
        )
        self._conn.execute(
            "INSERT INTO step_runs (run_id, workflow_id, revision, retry_epoch, state, attempt, status, started_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (run.run_id, run.workflow_id, run.revision, run.retry_epoch, run.state, run.attempt, run.status,
             run.started_at),
        )
        return run

    def finish_step_run(self, run_id: str, *, status: str, error: str | None = None) -> None:
        if status not in ("succeeded", "failed", "abandoned"):
            raise ValueError(f"invalid final step status {status!r}")
        cursor = self._conn.execute(
            "UPDATE step_runs SET status = ?, finished_at = ?, error = ? WHERE run_id = ? AND status = 'running'",
            (status, self._store.now(), error, run_id),
        )
        if cursor.rowcount != 1:
            raise StoreError(f"step run {run_id} is not running")

    def running_step_runs(self) -> list[StepRun]:
        return self._store.list_step_runs(status="running")

    # ---------------------------------------------------------------- events

    def append_event(
        self, event_type: str, *, workflow_id: str | None, actor: Any, data: dict[str, Any] | None = None
    ) -> AuditEvent:
        if event_type not in EVENT_TYPES:
            raise ValueError(f"unknown event type {event_type!r}")
        actor_key = actor if isinstance(actor, str) else principal_key(actor)
        last = self._conn.execute("SELECT seq, hash FROM events ORDER BY seq DESC LIMIT 1").fetchone()
        seq, prev_hash = (1, GENESIS_HASH) if last is None else (int(last[0]) + 1, str(last[1]))
        event_id = new_id("EVT")
        occurred_at = self._store.now()
        data_json = canonical_json(data or {})
        digest = event_hash(
            prev_hash=prev_hash, seq=seq, event_id=event_id, workflow_id=workflow_id, event_type=event_type,
            actor=actor_key, occurred_at=occurred_at, data_json=data_json,
        )
        self._conn.execute(
            f"INSERT INTO events ({_EVENT_COLUMNS}) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (seq, event_id, workflow_id, event_type, actor_key, occurred_at, data_json, prev_hash, digest),
        )
        return AuditEvent(seq, event_id, workflow_id, event_type, actor_key, occurred_at, data or {}, prev_hash, digest)
