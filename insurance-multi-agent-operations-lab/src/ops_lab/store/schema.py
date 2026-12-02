"""SQLite schema (version 1).

The database is the **system of record**. The Python services enforce the rules first;
these constraints and triggers are a second, independent layer. They hold even if a bug
or a script bypasses the services and writes SQL directly:

* artifacts, messages, approvals and audit events are **immutable**: UPDATE and DELETE are
  refused;
* an approval can only be recorded by a **human** (``decider_kind = 'human'``), at the
  checkpoint the workflow is currently waiting at, for its current revision, and **never**
  by the proposal's submitter;
* a business decision needs a prior risk acceptance by a **different** person;
* a workflow can only enter ``awaiting_business_decision``, ``approved_for_planning`` or
  ``rejected`` if the matching human decision exists;
* closed workflows are frozen, and new workflows cannot be inserted already past a gate;
* an ``approval_decision`` message can only have a human sender.

Someone with full file access can still drop the triggers. That is what the hash-chained
event log and workflow replay (``ops_lab.workflows.integrity``) detect afterwards.
"""

from __future__ import annotations

SCHEMA_VERSION = 1

_IMMUTABLE_TABLES = ("artifacts", "messages", "approvals", "events")


def _immutable_triggers() -> str:
    statements = []
    for table in _IMMUTABLE_TABLES:
        for operation in ("UPDATE", "DELETE"):
            statements.append(
                f"CREATE TRIGGER {table}_no_{operation.lower()} BEFORE {operation} ON {table} "
                f"BEGIN SELECT RAISE(ABORT, '{table} are append-only and immutable'); END;"
            )
    return "\n".join(statements)


SCHEMA_V1 = f"""
CREATE TABLE workflows (
    workflow_id   TEXT PRIMARY KEY,
    workflow_type TEXT NOT NULL,
    revision      INTEGER NOT NULL CHECK (revision >= 1),
    state         TEXT NOT NULL,
    version       INTEGER NOT NULL CHECK (version >= 1),
    retry_epoch   INTEGER NOT NULL DEFAULT 0 CHECK (retry_epoch >= 0),
    submitted_by  TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);

CREATE TABLE artifacts (
    artifact_id   TEXT PRIMARY KEY,
    workflow_id   TEXT NOT NULL REFERENCES workflows(workflow_id),
    revision      INTEGER NOT NULL,
    artifact_kind TEXT NOT NULL,
    producer      TEXT NOT NULL,
    created_at    TEXT NOT NULL,
    content_json  TEXT NOT NULL,
    sha256        TEXT NOT NULL CHECK (length(sha256) = 64)
);
CREATE INDEX artifacts_by_workflow ON artifacts(workflow_id, revision, artifact_kind);

CREATE TABLE messages (
    seq             INTEGER PRIMARY KEY,
    message_id      TEXT NOT NULL UNIQUE,
    workflow_id     TEXT NOT NULL REFERENCES workflows(workflow_id),
    revision        INTEGER NOT NULL,
    message_type    TEXT NOT NULL,
    sender          TEXT NOT NULL,
    recipient       TEXT NOT NULL,
    correlation_id  TEXT,
    created_at      TEXT NOT NULL,
    envelope_json   TEXT NOT NULL,
    envelope_sha256 TEXT NOT NULL,
    payload_sha256  TEXT NOT NULL,
    CHECK (message_type <> 'approval_decision' OR sender LIKE 'human:%')
);
CREATE INDEX messages_by_workflow ON messages(workflow_id, revision, message_type, seq);

CREATE TABLE approvals (
    approval_id              TEXT PRIMARY KEY,
    workflow_id              TEXT NOT NULL REFERENCES workflows(workflow_id),
    revision                 INTEGER NOT NULL,
    checkpoint               TEXT NOT NULL CHECK (checkpoint IN ('risk_review', 'business_decision')),
    decision                 TEXT NOT NULL,
    decider_kind             TEXT NOT NULL CHECK (decider_kind = 'human'),
    decider_id               TEXT NOT NULL,
    decider_roles_json       TEXT NOT NULL,
    rationale                TEXT NOT NULL CHECK (length(trim(rationale)) > 0),
    conditions_json          TEXT NOT NULL,
    request_message_id       TEXT NOT NULL REFERENCES messages(message_id),
    reviewed_artifact_id     TEXT NOT NULL REFERENCES artifacts(artifact_id),
    reviewed_artifact_sha256 TEXT NOT NULL,
    staff_directory_sha256   TEXT NOT NULL,
    decided_at               TEXT NOT NULL,
    CHECK (
        (checkpoint = 'risk_review' AND decision IN ('accept', 'accept_with_conditions', 'return_for_revision'))
        OR (checkpoint = 'business_decision' AND decision IN ('approve', 'reject', 'return_for_revision'))
    ),
    UNIQUE (workflow_id, revision, checkpoint)
);

CREATE TABLE events (
    seq         INTEGER PRIMARY KEY,
    event_id    TEXT NOT NULL UNIQUE,
    workflow_id TEXT,
    event_type  TEXT NOT NULL,
    actor       TEXT NOT NULL,
    occurred_at TEXT NOT NULL,
    data_json   TEXT NOT NULL,
    prev_hash   TEXT NOT NULL,
    hash        TEXT NOT NULL
);
CREATE INDEX events_by_workflow ON events(workflow_id, seq);

CREATE TABLE step_runs (
    run_id      TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL REFERENCES workflows(workflow_id),
    revision    INTEGER NOT NULL,
    retry_epoch INTEGER NOT NULL,
    state       TEXT NOT NULL,
    attempt     INTEGER NOT NULL CHECK (attempt >= 1),
    status      TEXT NOT NULL CHECK (status IN ('running', 'succeeded', 'failed', 'abandoned')),
    started_at  TEXT NOT NULL,
    finished_at TEXT,
    error       TEXT
);
CREATE INDEX step_runs_by_key ON step_runs(workflow_id, revision, retry_epoch, state);

{_immutable_triggers()}

CREATE TRIGGER workflows_no_delete BEFORE DELETE ON workflows
BEGIN SELECT RAISE(ABORT, 'workflows are never deleted'); END;

CREATE TRIGGER step_runs_no_delete BEFORE DELETE ON step_runs
BEGIN SELECT RAISE(ABORT, 'step runs are never deleted'); END;

CREATE TRIGGER step_runs_finished_are_final BEFORE UPDATE ON step_runs
WHEN OLD.status <> 'running'
BEGIN SELECT RAISE(ABORT, 'a finished step run cannot be changed'); END;

CREATE TRIGGER workflows_closed_are_frozen BEFORE UPDATE ON workflows
WHEN OLD.state IN ('approved_for_planning', 'rejected', 'withdrawn')
BEGIN SELECT RAISE(ABORT, 'a closed workflow cannot be changed'); END;

CREATE TRIGGER workflows_cannot_start_past_a_gate BEFORE INSERT ON workflows
WHEN NEW.state IN ('awaiting_risk_review', 'awaiting_business_decision', 'approved_for_planning', 'rejected')
BEGIN SELECT RAISE(ABORT, 'a new workflow cannot start at or past a human checkpoint'); END;

CREATE TRIGGER workflows_business_gate_needs_risk_acceptance BEFORE UPDATE OF state ON workflows
WHEN NEW.state = 'awaiting_business_decision' AND NOT EXISTS (
    SELECT 1 FROM approvals a
    WHERE a.workflow_id = NEW.workflow_id AND a.revision = NEW.revision
      AND a.checkpoint = 'risk_review' AND a.decision IN ('accept', 'accept_with_conditions'))
BEGIN SELECT RAISE(ABORT, 'awaiting_business_decision requires a recorded human risk acceptance'); END;

CREATE TRIGGER workflows_final_needs_business_decision BEFORE UPDATE OF state ON workflows
WHEN NEW.state IN ('approved_for_planning', 'rejected') AND NOT EXISTS (
    SELECT 1 FROM approvals a
    WHERE a.workflow_id = NEW.workflow_id AND a.revision = NEW.revision
      AND a.checkpoint = 'business_decision'
      AND a.decision = (CASE NEW.state WHEN 'approved_for_planning' THEN 'approve' ELSE 'reject' END))
BEGIN SELECT RAISE(ABORT, 'a final outcome requires the matching recorded human business decision'); END;

CREATE TRIGGER approvals_only_at_open_checkpoint BEFORE INSERT ON approvals
WHEN NOT EXISTS (
    SELECT 1 FROM workflows w
    WHERE w.workflow_id = NEW.workflow_id AND w.revision = NEW.revision
      AND w.state = (CASE NEW.checkpoint WHEN 'risk_review' THEN 'awaiting_risk_review'
                                         ELSE 'awaiting_business_decision' END))
BEGIN SELECT RAISE(ABORT, 'an approval can only be recorded while the workflow awaits that checkpoint'); END;

CREATE TRIGGER approvals_submitter_cannot_decide BEFORE INSERT ON approvals
WHEN NEW.decider_id = (SELECT submitted_by FROM workflows WHERE workflow_id = NEW.workflow_id)
BEGIN SELECT RAISE(ABORT, 'segregation of duties: the submitter cannot decide on their own proposal'); END;

CREATE TRIGGER approvals_business_needs_independent_risk_acceptance BEFORE INSERT ON approvals
WHEN NEW.checkpoint = 'business_decision' AND NOT EXISTS (
    SELECT 1 FROM approvals r
    WHERE r.workflow_id = NEW.workflow_id AND r.revision = NEW.revision
      AND r.checkpoint = 'risk_review' AND r.decision IN ('accept', 'accept_with_conditions')
      AND r.decider_id <> NEW.decider_id)
BEGIN SELECT RAISE(ABORT, 'a business decision requires a prior risk acceptance by a different person'); END;
"""

# Names of every trigger above, so tests (and the integrity checker) can confirm they exist.
EXPECTED_TRIGGERS = frozenset(
    [f"{table}_no_{operation}" for table in _IMMUTABLE_TABLES for operation in ("update", "delete")]
    + [
        "workflows_no_delete",
        "step_runs_no_delete",
        "step_runs_finished_are_final",
        "workflows_closed_are_frozen",
        "workflows_cannot_start_past_a_gate",
        "workflows_business_gate_needs_risk_acceptance",
        "workflows_final_needs_business_decision",
        "approvals_only_at_open_checkpoint",
        "approvals_submitter_cannot_decide",
        "approvals_business_needs_independent_risk_acceptance",
    ]
)
