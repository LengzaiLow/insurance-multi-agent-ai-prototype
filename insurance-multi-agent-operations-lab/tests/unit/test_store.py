"""SQLite store: schema, atomic transactions, hash verification, immutability, audit chain."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime

import pytest
from fakes import DEFAULT_FINDINGS, SUBMITTER, raw_connection, sample_analysis, sample_proposal

from ops_lab.contracts import (
    BUSINESS_AGENT,
    ORCHESTRATOR,
    RISK_AGENT,
    ContractViolation,
    MessageEnvelope,
    QuestionResponse,
    RiskAssessment,
    TaskAssignment,
    human,
)
from ops_lab.ids import new_id
from ops_lab.store import (
    ConstraintViolation,
    SqliteStore,
    StaleWorkflowError,
    StoreError,
    TamperedRecordError,
)
from ops_lab.store.schema import EXPECTED_TRIGGERS, SCHEMA_VERSION


@pytest.fixture
def store(db_path):
    instance = SqliteStore(db_path)
    yield instance
    instance.close()


def new_workflow(store: SqliteStore, state: str = "business_analysis"):
    with store.transaction() as tx:
        return tx.insert_workflow(workflow_type="process_change_proposal", state=state, submitted_by=SUBMITTER)


def add_proposal(store: SqliteStore, workflow_id: str):
    with store.transaction() as tx:
        return tx.insert_artifact(artifact_id=new_id("ART"), workflow_id=workflow_id, revision=1,
                                  content=sample_proposal(), producer=human(SUBMITTER))


def add_event(store: SqliteStore, n: int = 1) -> None:
    with store.transaction() as tx:
        for i in range(n):
            tx.append_event("step.started", workflow_id=None, actor=ORCHESTRATOR, data={"i": i})


class TestSchema:
    def test_schema_and_triggers_are_installed(self, store) -> None:
        assert store.schema_version == SCHEMA_VERSION
        assert EXPECTED_TRIGGERS <= store.trigger_names()

    def test_reopening_keeps_data(self, db_path, store) -> None:
        workflow = new_workflow(store)
        store.close()
        with SqliteStore(db_path) as reopened:
            assert reopened.require_workflow(workflow.workflow_id) == workflow

    def test_unknown_schema_versions_are_refused(self, db_path, store) -> None:
        store.close()
        connection = raw_connection(db_path)
        connection.execute("PRAGMA user_version = 99")
        connection.close()
        with pytest.raises(StoreError, match="not supported"):
            SqliteStore(db_path)

    def test_workflow_ids_are_sequential(self, store) -> None:
        assert [new_workflow(store).workflow_id for _ in range(3)] == ["WF-0001", "WF-0002", "WF-0003"]


class TestTransactions:
    def test_everything_or_nothing(self, store) -> None:
        workflow = new_workflow(store)
        with pytest.raises(RuntimeError):
            with store.transaction() as tx:
                tx.insert_artifact(artifact_id=new_id("ART"), workflow_id=workflow.workflow_id, revision=1,
                                   content=sample_proposal(), producer=human(SUBMITTER))
                tx.update_workflow(workflow, state="risk_consultation")
                raise RuntimeError("crash before commit")
        assert store.list_artifacts(workflow.workflow_id) == []
        assert store.require_workflow(workflow.workflow_id).state == "business_analysis"
        assert all(e.event_type != "artifact.recorded" for e in store.list_events())

    def test_nested_transactions_are_refused(self, store) -> None:
        with pytest.raises(StoreError, match="nested"):
            with store.transaction():
                with store.transaction():
                    pass

    def test_optimistic_concurrency(self, store) -> None:
        workflow = new_workflow(store)
        with store.transaction() as tx:
            tx.update_workflow(workflow, state="risk_consultation")
        with pytest.raises(StaleWorkflowError):
            with store.transaction() as tx:
                tx.update_workflow(workflow, state="business_consolidation")  # stale version

    def test_artifact_producers_are_enforced_on_insert(self, store) -> None:
        workflow = new_workflow(store)
        with pytest.raises(ContractViolation, match="may not produce a risk_assessment"):
            with store.transaction() as tx:
                tx.insert_artifact(
                    artifact_id=new_id("ART"), workflow_id=workflow.workflow_id, revision=1, producer=BUSINESS_AGENT,
                    content=RiskAssessment(
                        consultation_request_id="MSG-00000000000A", findings=DEFAULT_FINDINGS,
                        question_responses=(QuestionResponse(question_id="Q-1", answer="a"),),
                        completeness="complete", produced_by="model",
                    ),
                )
        with pytest.raises(ContractViolation):
            with store.transaction() as tx:
                tx.insert_artifact(artifact_id=new_id("ART"), workflow_id=workflow.workflow_id, revision=1,
                                   content=sample_analysis(), producer=RISK_AGENT)


class TestHashVerification:
    def test_artifacts_round_trip_with_their_hash(self, store) -> None:
        workflow = new_workflow(store)
        stored = add_proposal(store, workflow.workflow_id)
        loaded = store.get_artifact(stored.artifact_id)
        assert loaded.content == sample_proposal() and loaded.sha256 == stored.sha256 == stored.ref.sha256

    def test_tampered_artifact_is_never_returned(self, db_path, store) -> None:
        workflow = new_workflow(store)
        stored = add_proposal(store, workflow.workflow_id)
        attacker = raw_connection(db_path)
        attacker.execute("DROP TRIGGER artifacts_no_update")
        attacker.execute("UPDATE artifacts SET content_json = replace(content_json, '38 to 12', '38 to 2') "
                         "WHERE artifact_id = ?", (stored.artifact_id,))
        attacker.close()
        with pytest.raises(TamperedRecordError, match="does not match its stored SHA-256"):
            store.get_artifact(stored.artifact_id)

    def test_tampered_message_is_never_returned(self, db_path, store) -> None:
        workflow = new_workflow(store)
        envelope = MessageEnvelope(
            message_id=new_id("MSG"), workflow_id=workflow.workflow_id, revision=1, sender=ORCHESTRATOR,
            recipient=RISK_AGENT, created_at=datetime.now(UTC),
            payload=TaskAssignment(task="assess_consultation", step_state="risk_consultation", attempt=1),
        )
        with store.transaction() as tx:
            tx.insert_message(envelope)
        assert store.get_message(envelope.message_id).envelope == envelope
        attacker = raw_connection(db_path)
        attacker.execute("DROP TRIGGER messages_no_update")
        attacker.execute("UPDATE messages SET envelope_json = replace(envelope_json, '\"attempt\":1', '\"attempt\":2')")
        attacker.close()
        with pytest.raises(TamperedRecordError):
            store.get_message(envelope.message_id)


class TestImmutability:
    @pytest.mark.parametrize("table", ["artifacts", "messages", "events"])
    def test_append_only_tables_refuse_update_and_delete(self, db_path, store, table) -> None:
        workflow = new_workflow(store)
        add_proposal(store, workflow.workflow_id)
        with store.transaction() as tx:
            tx.insert_message(MessageEnvelope(
                message_id=new_id("MSG"), workflow_id=workflow.workflow_id, revision=1, sender=ORCHESTRATOR,
                recipient=RISK_AGENT, created_at=datetime.now(UTC),
                payload=TaskAssignment(task="assess_consultation", step_state="risk_consultation", attempt=1)))
        attacker = raw_connection(db_path)
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            attacker.execute(f"UPDATE {table} SET created_at = 'x'" if table != "events"
                             else "UPDATE events SET actor = 'human:STF-002'")
        with pytest.raises(sqlite3.IntegrityError, match="append-only"):
            attacker.execute(f"DELETE FROM {table}")
        attacker.close()

    def test_workflows_cannot_be_deleted_or_created_past_a_gate(self, db_path, store) -> None:
        new_workflow(store)
        attacker = raw_connection(db_path)
        with pytest.raises(sqlite3.IntegrityError, match="never deleted"):
            attacker.execute("DELETE FROM workflows")
        for state in ("awaiting_risk_review", "awaiting_business_decision", "approved_for_planning"):
            with pytest.raises(sqlite3.IntegrityError, match="cannot start at or past"):
                attacker.execute(
                    "INSERT INTO workflows VALUES ('WF-0099', 'process_change_proposal', 1, ?, 1, 0, 'STF-001', 'x', 'x')",
                    (state,))
        attacker.close()

    @pytest.mark.parametrize("final_state", ["approved_for_planning", "rejected"])
    def test_final_outcomes_need_a_recorded_human_business_decision(self, db_path, store, final_state) -> None:
        workflow = new_workflow(store)
        attacker = raw_connection(db_path)
        with pytest.raises(sqlite3.IntegrityError, match="matching recorded human business decision"):
            attacker.execute("UPDATE workflows SET state = ? WHERE workflow_id = ?", (final_state, workflow.workflow_id))
        with pytest.raises(sqlite3.IntegrityError, match="human risk acceptance"):
            attacker.execute("UPDATE workflows SET state = 'awaiting_business_decision' WHERE workflow_id = ?",
                             (workflow.workflow_id,))
        attacker.close()

    def test_closed_workflows_are_frozen(self, db_path, store) -> None:
        workflow = new_workflow(store)
        with store.transaction() as tx:
            tx.update_workflow(workflow, state="withdrawn")
        attacker = raw_connection(db_path)
        with pytest.raises(sqlite3.IntegrityError, match="closed workflow"):
            attacker.execute("UPDATE workflows SET state = 'business_analysis'")
        attacker.close()

    def test_approval_decision_messages_need_a_human_sender(self, db_path, store) -> None:
        workflow = new_workflow(store)
        attacker = raw_connection(db_path)
        with pytest.raises(sqlite3.IntegrityError, match="CHECK"):
            attacker.execute(
                "INSERT INTO messages (message_id, workflow_id, revision, message_type, sender, recipient, created_at, "
                "envelope_json, envelope_sha256, payload_sha256) VALUES ('MSG-00000000000F', ?, 1, 'approval_decision', "
                "'agent:risk-compliance', 'system:approval-service', 'x', '{}', 'x', 'x')",
                (workflow.workflow_id,))
        attacker.close()

    def test_finished_step_runs_are_final(self, store) -> None:
        workflow = new_workflow(store)
        with store.transaction() as tx:
            run = tx.insert_step_run(workflow=workflow, attempt=1)
            tx.finish_step_run(run.run_id, status="failed", error="boom")
        with pytest.raises(StoreError, match="not running"):
            with store.transaction() as tx:
                tx.finish_step_run(run.run_id, status="succeeded")
        assert store.list_step_runs(workflow.workflow_id)[0].status == "failed"


class TestAuditChain:
    def test_an_untouched_chain_verifies(self, store) -> None:
        add_event(store, 5)
        report = store.verify_chain()
        assert report.ok and report.checked == 5

    def test_unknown_event_types_are_refused(self, store) -> None:
        with pytest.raises(ValueError, match="unknown event type"):
            with store.transaction() as tx:
                tx.append_event("approval.granted_by_agent", workflow_id=None, actor=RISK_AGENT)

    def test_edited_event_is_detected(self, db_path, store) -> None:
        add_event(store, 5)
        attacker = raw_connection(db_path)
        attacker.execute("DROP TRIGGER events_no_update")
        attacker.execute("UPDATE events SET actor = 'human:STF-002' WHERE seq = 3")
        attacker.close()
        report = store.verify_chain()
        assert not report.ok and report.first_bad_seq == 3 and "altered" in report.problem

    def test_deleted_event_is_detected(self, db_path, store) -> None:
        add_event(store, 5)
        attacker = raw_connection(db_path)
        attacker.execute("DROP TRIGGER events_no_delete")
        attacker.execute("DELETE FROM events WHERE seq = 2")
        attacker.close()
        report = store.verify_chain()
        assert not report.ok and report.first_bad_seq == 3 and "gap" in report.problem

    def test_reordered_or_relinked_event_is_detected(self, db_path, store) -> None:
        add_event(store, 3)
        attacker = raw_connection(db_path)
        attacker.execute("DROP TRIGGER events_no_update")
        attacker.execute("UPDATE events SET prev_hash = ? WHERE seq = 2", ("0" * 64,))
        attacker.close()
        report = store.verify_chain()
        assert not report.ok and report.first_bad_seq == 2 and "chain broken" in report.problem

    def test_constraint_failures_surface_as_constraint_violations(self, store) -> None:
        workflow = new_workflow(store)
        with pytest.raises(ConstraintViolation):
            with store.transaction() as tx:
                tx.update_workflow(workflow, state="approved_for_planning")
