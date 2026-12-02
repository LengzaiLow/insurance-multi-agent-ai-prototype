"""The workflow engine: runs automated steps and stops at every human checkpoint.

``WorkflowEngine`` is the interface. ``SqliteWorkflowEngine`` is the M1 implementation.
A ``LangGraphEngine`` (roadmap M8) would implement the same interface over the same
definition, steps, rules and services.

How one step runs (each numbered item is its own transaction):

1. **Start**: record a ``running`` step run, a ``task_assignment`` message to the agent,
   and a ``step.started`` event.
2. **Work**: call the step function (agent work happens here, outside any transaction),
   then validate its output: outcome label, artifact kinds and producers, message types,
   senders, routing, and that every artifact reference resolves to the exact hash.
3. **Commit**: artifacts, messages, events, the step run's success and the state
   transition, all together. If anything fails, nothing is written and the attempt is
   recorded as failed.

**Restart safety.** If the process dies during (2), the step run stays ``running`` and
nothing else was written. ``recover()``, called at start-up, marks such runs
``abandoned``. That counts as a failed attempt, and the next ``run_pending()`` simply runs
the step again.

**Bounded retries.** After ``max_attempts`` failed or abandoned attempts, the step's
``on_exhausted`` outcome moves the workflow to a ``*_failed`` attention state. From there
only a human can retry or withdraw. The runner never touches gate, attention or terminal
states: it has no step for them, and the definition only lets humans leave them.

**Progress observer (M4).** An optional ``observer(event_type, workflow_id, data)`` is told
about each step event *after* it has been committed: ``step.started``, ``agent.*``,
``step.succeeded`` (with the new state), ``step.failed``, ``step.output_rejected``,
``step.exhausted`` and ``step.abandoned``. It receives the same audit-safe metadata as the
event log, never agent text. It is for display only. It cannot change what happens, and an
exception it raises is logged by type name and otherwise ignored.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any, Protocol

from pydantic import ValidationError

from ops_lab.canonical import canonical_json
from ops_lab.contracts import (
    ORCHESTRATOR,
    ContractViolation,
    MessageEnvelope,
    TaskAssignment,
    principal_key,
)
from ops_lab.errors import ControlledError
from ops_lab.ids import new_id
from ops_lab.staff import StaffDirectory
from ops_lab.store import SqliteStore, StepRun, StoredArtifact, StoredMessage, UnknownRecordError, WorkflowRecord
from ops_lab.workflows.errors import IntegrityViolation, StepOutputError, WorkflowError
from ops_lab.workflows.integrity import verify_workflow
from ops_lab.workflows.model import NewArtifact, StepOutcome, StepSpec, WorkflowDefinition, iter_artifact_refs
from ops_lab.workflows.transitions import apply_transition

logger = logging.getLogger(__name__)

_MAX_ITERATIONS = 50
_AGENT_EVENT_LIMIT = 4000
AGENT_EVENT_TYPES = frozenset({"agent.llm_call", "agent.tool_call", "agent.input_sanitised", "agent.run"})
_ERROR_LIMIT = 1000

# observer(event_type, workflow_id, data): display-only progress callback (see the module docstring).
StepObserver = Callable[[str, str, dict[str, Any]], None]


def describe_error(exc: BaseException) -> str:
    """An error description that is safe to put in the audit log.

    * Pydantic validation errors: field locations and the rule that failed, never the
      rejected *input values* (agent output can contain text another department may not see).
    * ``ControlledError``: the message, which our own code composed from fixed wording and IDs.
    * Anything else (SDK, OS or library errors, or arbitrary text an agent raised): the type
      name only. The message is withheld because it could contain model output.
    """
    if isinstance(exc, ValidationError):
        problems = [
            f"{'.'.join(str(part) for part in error['loc']) or exc.title}: {error['msg'][:200]}"
            for error in exc.errors(include_input=False, include_url=False)
        ]
        return f"ValidationError ({exc.title}, {len(problems)} problem(s)): {'; '.join(problems)}"[:_ERROR_LIMIT]
    if isinstance(exc, ControlledError):
        return f"{type(exc).__name__}: {exc}"[:_ERROR_LIMIT]
    return f"{type(exc).__name__} (details withheld from the audit log)"


class WorkflowEngine(Protocol):
    def recover(self) -> list[StepRun]: ...

    def run_workflow(self, workflow_id: str) -> WorkflowRecord: ...

    def run_pending(self) -> list[WorkflowRecord]: ...


class _StoreStepContext:
    """Read-only window onto one workflow revision, handed to step functions."""

    def __init__(
        self, store: SqliteStore, workflow: WorkflowRecord, notify: Callable[[str, str, dict[str, Any]], None] | None = None
    ) -> None:
        self._store = store
        self._workflow = workflow
        self._notify = notify
        self.run: StepRun | None = None  # set once the attempt has been recorded

    @property
    def workflow_id(self) -> str:
        return self._workflow.workflow_id

    @property
    def revision(self) -> int:
        return self._workflow.revision

    @property
    def submitted_by(self) -> str:
        return self._workflow.submitted_by

    def current_proposal(self) -> StoredArtifact:
        proposals = self._store.list_artifacts(self.workflow_id, revision=self.revision, kind="proposal")
        if not proposals:
            raise StepOutputError(f"{self.workflow_id} has no proposal for revision {self.revision}")
        return proposals[-1]

    def artifact(self, ref: Any) -> StoredArtifact:
        try:
            stored = self._store.get_artifact(ref.artifact_id)
        except UnknownRecordError as exc:
            raise StepOutputError(str(exc)) from exc
        if stored.workflow_id != self.workflow_id or stored.sha256 != ref.sha256 or stored.artifact_kind != ref.artifact_kind:
            raise StepOutputError(f"artifact reference {ref.artifact_id} does not match the stored artifact")
        return stored

    def latest_message(self, message_type: str) -> StoredMessage | None:
        messages = self._store.list_messages(self.workflow_id, revision=self.revision, message_type=message_type)
        return messages[-1] if messages else None

    def new_artifact(self, content: Any, producer: object) -> NewArtifact:
        return NewArtifact.create(new_id("ART"), content, producer)

    def record_agent_event(self, agent: object, event_type: str, data: dict[str, Any]) -> None:
        if event_type not in AGENT_EVENT_TYPES:
            raise WorkflowError(f"steps may not record {event_type!r} events")
        payload = {"state": str(self._workflow.state), "revision": self.revision,
                   "run_id": self.run.run_id if self.run else None,
                   "attempt": self.run.attempt if self.run else None, **data}
        if len(canonical_json(payload)) > _AGENT_EVENT_LIMIT:
            raise WorkflowError(f"{event_type} event data exceeds {_AGENT_EVENT_LIMIT} characters")
        with self._store.transaction() as tx:
            tx.append_event(event_type, workflow_id=self.workflow_id, actor=agent, data=payload)
        if self._notify is not None:
            self._notify(event_type, self.workflow_id, payload)

    def record_access_denial(self, agent: object, denial: Any) -> None:
        # Agent work runs outside any transaction, so this commits immediately and is kept
        # whatever happens to the rest of the attempt.
        data = {
            "state": str(self._workflow.state), "revision": self.revision,
            "run_id": self.run.run_id if self.run else None,
            "attempt": self.run.attempt if self.run else None,
            "target": denial.target, "code": denial.code, "detail": denial.detail,
        }
        with self._store.transaction() as tx:
            tx.append_event("knowledge.access_denied", workflow_id=self.workflow_id, actor=agent, data=data)
        if self._notify is not None:
            self._notify("knowledge.access_denied", self.workflow_id, data)


class SqliteWorkflowEngine:
    def __init__(
        self,
        store: SqliteStore,
        definition: WorkflowDefinition,
        steps: Mapping[str, StepSpec],
        staff: StaffDirectory,
        *,
        max_attempts: int = 3,
        observer: StepObserver | None = None,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        unknown = set(steps) - set(definition.automated_states)
        if unknown:
            raise WorkflowError(f"steps defined for non-automated states: {sorted(unknown)}")
        missing = set(definition.automated_states) - set(steps)
        if missing:
            raise WorkflowError(f"automated states without a step: {sorted(missing)}")
        for state, spec in steps.items():
            for label, action in spec.outcome_actions.items():
                transition = definition.find(state, action)
                if transition is None or transition.actor != "system":
                    raise WorkflowError(f"step {state}: outcome {label!r} maps to undefined system action {action!r}")
            if "exhausted" not in spec.outcome_actions:
                raise WorkflowError(f"step {state} has no 'exhausted' outcome")
        self.store = store
        self.definition = definition
        self.steps = dict(steps)
        self.staff = staff
        self.max_attempts = max_attempts
        self.observer = observer

    # ------------------------------------------------------------------ public API

    def recover(self) -> list[StepRun]:
        """Mark step runs left ``running`` by a previous process as ``abandoned``. Call at start-up."""
        running = self.store.list_step_runs(status="running")
        if running:
            with self.store.transaction() as tx:
                for run in running:
                    tx.finish_step_run(
                        run.run_id, status="abandoned",
                        error="the process stopped while this step was running (recovered at restart)",
                    )
                    tx.append_event(
                        "step.abandoned", workflow_id=run.workflow_id, actor=ORCHESTRATOR,
                        data={"run_id": run.run_id, "state": run.state, "attempt": run.attempt,
                              "revision": run.revision},
                    )
            logger.warning("Recovered %d step run(s) interrupted by a previous process", len(running))
            for run in running:
                self._notify("step.abandoned", run.workflow_id,
                             {"run_id": run.run_id, "state": run.state, "attempt": run.attempt, "revision": run.revision})
        return running

    def run_pending(self) -> list[WorkflowRecord]:
        """Advance every workflow that is in an automated state, as far as it can go."""
        results = []
        for workflow in self.store.list_workflows(states=self.definition.automated_states):
            try:
                results.append(self.run_workflow(workflow.workflow_id))
            except IntegrityViolation as exc:
                logger.error("%s", exc)
                results.append(self.store.require_workflow(workflow.workflow_id))
        return results

    def run_workflow(self, workflow_id: str) -> WorkflowRecord:
        """Run automated steps until the workflow reaches a human checkpoint or stops."""
        for _ in range(_MAX_ITERATIONS):
            workflow = self.store.require_workflow(workflow_id)
            spec = self.steps.get(workflow.state)
            if spec is None:
                return workflow  # gate, attention or terminal state: humans only
            if any(run.workflow_id == workflow_id for run in self.store.list_step_runs(status="running")):
                raise WorkflowError(
                    f"{workflow_id} has a step marked running; call recover() at start-up before running steps"
                )
            self._ensure_integrity(workflow)
            self._advance(workflow, spec)
        raise WorkflowError(f"{workflow_id} did not settle within {_MAX_ITERATIONS} iterations")

    # ------------------------------------------------------------------ internals

    def _ensure_integrity(self, workflow: WorkflowRecord) -> None:
        report = verify_workflow(self.store, self.definition, workflow.workflow_id)
        if not report.ok:
            with self.store.transaction() as tx:
                tx.append_event(
                    "integrity.violation", workflow_id=workflow.workflow_id, actor=ORCHESTRATOR,
                    data={"detected_by": "engine", "problems": list(report.problems)[:20]},
                )
            raise IntegrityViolation(workflow.workflow_id, list(report.problems))

    def _notify(self, event_type: str, workflow_id: str, data: dict[str, Any]) -> None:
        if self.observer is None:
            return
        try:
            self.observer(event_type, workflow_id, dict(data))
        except Exception as exc:  # noqa: BLE001 - a progress display must never break a step
            logger.warning("progress observer failed (%s); the step continues", type(exc).__name__)

    def _advance(self, workflow: WorkflowRecord, spec: StepSpec) -> None:
        context = _StoreStepContext(self.store, workflow, self._notify)
        failures = self.store.count_failed_attempts(
            workflow.workflow_id, workflow.revision, workflow.retry_epoch, workflow.state
        )
        if failures >= self.max_attempts:
            last_error = self.store.last_step_error(
                workflow.workflow_id, workflow.revision, workflow.retry_epoch, workflow.state
            ) or "unknown error"
            outcome = spec.on_exhausted(context, last_error)
            if outcome.label != "exhausted":
                raise WorkflowError(f"step {spec.state}: on_exhausted must return the 'exhausted' label")
            envelopes = self._validate(workflow, spec, outcome)
            self._commit(workflow, spec, outcome, envelopes, run=None, extra_events=(
                ("step.exhausted", {"state": str(spec.state), "attempts": failures, "last_error": last_error[:_ERROR_LIMIT],
                                    "revision": workflow.revision}),
            ))
            logger.warning("%s: step %s exhausted after %d attempt(s)", workflow.workflow_id, spec.state, failures)
            return

        with self.store.transaction() as tx:
            run = tx.insert_step_run(workflow=workflow, attempt=failures + 1)
            tx.insert_message(self._envelope(
                workflow, TaskAssignment(task=spec.task, step_state=str(spec.state), attempt=run.attempt),  # type: ignore[arg-type]
                sender=ORCHESTRATOR, recipient=spec.agent,
            ))
            tx.append_event(
                "step.started", workflow_id=workflow.workflow_id, actor=ORCHESTRATOR,
                data={"run_id": run.run_id, "state": str(spec.state), "attempt": run.attempt,
                      "agent": principal_key(spec.agent), "revision": workflow.revision},
            )
        self._notify("step.started", workflow.workflow_id, {
            "run_id": run.run_id, "state": str(spec.state), "attempt": run.attempt,
            "max_attempts": self.max_attempts, "agent": principal_key(spec.agent), "revision": workflow.revision,
        })

        context.run = run
        # Agent work happens here, outside any transaction. BaseException (a real crash,
        # KeyboardInterrupt, SystemExit) deliberately propagates and leaves the run 'running'.
        try:
            outcome = spec.run(context)
            if outcome.label == "exhausted":
                raise StepOutputError("a step may not report itself as exhausted")
            envelopes = self._validate(workflow, spec, outcome)
        except (StepOutputError, ValidationError, ContractViolation) as exc:
            self._record_failure(workflow, run, "step.output_rejected", exc)
            return
        except Exception as exc:  # noqa: BLE001 - any agent failure is a failed attempt, never a crash
            self._record_failure(workflow, run, "step.failed", exc)
            return

        try:
            self._commit(workflow, spec, outcome, envelopes, run=run)
        except Exception as exc:  # noqa: BLE001 - the transaction rolled back; record the attempt
            self._record_failure(workflow, run, "step.failed", exc, stage="commit")

    def _validate(self, workflow: WorkflowRecord, spec: StepSpec, outcome: StepOutcome) -> list[MessageEnvelope]:
        if not isinstance(outcome, StepOutcome):
            raise StepOutputError(f"step {spec.state} returned {type(outcome).__name__}, not a StepOutcome")
        if outcome.label not in spec.outcome_actions:
            raise StepOutputError(f"step {spec.state} returned unknown outcome {outcome.label!r}")
        new_artifacts: dict[str, NewArtifact] = {}
        for artifact in outcome.artifacts:
            kind = getattr(artifact.content, "artifact_kind", None)
            if kind not in spec.allowed_artifact_kinds:
                raise StepOutputError(f"step {spec.state} may not produce {kind!r} artifacts")
            if artifact.producer not in (spec.agent, ORCHESTRATOR):
                raise StepOutputError(f"step {spec.state} may not author artifacts as {artifact.producer!r}")
            if artifact.artifact_id in new_artifacts:
                raise StepOutputError(f"duplicate artifact ID {artifact.artifact_id}")
            new_artifacts[artifact.artifact_id] = artifact
        envelopes = []
        for message in outcome.messages:
            message_type = getattr(message.payload, "message_type", None)
            if message_type not in spec.allowed_message_types:
                raise StepOutputError(f"step {spec.state} may not send {message_type!r} messages")
            if message.sender not in (spec.agent, ORCHESTRATOR):
                raise StepOutputError(f"step {spec.state} may not send messages as {message.sender!r}")
            envelopes.append(self._envelope(  # routing rules are validated here
                workflow, message.payload, sender=message.sender, recipient=message.recipient,
                correlation_id=message.correlation_id,
            ))
        for holder in [a.content for a in outcome.artifacts] + [m.payload for m in outcome.messages]:
            for ref in iter_artifact_refs(holder):
                self._check_ref(workflow, ref, new_artifacts)
        return envelopes

    def _check_ref(self, workflow: WorkflowRecord, ref: Any, new_artifacts: Mapping[str, NewArtifact]) -> None:
        if ref.artifact_id in new_artifacts:
            artifact = new_artifacts[ref.artifact_id]
            if artifact.sha256 != ref.sha256 or artifact.content.artifact_kind != ref.artifact_kind:
                raise StepOutputError(f"reference to new artifact {ref.artifact_id} does not match its content")
            return
        try:
            stored = self.store.get_artifact(ref.artifact_id)
        except UnknownRecordError as exc:
            raise StepOutputError(f"reference to unknown artifact {ref.artifact_id}") from exc
        if stored.workflow_id != workflow.workflow_id or stored.sha256 != ref.sha256 or stored.artifact_kind != ref.artifact_kind:
            raise StepOutputError(f"reference to artifact {ref.artifact_id} does not match the stored artifact")

    def _envelope(
        self, workflow: WorkflowRecord, payload: Any, *, sender: Any, recipient: Any, correlation_id: str | None = None
    ) -> MessageEnvelope:
        return MessageEnvelope(
            message_id=new_id("MSG"), workflow_id=workflow.workflow_id, revision=workflow.revision,
            correlation_id=correlation_id, sender=sender, recipient=recipient,
            created_at=self.store.clock(), payload=payload,
        )

    def _commit(
        self,
        workflow: WorkflowRecord,
        spec: StepSpec,
        outcome: StepOutcome,
        envelopes: list[MessageEnvelope],
        *,
        run: StepRun | None,
        extra_events: tuple[tuple[str, dict[str, Any]], ...] = (),
    ) -> None:
        action = spec.outcome_actions[outcome.label]
        with self.store.transaction() as tx:
            for artifact in outcome.artifacts:
                tx.insert_artifact(
                    artifact_id=artifact.artifact_id, workflow_id=workflow.workflow_id, revision=workflow.revision,
                    content=artifact.content, producer=artifact.producer,
                )
            for envelope in envelopes:
                tx.insert_message(envelope)
            for event_type, data in (*outcome.events, *extra_events):
                tx.append_event(event_type, workflow_id=workflow.workflow_id, actor=ORCHESTRATOR, data=data)
            if run is not None:
                tx.finish_step_run(run.run_id, status="succeeded")
                tx.append_event(
                    "step.succeeded", workflow_id=workflow.workflow_id, actor=ORCHESTRATOR,
                    data={"run_id": run.run_id, "state": str(spec.state), "outcome": outcome.label,
                          "attempt": run.attempt, "revision": workflow.revision},
                )
            updated = apply_transition(tx, self.definition, self.staff, workflow, action=action, actor=ORCHESTRATOR)
        logger.info("%s: %s -> %s (%s)", workflow.workflow_id, workflow.state, action, outcome.label)
        if run is not None:
            self._notify("step.succeeded", workflow.workflow_id, {
                "run_id": run.run_id, "state": str(spec.state), "outcome": outcome.label, "attempt": run.attempt,
                "revision": workflow.revision, "to": str(updated.state),
            })
        else:
            for event_type, data in extra_events:
                self._notify(event_type, workflow.workflow_id, {**data, "to": str(updated.state)})

    def _record_failure(
        self, workflow: WorkflowRecord, run: StepRun, event_type: str, exc: BaseException, *, stage: str = "work"
    ) -> None:
        error = describe_error(exc)
        logger.warning("%s: step %s attempt %d failed (%s): %s",
                       workflow.workflow_id, workflow.state, run.attempt, stage, error)
        data = {"run_id": run.run_id, "state": str(workflow.state), "attempt": run.attempt, "stage": stage,
                "error": error, "revision": workflow.revision}
        with self.store.transaction() as tx:
            tx.finish_step_run(run.run_id, status="failed", error=error)
            tx.append_event(event_type, workflow_id=workflow.workflow_id, actor=ORCHESTRATOR, data=data)
        self._notify(event_type, workflow.workflow_id, {**data, "max_attempts": self.max_attempts})
