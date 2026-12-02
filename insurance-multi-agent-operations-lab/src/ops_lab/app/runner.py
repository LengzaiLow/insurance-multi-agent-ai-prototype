"""Running agent steps safely: one runner per database, recovery first, never without a ready model.

**Why a lock.** ``engine.recover()`` marks every step run still recorded as ``running`` as
``abandoned``. That is only correct if no other process is working on one of those steps.
So every runner takes an operating-system lock on ``<database>.runner.lock`` before it
recovers or runs anything, and holds it until it stops. The operating system releases the
lock when the process ends, even if it crashes, so a stale lock can never block the next
runner. A second ``opslab run`` while one is active is refused (``RunnerBusyError``), and
the step the first runner is working on is never wrongly marked abandoned.

**Why the model check.** If Ollama is down, each attempt would fail and use up the step's
attempt budget, so workflows would land in ``*_failed`` for an infrastructure reason. The
runner checks the local model first and starts no step when it is not ready.

**Interruptions (Ctrl+C).** The step in progress is not committed: the engine writes a
step's outputs in one transaction at the end. The runner still holds the lock, so it calls
``recover()`` immediately. The interrupted attempt is recorded as ``abandoned``, which
counts as one attempt, and the next run starts the step again from its stored inputs.

**Background runs (M5).** A web page must not run the agents inside its own request: Streamlit
stops and reruns page scripts by raising ``BaseException``s, which would tear a step down
mid-way. ``start_background_run`` instead starts the existing runner (``python -m ops_lab run``)
as a separate, detached process with ``--wait-lock``. It is the same lock, the same recovery
and the same model check, and the run survives page reloads and even a portal restart.
Progress is read back from the events it commits.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO

from ops_lab.app.context import LabApp
from ops_lab.app.errors import InputError, RunnerBusyError
from ops_lab.config import PROJECT_ROOT
from ops_lab.ids import iso, utc_now
from ops_lab.llm import OllamaStatus
from ops_lab.store import StepRun, WorkflowRecord
from ops_lab.workflows import WorkflowError
from ops_lab.workflows.engine import StepObserver, describe_error

_LOCK_OFFSET = 4096  # lock a byte past the text, so the holder's details stay readable on Windows


class RunnerLock:
    """An exclusive, crash-safe lock: one runner per database file."""

    def __init__(self, db_path: Path | str) -> None:
        self.path = Path(f"{db_path}.runner.lock")
        self._file: IO[bytes] | None = None

    def acquire(self, *, wait: float = 0.0) -> None:
        """Take the lock, retrying for up to ``wait`` seconds if another process holds it."""
        deadline = time.monotonic() + max(0.0, wait)
        while True:
            try:
                self._acquire_once()
                return
            except RunnerBusyError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.2)

    def _acquire_once(self) -> None:
        if self._file is not None:
            raise RuntimeError("this RunnerLock is already held")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch(exist_ok=True)
        handle = open(self.path, "r+b")  # noqa: SIM115 - held open for the lifetime of the lock
        try:
            _lock(handle)
        except OSError:
            handle.close()
            holder = self.holder()
            raise RunnerBusyError(
                "another runner is already processing workflows in this database"
                + (f" ({holder})" if holder else ""),
                hint="wait for it to finish, or stop it with Ctrl+C in its window, then run again",
            ) from None
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid {os.getpid()} since {iso(utc_now())}".encode("ascii"))
        handle.flush()
        self._file = handle

    def release(self) -> None:
        handle, self._file = self._file, None
        if handle is None:
            return
        try:
            handle.seek(0)
            handle.truncate()
            handle.flush()
            _unlock(handle)
        finally:
            handle.close()

    def holder(self) -> str | None:
        try:
            text = self.path.read_bytes()[:200].decode("ascii", "replace").strip()
        except OSError:
            return None
        return text or None

    def __enter__(self) -> RunnerLock:
        self.acquire()
        return self

    def __exit__(self, *_: object) -> None:
        self.release()


if sys.platform == "win32":  # pragma: no cover - exercised on Windows only
    import msvcrt

    def _lock(handle: IO[bytes]) -> None:
        handle.seek(_LOCK_OFFSET)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

    def _unlock(handle: IO[bytes]) -> None:
        handle.seek(_LOCK_OFFSET)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)

else:  # pragma: no cover - exercised on POSIX only
    import fcntl

    def _lock(handle: IO[bytes]) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(handle: IO[bytes]) -> None:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


# ---------------------------------------------------------------------- running


@dataclass(frozen=True)
class RunOutcome:
    workflow_id: str
    state_before: str
    state_after: str
    error: str | None = None  # audit-safe description when the runner could not advance it


@dataclass(frozen=True)
class RunReport:
    recovered: tuple[StepRun, ...] = ()
    outcomes: tuple[RunOutcome, ...] = ()
    pending: tuple[str, ...] = ()  # workflows that needed the agents
    model: OllamaStatus | None = None  # None when no workflow needed the model
    not_runnable: tuple[tuple[str, str], ...] = ()  # (workflow_id, state) asked for but waiting for a human

    @property
    def model_unavailable(self) -> bool:
        return self.model is not None and not self.model.ready


def _select(app: LabApp, workflow_ids: Iterable[str] | None) -> tuple[list[WorkflowRecord], list[tuple[str, str]]]:
    automated = app.definition.automated_states
    if workflow_ids is None:
        return app.store.list_workflows(states=automated), []
    pending, not_runnable = [], []
    for workflow_id in workflow_ids:
        workflow = app.store.require_workflow(workflow_id)
        if workflow.state in automated:
            pending.append(workflow)
        else:
            not_runnable.append((workflow_id, workflow.state))
    return pending, not_runnable


def _advance_all(app: LabApp, engine, pending: list[WorkflowRecord]) -> list[RunOutcome]:
    outcomes = []
    for workflow in pending:
        try:
            after = engine.run_workflow(workflow.workflow_id)
            outcomes.append(RunOutcome(workflow.workflow_id, workflow.state, after.state))
        except WorkflowError as exc:  # integrity failure, or a step marked running by an unlocked process
            current = app.store.require_workflow(workflow.workflow_id)
            outcomes.append(RunOutcome(workflow.workflow_id, workflow.state, current.state, describe_error(exc)))
    return outcomes


def run_once(
    app: LabApp, *, workflow_ids: Iterable[str] | None = None, observer: StepObserver | None = None,
    wait_lock: float = 0.0,
) -> RunReport:
    """Recover interrupted steps, then advance every (or each named) automated workflow to its next stop."""
    lock = RunnerLock(app.settings.db_path)
    lock.acquire(wait=wait_lock)
    try:
        return _run_locked(app, workflow_ids, observer)
    finally:
        lock.release()


def _run_locked(app: LabApp, workflow_ids: Iterable[str] | None, observer: StepObserver | None) -> RunReport:
    engine = app.engine(observer)
    recovered = tuple(engine.recover())  # we hold the lock, so 'running' steps belong to dead processes
    pending, not_runnable = _select(app, workflow_ids)
    if not pending:
        return RunReport(recovered=recovered, not_runnable=tuple(not_runnable))
    status = app.llm_check(app.settings)
    ids = tuple(w.workflow_id for w in pending)
    if not status.ready:
        return RunReport(recovered=recovered, pending=ids, model=status, not_runnable=tuple(not_runnable))
    try:
        outcomes = _advance_all(app, engine, pending)
    except KeyboardInterrupt:
        engine.recover()  # we hold the lock, so the interrupted run is certainly not still working
        raise
    return RunReport(recovered, tuple(outcomes), ids, status, tuple(not_runnable))


@dataclass
class WatchState:
    cycles: int = 0
    reports: list[RunReport] = field(default_factory=list)


def watch(
    app: LabApp,
    *,
    interval: float,
    observer: StepObserver | None = None,
    on_cycle: Callable[[int, RunReport], None] | None = None,
    sleep: Callable[[float], None] = time.sleep,
    max_cycles: int | None = None,
) -> WatchState:
    """The long-running runner: recover once at start-up, then poll for automated work until stopped."""
    state = WatchState()
    with RunnerLock(app.settings.db_path):
        engine = app.engine(observer)
        recovered = tuple(engine.recover())
        while max_cycles is None or state.cycles < max_cycles:
            state.cycles += 1
            pending, _ = _select(app, None)
            report = RunReport(recovered=recovered)
            if pending:
                status = app.llm_check(app.settings)
                ids = tuple(w.workflow_id for w in pending)
                if status.ready:
                    try:
                        report = RunReport(recovered, tuple(_advance_all(app, engine, pending)), ids, status)
                    except KeyboardInterrupt:
                        engine.recover()
                        raise
                else:
                    report = RunReport(recovered, (), ids, status)
            recovered = ()
            state.reports.append(report)
            if on_cycle is not None:
                on_cycle(state.cycles, report)
            if max_cycles is not None and state.cycles >= max_cycles:
                break
            sleep(interval)
    return state


# ---------------------------------------------------------------------- activity and background runs (M5)


def runner_busy(db_path: Path | str) -> str | None:
    """The holder's details if a runner holds the lock now, otherwise ``None``.

    Text left in the lock file by a crashed runner is not trusted: the lock itself is tried. If it
    can be taken, it is released at once, and the stale text is cleared on release.
    """
    lock = RunnerLock(db_path)
    if lock.holder() is None:  # a runner writes its details as soon as it holds the lock
        return None
    try:
        lock.acquire()
    except RunnerBusyError:
        return lock.holder() or "another process"
    lock.release()
    return None


@dataclass(frozen=True)
class RunnerActivity:
    busy_holder: str | None  # a runner holds the lock right now
    running_steps: tuple[StepRun, ...]  # step runs recorded as running

    @property
    def active(self) -> bool:
        return self.busy_holder is not None

    @property
    def interrupted(self) -> tuple[StepRun, ...]:
        """Steps recorded as running while no runner holds the lock: their process stopped."""
        return () if self.active else self.running_steps


def runner_activity(app: LabApp) -> RunnerActivity:
    return RunnerActivity(runner_busy(app.settings.db_path), tuple(app.store.list_step_runs(status="running")))


_WORKFLOW_ID = re.compile(r"^WF-[0-9]{4,6}$")
_LAUNCHED: list[subprocess.Popen] = []  # kept so finished children are reaped, never waited on


@dataclass(frozen=True)
class BackgroundRun:
    pid: int
    log_path: Path
    command: tuple[str, ...]


def runner_command(db_path: Path | str, workflow_ids: Iterable[str] = (), *, wait_lock: float = 10.0) -> list[str]:
    ids = list(workflow_ids)
    for workflow_id in ids:
        if not _WORKFLOW_ID.fullmatch(workflow_id):
            raise InputError(f"{workflow_id!r} is not a workflow ID")
    return [sys.executable, "-m", "ops_lab", "run", *ids, "--db", str(db_path), "--quiet",
            "--wait-lock", f"{wait_lock:g}"]


def runner_log_dir(db_path: Path | str) -> Path:
    return Path(db_path).parent / "runner-logs"


def start_background_run(app: LabApp, workflow_ids: Iterable[str] = ()) -> BackgroundRun:
    """Start ``python -m ops_lab run`` detached from the caller; its output goes to a log file.

    The log holds the runner's progress lines: metadata only, never model or document text.
    """
    command = runner_command(app.settings.db_path, workflow_ids)
    log_dir = runner_log_dir(app.settings.db_path)
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"run-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex[:6]}.log"
    options: dict = {"cwd": str(PROJECT_ROOT), "stdin": subprocess.DEVNULL}
    if sys.platform == "win32":  # pragma: no cover - platform specific
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.CREATE_NO_WINDOW
    else:  # pragma: no cover - platform specific
        options["start_new_session"] = True
    with open(log_path, "wb") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, **options)  # noqa: S603
    _LAUNCHED[:] = [p for p in _LAUNCHED if p.poll() is None] + [process]
    return BackgroundRun(process.pid, log_path, tuple(command))


def latest_runner_log(db_path: Path | str, *, max_chars: int = 4000) -> tuple[Path, str] | None:
    logs = sorted(runner_log_dir(db_path).glob("run-*.log"))
    if not logs:
        return None
    text = logs[-1].read_bytes()[-max_chars:].decode("ascii", "replace")
    return logs[-1], text
