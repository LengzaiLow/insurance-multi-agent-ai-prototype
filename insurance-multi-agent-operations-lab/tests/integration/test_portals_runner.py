"""The portals' background runner: a real, separate ``python -m ops_lab run`` process.

These tests start the real process. The model host points at a closed port, so no test
needs Ollama, and no inference can happen.
"""

from __future__ import annotations

import threading

import pytest
from fakes import PROPOSAL_PATH

from ops_lab.app import LabApp, acting_as, actions, runner
from ops_lab.app.runner import RunnerLock, start_background_run

pytestmark = pytest.mark.integration


@pytest.fixture
def app(tmp_path, monkeypatch):
    monkeypatch.setenv("OPSLAB_OLLAMA_HOST", "http://127.0.0.1:9")  # inherited by the child: never a model
    monkeypatch.setenv("OPSLAB_LOG_LEVEL", "WARNING")
    lab = LabApp.open(db_path=tmp_path / "var" / "opslab.db")
    yield lab
    lab.close()


def wait_for_child(started: runner.BackgroundRun) -> tuple[int, str]:
    [process] = [p for p in runner._LAUNCHED if p.pid == started.pid]
    code = process.wait(timeout=120)
    return code, started.log_path.read_bytes().decode("ascii", "replace")


def test_the_background_runner_is_a_separate_process_with_a_log(app) -> None:
    started = start_background_run(app)
    code, log = wait_for_child(started)
    assert code == 0 and "Nothing to run" in log
    assert started.log_path.parent.name == "runner-logs"
    assert runner.latest_runner_log(app.settings.db_path)[1] == log


def test_it_starts_no_step_when_the_model_is_unavailable(app) -> None:
    workflow = actions.submit(app, PROPOSAL_PATH, acting_as(app.staff, "STF-001")).workflow
    code, log = wait_for_child(start_background_run(app, [workflow.workflow_id]))
    assert code == 2 and "NOT RUN" in log and "no attempt was used up" in log
    assert app.store.list_step_runs(workflow.workflow_id) == []


def test_it_waits_for_a_runner_that_is_finishing(app) -> None:
    lock = RunnerLock(app.settings.db_path)
    lock.acquire()
    threading.Timer(1.5, lock.release).start()  # another runner finishes shortly after the click
    code, log = wait_for_child(start_background_run(app))
    assert code == 0 and "Nothing to run" in log and "RUNNER BUSY" not in log
