"""Opt-in: the operational CLI driving the real local model end to end (pytest -m ollama -s).

PRP-0001 goes through ``opslab submit``/``run``/``review``/``decide`` with the real
qwen3:8b agents. A deterministic fallback FAILS this test: it must prove that the CLI drives
genuine model work, and that the outputs are labelled as such. It skips when Ollama or the
model is unavailable. About 80 seconds.
"""

from __future__ import annotations

import time

import pytest
from cli_harness import PRP1, CliHarness, reset_cli_logging

from ops_lab.config import Settings
from ops_lab.llm import check_ollama

pytestmark = pytest.mark.ollama


@pytest.fixture(autouse=True)
def _reset_logging():
    yield
    reset_cli_logging()


def test_cli_runs_a_real_model_workflow_through_both_human_gates(tmp_path, capsys) -> None:
    settings = Settings.from_env()
    status = check_ollama(settings)
    if not status.ready:
        pytest.skip(f"local model not available: {status.problem}")
    cli = CliHarness(tmp_path / "live.db", capsys, real_model=True)

    assert cli("submit", PRP1, "--as", "STF-001").code == 0
    started = time.perf_counter()
    run = cli("run", "--quiet")
    elapsed = time.perf_counter() - started
    outcomes = [e.data["outcome"] for e in cli.events("WF-0001") if e.event_type == "agent.run"]
    print(f"\n[live cli] {cli.state()} after {elapsed:.1f} s; agent outcomes {outcomes}")
    assert run.code == 0
    assert outcomes == ["model", "model", "model"], "a fallback or error is not genuine model work"
    assert cli.state() == "awaiting_risk_review"

    findings = cli("findings", "WF-0001").flat
    assert findings.count(f"[MODEL OUTPUT by {settings.ollama_model}]") == 3
    assert "DETERMINISTIC FALLBACK" not in findings and "NOT VERIFIED" not in findings

    sha = cli.package_sha()
    risk = cli("decide", "WF-0001", "--as", "STF-003", "--checkpoint", "risk_review", "--decision",
               "accept_with_conditions", "--condition", "Redesign the identity change before planning",
               "--rationale", "The findings are evidenced and the severities are proportionate.",
               "--package-sha256", sha, "--yes")
    assert risk.code == 0, risk.flat
    approve = cli("decide", "WF-0001", "--as", "STF-002", "--checkpoint", "business_decision", "--decision", "approve",
                  "--rationale", "Plan the changes with the risk conditions attached.",
                  "--package-sha256", cli.package_sha(), "--yes")
    assert approve.code == 0, approve.flat
    assert cli.state() == "approved_for_planning"
    assert cli("verify").code == 0
