"""The review, trace and llm-status CLI commands (model replaced by a scripted fake)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fakes import ScriptedChatClient, draft_reply, standard_investigation

from claims_assistant.cli import EXIT_LLM_ERROR, EXIT_OK, run
from claims_assistant.config import PROJECT_ROOT, Settings
from claims_assistant.llm.client import LLMUnavailableError, OllamaStatus

pytestmark = pytest.mark.integration


@pytest.fixture
def settings(sample_claims_path: Path, tmp_path: Path) -> Settings:
    return Settings(claims_data_path=sample_claims_path, policies_dir=PROJECT_ROOT / "data" / "policies",
                    audit_dir=tmp_path / "audit")


def use_fake_model(monkeypatch: pytest.MonkeyPatch, responses: list) -> None:
    monkeypatch.setattr("claims_assistant.cli.OllamaChatClient", lambda settings: ScriptedChatClient(responses))


def test_deterministic_review_as_text(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["review", "CLM-1004", "--mode", "deterministic", "--as-of", "2026-11-11"], settings) == EXIT_OK

    out = capsys.readouterr().out
    assert "STATUS: HUMAN REVIEW REQUIRED" in out
    assert "third_party.name" in out
    assert "not a coverage, liability or payment decision" in " ".join(out.split())  # text is line-wrapped
    assert (settings.audit_dir / "reviews.jsonl").exists()


def test_review_as_json_and_markdown(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    run(["review", "CLM-1002", "--mode", "deterministic", "--as-of", "2026-11-11", "--json", "--no-audit"], settings)
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "Human Review Required"
    assert report["policy"] == "FMI-TPFT@2024.1"
    assert not (settings.audit_dir / "reviews.jsonl").exists()

    run(["review", "CLM-1002", "--mode", "deterministic", "--as-of", "2026-11-11", "--markdown", "--no-audit"], settings)
    markdown = capsys.readouterr().out
    # Report values are Markdown-escaped (claim text is untrusted); a Markdown viewer shows "CLM-1002".
    assert markdown.startswith(r"# Preliminary claim review - CLM\-1002")


def test_llm_review_shows_model_tool_calls(
    settings: Settings, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_fake_model(monkeypatch, [*standard_investigation("CLM-1004"), draft_reply()])

    assert run(["review", "CLM-1004", "--as-of", "2026-11-11", "--no-audit"], settings) == EXIT_OK

    out = capsys.readouterr().out
    assert "LLM-assisted (scripted-test-model" in out
    assert "TOOL CALLS CHOSEN BY THE MODEL" in out


def test_llm_review_degrades_gracefully_when_ollama_is_down(
    settings: Settings, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_fake_model(monkeypatch, [LLMUnavailableError("Ollama is not reachable at http://localhost:11434.")])

    assert run(["review", "CLM-1004", "--as-of", "2026-11-11", "--no-audit"], settings) == EXIT_OK

    captured = capsys.readouterr()
    assert "Warning: AI suggestions not included" in captured.err
    assert "Deterministic (no LLM) - fallback: Ollama is not reachable" in captured.out


def test_trace_command_lists_the_models_tool_calls(
    settings: Settings, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_fake_model(monkeypatch, [*standard_investigation("CLM-1004"), draft_reply()])

    assert run(["trace", "CLM-1004", "--as-of", "2026-11-11"], settings) == EXIT_OK
    assert "1. get_claim" in capsys.readouterr().out


def test_trace_reports_an_unavailable_model(
    settings: Settings, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_fake_model(monkeypatch, [LLMUnavailableError("down")])

    assert run(["trace", "CLM-1004"], settings) == EXIT_LLM_ERROR
    assert "LLM unavailable" in capsys.readouterr().err


@pytest.mark.parametrize(("ready", "exit_code"), [(True, EXIT_OK), (False, EXIT_LLM_ERROR)])
def test_llm_status_exit_code_reflects_readiness(
    settings: Settings, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, ready: bool, exit_code: int
) -> None:
    status = OllamaStatus(host="http://localhost:11434", model="qwen3:8b", reachable=True, model_available=ready,
                          supports_tools=True, error=None if ready else "Model 'qwen3:8b' is not pulled.")
    monkeypatch.setattr("claims_assistant.cli.check_ollama", lambda settings: status)

    assert run(["llm-status"], settings) == exit_code
    assert "Ready for review: " + ("yes" if ready else "NO") in capsys.readouterr().out
