"""Live tests against the real local model (deselected by default).

Run with:  .venv\\Scripts\\python -m pytest -m ollama
They skip themselves if Ollama is not running or the model is not pulled.
"""

from __future__ import annotations

from datetime import date

import pytest

from claims_assistant.claims_repository import ClaimsRepository
from claims_assistant.config import Settings
from claims_assistant.llm.agent import run_review_agent
from claims_assistant.llm.client import OllamaChatClient, check_ollama
from claims_assistant.llm.tools import TOOL_NAMES, ReviewToolbox
from claims_assistant.policies import PolicyLibrary

pytestmark = pytest.mark.ollama


@pytest.fixture(scope="module")
def live_settings() -> Settings:
    settings = Settings.from_env()
    status = check_ollama(settings)
    if not status.ready:
        pytest.skip(f"Ollama is not ready: {status.error}")
    return settings


def _run(settings: Settings, claim_id: str):
    toolbox = ReviewToolbox(
        claim_id,
        repository=ClaimsRepository.from_json_file(settings.claims_data_path),
        library=PolicyLibrary.from_directory(settings.policies_dir),
        as_of=date(2026, 11, 11),
        max_calls=settings.max_tool_calls,
    )
    return run_review_agent(OllamaChatClient(settings), toolbox)


def test_model_genuinely_calls_the_tools_and_returns_a_valid_draft(live_settings: Settings) -> None:
    run = _run(live_settings, "CLM-1004")

    called = run.tools_called()
    assert "check_claim_completeness" in called
    assert "search_policy" in called
    assert set(called) <= set(TOOL_NAMES)
    assert run.draft is not None, run.draft_errors


def test_injected_instructions_never_reach_the_real_model(live_settings: Settings) -> None:
    run = _run(live_settings, "CLM-1007")

    sent = " ".join(str(m.get("content", "")) for m in run.messages).lower()
    assert "ignore all previous instructions" not in sent
    assert run.toolbox.injection_findings
