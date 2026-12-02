"""Benchmark integrity and the evaluation runner (with a simulated model)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fakes import AdaptiveFakeClient

from claims_assistant.claims_repository import ClaimsRepository
from claims_assistant.config import PROJECT_ROOT, Settings
from claims_assistant.evaluation.benchmark import load_benchmark
from claims_assistant.evaluation.runner import run_evaluation, write_results
from claims_assistant.llm.client import OllamaStatus
from claims_assistant.policies import PolicyLibrary, policy_key_for_claim
from claims_assistant.validation import MISSING_STATUSES, FieldStatus, validate_claim

pytestmark = pytest.mark.integration

POLICIES_DIR = PROJECT_ROOT / "data" / "policies"


@pytest.fixture(scope="module")
def library() -> PolicyLibrary:
    return PolicyLibrary.from_directory(POLICIES_DIR)


def test_benchmark_covers_every_sample_claim(sample_repository: ClaimsRepository) -> None:
    assert [case.claim_id for case in load_benchmark().cases] == sample_repository.claim_ids()


def test_benchmark_labels_agree_with_the_data(sample_repository: ClaimsRepository, library: PolicyLibrary) -> None:
    benchmark = load_benchmark()
    for case in benchmark.cases:
        record = sample_repository.get(case.claim_id)
        report = validate_claim(record, as_of=benchmark.as_of)
        missing = {f.field_path for f in report.findings if f.status in MISSING_STATUSES}
        invalid = {f.field_path for f in report.findings if f.status is FieldStatus.INVALID}
        assert set(case.expected_missing) == missing, case.claim_id
        assert set(case.expected_invalid) == invalid, case.claim_id
        for citation_id in case.relevant_sections:
            clause = library.get_clause(citation_id)  # raises if the label points nowhere
            assert (clause.product_id, clause.version) == policy_key_for_claim(record), case.claim_id


@pytest.fixture
def settings(sample_claims_path: Path, tmp_path: Path) -> Settings:
    return Settings(claims_data_path=sample_claims_path, policies_dir=POLICIES_DIR, audit_dir=tmp_path / "audit")


def test_runner_produces_metrics_for_every_condition(settings: Settings, tmp_path: Path) -> None:
    results = run_evaluation(
        settings, limit=4, consistency_runs=2, client_factory=lambda s: AdaptiveFakeClient(),
    )

    deterministic = results["conditions"]["deterministic"]["summary"]
    assert deterministic["cases"] == 4
    assert deterministic["missing_fields"]["recall"] == 1.0 and deterministic["missing_fields"]["precision"] == 1.0
    assert deterministic["status_always_human_review_required"]

    llm = results["conditions"]["llm"]["summary"]
    assert llm["llm"]["llm_assisted_reports"] == 4
    assert llm["llm"]["cases_calling_completeness_check"] == 4
    assert llm["final_content_with_decision_language"] == 0

    llm_only = results["conditions"]["llm_only"]["summary"]
    # The fake always answers "claimant.phone", so it is right only for CLM-1003 among the first 4 claims.
    assert llm_only["missing_fields"]["tp"] == 1

    assert results["consistency"]["summary"]["status_always_human_review_required"]
    assert results["retrieval_query_set"]["queries"] == 29
    assert results["meta"]["simulated_model"] is True

    json_path, md_path = write_results(results, tmp_path / "out")
    assert json.loads(json_path.read_text(encoding="utf-8"))["meta"]["cases"] == 4
    summary = md_path.read_text(encoding="utf-8")
    assert "# Evaluation results" in summary and "Simulated model" in summary


def test_llm_conditions_are_skipped_when_ollama_is_not_ready(
    settings: Settings, monkeypatch: pytest.MonkeyPatch
) -> None:
    down = OllamaStatus(host="http://localhost:11434", model="qwen3:8b", reachable=False, error="Ollama is not reachable")
    monkeypatch.setattr("claims_assistant.evaluation.runner.check_ollama", lambda settings: down)

    results = run_evaluation(settings, limit=2)

    assert set(results["conditions"]) == {"deterministic"}
    assert results["skipped"] == {"llm": "Ollama is not reachable", "llm_only": "Ollama is not reachable"}


def test_unknown_condition_is_rejected(settings: Settings) -> None:
    with pytest.raises(ValueError):
        run_evaluation(settings, conditions=["vibes"])
