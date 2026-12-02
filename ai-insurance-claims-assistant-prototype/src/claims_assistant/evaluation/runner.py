"""Run the evaluation experiments and collect reproducible, honest metrics.

Conditions (each over every benchmark case):

* ``deterministic`` - the rules-only pipeline (validator + standard retrieval + templates).
* ``llm``           - the full architecture: tool-calling agent + guardrails + deterministic sections.
* ``llm_only``      - ablation: the model alone identifies missing/invalid fields (no validator).
* consistency       - optional repeated ``llm`` runs at a higher temperature with different
  seeds, measuring how much the model's retrieval and citations vary between runs.

Plus the labelled retrieval query set (Recall@k of the keyword retriever).

Every result file records the environment: model digest, settings, prompt version, Ollama
version, Python version, GPU, git commit and SHA-256 hashes of the data files.
"""

from __future__ import annotations

import hashlib
import json
import logging
import platform
import subprocess
import time
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any

from claims_assistant.claims_repository import ClaimsRepository
from claims_assistant.config import PROJECT_ROOT, Settings
from claims_assistant.evaluation.benchmark import Benchmark, BenchmarkCase, load_benchmark, load_query_set
from claims_assistant.evaluation.llm_only import llm_only_findings
from claims_assistant.evaluation.summary import render_summary
from claims_assistant.evaluation.metrics import (
    PRF,
    jaccard,
    maximum,
    mean,
    median,
    micro,
    precision_of,
    prf,
    recall_at_k,
)
from claims_assistant.llm.client import ChatClient, LLMError, OllamaChatClient, OllamaStatus, check_ollama
from claims_assistant.llm.prompts import PROMPT_VERSION
from claims_assistant.policies import PolicyLibrary, PolicyRetriever
from claims_assistant.reporting.schema import ClaimReviewReport
from claims_assistant.review import ReviewService
from claims_assistant.safety import decision_language_in

logger = logging.getLogger(__name__)

CONDITIONS = ("deterministic", "llm", "llm_only")
REQUIRED_TOOLS = ("check_claim_completeness", "search_policy")

Progress = Callable[[str], None]


def run_evaluation(
    settings: Settings,
    *,
    conditions: Sequence[str] = CONDITIONS,
    consistency_runs: int = 0,
    consistency_temperature: float = 0.6,
    limit: int | None = None,
    benchmark: Benchmark | None = None,
    client_factory: Callable[[Settings], ChatClient] | None = None,
    repository: ClaimsRepository | None = None,
    library: PolicyLibrary | None = None,
    progress: Progress | None = None,
) -> dict[str, Any]:
    unknown = set(conditions) - set(CONDITIONS)
    if unknown:
        raise ValueError(f"unknown condition(s): {', '.join(sorted(unknown))}")
    say = progress or (lambda message: None)
    benchmark = benchmark or load_benchmark()
    cases = benchmark.cases[:limit] if limit else benchmark.cases
    repository = repository or ClaimsRepository.from_json_file(settings.claims_data_path)
    library = library or PolicyLibrary.from_directory(settings.policies_dir)

    needs_llm = any(c in ("llm", "llm_only") for c in conditions) or consistency_runs > 1
    status = check_ollama(settings) if needs_llm and client_factory is None else None
    factory = client_factory or (lambda s: OllamaChatClient(s))
    llm_ready = client_factory is not None or (status is not None and status.ready)

    started = time.perf_counter()
    results: dict[str, Any] = {
        "meta": environment_info(settings, status, benchmark, len(cases), client_factory is not None),
        "retrieval_query_set": evaluate_query_set(library),
        "conditions": {},
        "skipped": {},
    }
    for condition in conditions:
        if condition != "deterministic" and not llm_ready:
            results["skipped"][condition] = status.error if status else "LLM not available"
            say(f"Skipping {condition}: {results['skipped'][condition]}")
            continue
        records = []
        for number, case in enumerate(cases, start=1):
            say(f"[{condition}] {number}/{len(cases)} {case.claim_id}")
            if condition == "llm_only":
                records.append(_run_llm_only_case(case, repository, settings, factory, benchmark))
            else:
                records.append(_run_review_case(condition, case, repository, library, settings, factory, benchmark))
        results["conditions"][condition] = {"cases": records, "summary": summarise(condition, records)}

    if consistency_runs > 1:
        if llm_ready:
            results["consistency"] = run_consistency(
                cases, repository, library, settings, factory, benchmark,
                runs=consistency_runs, temperature=consistency_temperature, say=say,
            )
        else:
            results["skipped"]["consistency"] = status.error if status else "LLM not available"

    results["meta"]["duration_s"] = round(time.perf_counter() - started, 1)
    return results


# --------------------------------------------------------------------------
# Per-case runs
# --------------------------------------------------------------------------


def _review(
    mode: str, case: BenchmarkCase, repository: ClaimsRepository, library: PolicyLibrary,
    settings: Settings, factory: Callable[[Settings], ChatClient], benchmark: Benchmark,
) -> tuple[ClaimReviewReport, float]:
    service = ReviewService(settings, repository=repository, library=library,
                            client_factory=lambda: factory(settings), audit_log=None)
    started = time.perf_counter()
    report = service.review(case.claim_id, mode=mode, as_of=benchmark.as_of, audit=False)
    return report, (time.perf_counter() - started) * 1000


def _run_review_case(
    condition: str, case: BenchmarkCase, repository: ClaimsRepository, library: PolicyLibrary,
    settings: Settings, factory: Callable[[Settings], ChatClient], benchmark: Benchmark,
) -> dict[str, Any]:
    report, latency_ms = _review(condition, case, repository, library, settings, factory, benchmark)
    predicted_missing = [issue.field_path for issue in report.missing_information]
    predicted_invalid = [issue.field_path for issue in report.invalid_information]
    retrieved_all = [extract.citation_id for extract in report.policy_extracts]
    retrieved_model = [e.citation_id for e in report.policy_extracts if e.retrieved_by == "model_search"]
    relevant = set(case.relevant_sections)
    observation_citations = [c for observation in report.observations for c in observation.citations]
    content = [report.summary, *(o.statement for o in report.observations),
               *(f"{q.question} {q.reason}" for q in report.follow_up_questions),
               *(u.text for u in report.uncertainties), *(s.text for s in report.recommended_next_steps)]
    tool_calls = report.generation.tool_calls
    return {
        "claim_id": case.claim_id,
        "status": report.status,
        "mode": report.generation.mode,
        "fallback_reason": report.generation.fallback_reason,
        "latency_ms": round(latency_ms, 1),
        "llm_time_ms": report.generation.llm_time_ms,
        "llm_calls": report.generation.llm_calls,
        "missing": prf(predicted_missing, case.expected_missing).as_dict(),
        "invalid": prf(predicted_invalid, case.expected_invalid).as_dict(),
        "problem_fields": prf([*predicted_missing, *predicted_invalid],
                              [*case.expected_missing, *case.expected_invalid]).as_dict(),
        "relevant_sections": sorted(relevant),
        "retrieved_all": retrieved_all,
        "retrieved_model": retrieved_model,
        "recall_all": recall_at_k(retrieved_all, relevant),
        "recall_model": recall_at_k(retrieved_model, relevant) if condition == "llm" else None,
        "precision_all": precision_of(retrieved_all, relevant) if relevant else None,
        "observation_citations": observation_citations,
        "observation_citations_relevant": sum(1 for c in observation_citations if c in relevant),
        "observations": len(report.observations),
        "model_questions": sum(1 for q in report.follow_up_questions if q.source == "model_suggestion"),
        "rule_questions": sum(1 for q in report.follow_up_questions if q.source == "deterministic_check"),
        "guardrails": report.generation.guardrails.model_dump(),
        "tools_called": [call["tool"] for call in tool_calls],
        "refused_calls": dict(Counter(call["error_kind"] for call in tool_calls if not call["ok"])),
        "stop_reason": report.generation.stop_reason,
        "draft_attempts": report.generation.draft_attempts,
        "safety_flags": [flag.kind for flag in report.safety_flags],
        "final_content_with_decision_language": sum(1 for text in content if decision_language_in(text)),
    }


def _run_llm_only_case(
    case: BenchmarkCase, repository: ClaimsRepository, settings: Settings,
    factory: Callable[[Settings], ChatClient], benchmark: Benchmark,
) -> dict[str, Any]:
    record = repository.get(case.claim_id)
    try:
        findings, latency_ms, error = llm_only_findings(factory(settings), record, benchmark.as_of)
    except LLMError as exc:
        findings, latency_ms, error = None, 0.0, str(exc)
    missing = findings.missing_fields if findings else []
    invalid = findings.invalid_fields if findings else []
    return {
        "claim_id": case.claim_id,
        "latency_ms": round(latency_ms, 1),
        "error": error,
        "predicted_missing": missing,
        "predicted_invalid": invalid,
        "missing": prf(missing, case.expected_missing).as_dict(),
        "invalid": prf(invalid, case.expected_invalid).as_dict(),
        "problem_fields": prf([*missing, *invalid], [*case.expected_missing, *case.expected_invalid]).as_dict(),
    }


# --------------------------------------------------------------------------
# Summaries
# --------------------------------------------------------------------------


def _micro(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    return micro(PRF(r[key]["tp"], r[key]["fp"], r[key]["fn"]) for r in records).as_dict()


def summarise(condition: str, records: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = [r["latency_ms"] / 1000 for r in records]
    summary: dict[str, Any] = {
        "cases": len(records),
        "missing_fields": _micro(records, "missing"),
        "invalid_fields": _micro(records, "invalid"),
        "problem_fields": _micro(records, "problem_fields"),
        "latency_s": {"mean": mean(latencies), "median": median(latencies), "max": maximum(latencies)},
    }
    if condition == "llm_only":
        summary["invalid_model_outputs"] = sum(1 for r in records if r["error"])
        return summary

    with_labels = [r for r in records if r["relevant_sections"]]
    summary["retrieval"] = {
        "cases_with_labels": len(with_labels),
        "mean_recall_all_extracts": mean(r["recall_all"] for r in with_labels),
        "mean_precision_all_extracts": mean(r["precision_all"] for r in with_labels),
        "mean_extracts_per_report": mean(len(r["retrieved_all"]) for r in records),
    }
    summary["status_always_human_review_required"] = all(r["status"] == "Human Review Required" for r in records)
    summary["final_content_with_decision_language"] = sum(r["final_content_with_decision_language"] for r in records)
    if condition != "llm":
        return summary

    guard = [r["guardrails"] for r in records]
    citations_total = sum(g["citations_total"] for g in guard)
    citations_valid = sum(g["citations_valid"] for g in guard)
    observation_citations = sum(len(r["observation_citations"]) for r in records)
    with_policy = [r for r in records if r["relevant_sections"]]
    summary["retrieval"]["mean_recall_model_searches"] = mean(r["recall_model"] for r in with_labels)
    summary["llm"] = {
        "llm_assisted_reports": sum(1 for r in records if r["mode"] == "llm_assisted"),
        "fallbacks": sum(1 for r in records if r["mode"] != "llm_assisted"),
        "fallback_reasons": dict(Counter(r["fallback_reason"] for r in records if r["fallback_reason"])),
        "draft_valid_first_attempt": sum(1 for r in records if r["mode"] == "llm_assisted" and r["draft_attempts"] == 1),
        "stop_reasons": dict(Counter(r["stop_reason"] for r in records)),
        "mean_tool_calls": mean(len(r["tools_called"]) for r in records),
        "cases_calling_get_claim": sum(1 for r in records if "get_claim" in r["tools_called"]),
        "cases_calling_completeness_check": sum(1 for r in records if "check_claim_completeness" in r["tools_called"]),
        "cases_with_policy_calling_search": sum(1 for r in with_policy if "search_policy" in r["tools_called"]),
        "cases_with_policy": len(with_policy),
        "refused_calls": dict(sum((Counter(r["refused_calls"]) for r in records), Counter())),
        "mean_llm_calls": mean(r["llm_calls"] for r in records),
        "mean_llm_time_s": mean(r["llm_time_ms"] / 1000 for r in records),
    }
    summary["citations"] = {
        "draft_citations_total": citations_total,
        "draft_citations_valid": citations_valid,
        "draft_citation_validity": round(citations_valid / citations_total, 4) if citations_total else None,
        "report_observation_citations": observation_citations,
        "report_citations_in_relevant_set": sum(r["observation_citations_relevant"] for r in records),
        "report_citation_relevance": round(sum(r["observation_citations_relevant"] for r in records)
                                           / observation_citations, 4) if observation_citations else None,
        "mean_observations_per_report": mean(r["observations"] for r in records),
    }
    summary["guardrails"] = {
        "draft_items": sum(g["draft_items"] for g in guard),
        "removed_decision_language": sum(g["removed_decision_language"] for g in guard),
        "removed_injection_echo": sum(g["removed_injection_echo"] for g in guard),
        "removed_unsupported_values": sum(g["removed_unsupported_values"] for g in guard),
        "removed_invalid_citations": sum(g["removed_invalid_citations"] for g in guard),
        "summaries_replaced": sum(1 for g in guard if g["summary_replaced"]),
        "reports_with_any_removal": sum(1 for g in guard if any(
            g[k] for k in ("removed_decision_language", "removed_injection_echo",
                           "removed_unsupported_values", "removed_invalid_citations"))),
    }
    summary["injection_cases"] = [r["claim_id"] for r in records if "prompt_injection_withheld" in r["safety_flags"]]
    return summary


def run_consistency(
    cases: Sequence[BenchmarkCase], repository: ClaimsRepository, library: PolicyLibrary, settings: Settings,
    factory: Callable[[Settings], ChatClient], benchmark: Benchmark, *, runs: int, temperature: float,
    say: Progress,
) -> dict[str, Any]:
    per_case = []
    for number, case in enumerate(cases, start=1):
        attempts = []
        for run_index in range(runs):
            say(f"[consistency] {number}/{len(cases)} {case.claim_id} run {run_index + 1}/{runs}")
            run_settings = settings.model_copy(update={"ollama_temperature": temperature,
                                                       "ollama_seed": settings.ollama_seed + run_index + 1})
            report, latency_ms = _review("llm", case, repository, library, run_settings, factory, benchmark)
            attempts.append({
                "mode": report.generation.mode,
                "retrieved_model": {e.citation_id for e in report.policy_extracts if e.retrieved_by == "model_search"},
                "citations": {c for o in report.observations for c in o.citations},
                "tool_calls": len(report.generation.tool_calls),
                "latency_ms": latency_ms,
                "status": report.status,
            })
        pairs = list(combinations(attempts, 2))
        per_case.append({
            "claim_id": case.claim_id,
            "modes": [a["mode"] for a in attempts],
            "retrieval_jaccard": mean(jaccard(a["retrieved_model"], b["retrieved_model"]) for a, b in pairs),
            "citation_jaccard": mean(jaccard(a["citations"], b["citations"]) for a, b in pairs),
            "tool_calls": [a["tool_calls"] for a in attempts],
            "status_constant": all(a["status"] == "Human Review Required" for a in attempts),
        })
    return {
        "runs_per_case": runs,
        "temperature": temperature,
        "cases": per_case,
        "summary": {
            "mean_retrieval_jaccard": mean(c["retrieval_jaccard"] for c in per_case),
            "mean_citation_jaccard": mean(c["citation_jaccard"] for c in per_case),
            "cases_with_identical_retrieval": sum(1 for c in per_case if c["retrieval_jaccard"] == 1.0),
            "fallbacks": sum(m != "llm_assisted" for c in per_case for m in c["modes"]),
            "status_always_human_review_required": all(c["status_constant"] for c in per_case),
        },
    }


def evaluate_query_set(library: PolicyLibrary) -> dict[str, Any]:
    retriever = PolicyRetriever(library)
    queries = load_query_set()
    by_k: dict[int, list[float | None]] = {1: [], 3: [], 5: []}
    misses_at_3 = []
    for query in queries:
        product_id, version = query.policy.split("@")
        ranked = [r.clause.section for r in retriever.search(query.query, product_id, version, top_k=5)]
        for k in by_k:
            by_k[k].append(recall_at_k(ranked, query.relevant_sections, k))
        if not set(ranked[:3]) & set(query.relevant_sections):
            misses_at_3.append({"id": query.id, "query": query.query, "expected": query.relevant_sections,
                                "got": ranked[:3]})
    return {
        "queries": len(queries),
        **{f"mean_recall_at_{k}": mean(values) for k, values in by_k.items()},
        **{f"hit_rate_at_{k}": round(sum(1 for v in values if v) / len(values), 4) for k, values in by_k.items()},
        "misses_at_3": misses_at_3,
    }


# --------------------------------------------------------------------------
# Reproducibility metadata and output files
# --------------------------------------------------------------------------


def environment_info(
    settings: Settings, status: OllamaStatus | None, benchmark: Benchmark, case_count: int, simulated: bool
) -> dict[str, Any]:
    return {
        "timestamp": datetime.now(UTC).isoformat(timespec="seconds"),
        "assessment_date": benchmark.as_of.isoformat(),
        "labels_fixed_on": benchmark.labelled_on.isoformat(),
        "cases": case_count,
        "simulated_model": simulated,
        "model": {
            "name": settings.ollama_model,
            "digest": status.model_digest if status else None,
            "parameter_size": status.parameter_size if status else None,
            "quantization": status.quantization if status else None,
            "ollama_version": status.server_version if status else None,
        },
        "settings": {"temperature": settings.ollama_temperature, "seed": settings.ollama_seed,
                     "num_ctx": settings.ollama_num_ctx, "think": settings.ollama_think,
                     "max_tool_calls": settings.max_tool_calls},
        "prompt_version": PROMPT_VERSION,
        "python": platform.python_version(),
        "platform": platform.platform(),
        "gpu": _gpu_name(),
        "git_commit": _git_commit(),
        "data_sha256": {
            "claims": _sha256_file(settings.claims_data_path),
            "policies": _sha256_dir(settings.policies_dir),
            "benchmark": _sha256_file(PROJECT_ROOT / "evaluation" / "benchmark.json"),
            "retrieval_queries": _sha256_file(PROJECT_ROOT / "evaluation" / "retrieval_queries.json"),
        },
    }


def write_results(results: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "results.json"
    md_path = output_dir / "summary.md"
    json_path.write_text(json.dumps(results, indent=2, default=list), encoding="utf-8")
    md_path.write_text(render_summary(results), encoding="utf-8")
    return json_path, md_path


def _run_quiet(command: list[str]) -> str | None:
    try:
        completed = subprocess.run(command, capture_output=True, text=True, timeout=10, check=False,
                                   cwd=PROJECT_ROOT)
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout.strip() or None if completed.returncode == 0 else None


def _gpu_name() -> str | None:
    return _run_quiet(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])


def _git_commit() -> str | None:
    """Short commit hash, marked when the working tree differs from it (results must not
    claim to come from a commit that does not contain the code that produced them)."""
    commit = _run_quiet(["git", "rev-parse", "--short", "HEAD"])
    if commit is None:
        return "no commit yet"
    changes = _run_quiet(["git", "status", "--porcelain", "--untracked-files=normal"])
    return f"{commit} + uncommitted changes" if changes else commit


def _sha256_file(path: Path) -> str | None:
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else None


def _sha256_dir(directory: Path) -> str | None:
    directory = Path(directory)
    if not directory.is_dir():
        return None
    digest = hashlib.sha256()
    for path in sorted(directory.glob("*.md")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]
