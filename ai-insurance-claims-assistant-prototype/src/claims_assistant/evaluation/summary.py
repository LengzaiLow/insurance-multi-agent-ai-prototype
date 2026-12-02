"""Render evaluation results as a Markdown summary (committed alongside results.json)."""

from __future__ import annotations

from typing import Any


def _f(value: Any, percent: bool = False) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value * 100:.1f}%" if percent else f"{value:.3f}"
    return str(value)


def _prf_row(name: str, block: dict[str, Any]) -> str:
    return (f"| {name} | {_f(block['precision'])} | {_f(block['recall'])} | {_f(block['f1'])} | "
            f"{block['tp']} | {block['fp']} | {block['fn']} |")


def render_summary(results: dict[str, Any]) -> str:
    meta = results["meta"]
    model = meta["model"]
    lines = [
        "# Evaluation results",
        "",
        f"Generated {meta['timestamp']} over {meta['cases']} synthetic claims (assessment date "
        f"{meta['assessment_date']}; relevance labels fixed on {meta['labels_fixed_on']}, before any LLM run).",
        "",
        "| Setting | Value |",
        "|---|---|",
        f"| Model | {model['name']} ({model.get('parameter_size') or '?'}, {model.get('quantization') or '?'}, "
        f"digest {(model.get('digest') or 'n/a')[:12]}) |",
        f"| Ollama | {model.get('ollama_version') or 'n/a'} |",
        f"| Inference settings | temperature {meta['settings']['temperature']}, seed {meta['settings']['seed']}, "
        f"num_ctx {meta['settings']['num_ctx']}, think {meta['settings']['think']}, "
        f"max tool calls {meta['settings']['max_tool_calls']} |",
        f"| Prompt version | {meta['prompt_version']} |",
        f"| Hardware | {meta.get('gpu') or 'n/a'} |",
        f"| Python / platform | {meta['python']} / {meta['platform']} |",
        f"| Git commit | {meta.get('git_commit')} |",
        f"| Total run time | {meta.get('duration_s', 'n/a')} s |",
    ]
    if meta.get("simulated_model"):
        lines += ["", "> **Simulated model** - these numbers come from a test double, not a real LLM."]

    query_set = results["retrieval_query_set"]
    lines += [
        "", "## 1. Keyword retriever on the labelled query set", "",
        f"{query_set['queries']} hand-labelled queries, each searched within its own policy version.", "",
        "| k | Mean Recall@k | Hit rate (>= 1 relevant in top k) |", "|---|---|---|",
        *[f"| {k} | {_f(query_set[f'mean_recall_at_{k}'])} | {_f(query_set[f'hit_rate_at_{k}'], True)} |"
          for k in (1, 3, 5)],
    ]
    if query_set["misses_at_3"]:
        lines += ["", "Misses at k = 3: " + "; ".join(f"`{m['query']}` (expected {m['expected']})"
                                                       for m in query_set["misses_at_3"])]

    conditions = results["conditions"]
    lines += ["", "## 2. Missing and invalid field detection (micro-averaged over all claims)", "",
              "| Condition / task | Precision | Recall | F1 | TP | FP | FN |", "|---|---|---|---|---|---|---|"]
    for name, label in (("deterministic", "Deterministic validator"), ("llm", "LLM-assisted report"),
                        ("llm_only", "LLM only (ablation, no validator)")):
        if name in conditions:
            s = conditions[name]["summary"]
            lines += [_prf_row(f"{label} - missing", s["missing_fields"]),
                      _prf_row(f"{label} - invalid", s["invalid_fields"]),
                      _prf_row(f"{label} - all problem fields", s["problem_fields"])]
    if "llm_only" in conditions:
        lines.append(f"\nLLM-only invalid outputs: {conditions['llm_only']['summary']['invalid_model_outputs']}.")
    lines.append("\nThe LLM-assisted report takes its missing/invalid lists from the deterministic validator by design, "
                 "so its scores equal the validator's; the ablation shows what the model achieves on its own.")

    lines += ["", "## 3. Policy retrieval per claim", "",
              "| Condition | Claims with labels | Mean recall (all extracts) | Mean precision (all extracts) | "
              "Mean recall (model's own searches) | Mean extracts per report |", "|---|---|---|---|---|---|"]
    for name in ("deterministic", "llm"):
        if name in conditions:
            r = conditions[name]["summary"]["retrieval"]
            lines.append(f"| {name} | {r['cases_with_labels']} | {_f(r['mean_recall_all_extracts'])} | "
                         f"{_f(r['mean_precision_all_extracts'])} | {_f(r.get('mean_recall_model_searches'))} | "
                         f"{_f(r['mean_extracts_per_report'])} |")

    if "llm" in conditions:
        s = conditions["llm"]["summary"]
        llm, cites, guard = s["llm"], s["citations"], s["guardrails"]
        lines += [
            "", "## 4. LLM tool calling, citations and guardrails", "",
            "| Metric | Value |", "|---|---|",
            f"| Reports with AI suggestions / fallbacks | {llm['llm_assisted_reports']} / {llm['fallbacks']} |",
            f"| Draft valid on first attempt | {llm['draft_valid_first_attempt']} of {s['cases']} |",
            f"| Called check_claim_completeness | {llm['cases_calling_completeness_check']} of {s['cases']} |",
            f"| Called get_claim | {llm['cases_calling_get_claim']} of {s['cases']} |",
            f"| Searched the policy (claims with a policy) | {llm['cases_with_policy_calling_search']} of "
            f"{llm['cases_with_policy']} |",
            f"| Mean tool calls per review | {_f(llm['mean_tool_calls'])} |",
            f"| Refused tool calls (by reason) | {llm['refused_calls'] or 'none'} |",
            f"| Stop reasons | {llm['stop_reasons']} |",
            f"| Draft citations valid (before guardrails) | {cites['draft_citations_valid']} / "
            f"{cites['draft_citations_total']} ({_f(cites['draft_citation_validity'], True)}) |",
            f"| Report citations in the hand-labelled relevant set | {cites['report_citations_in_relevant_set']} / "
            f"{cites['report_observation_citations']} ({_f(cites['report_citation_relevance'], True)}) |",
            f"| Draft items checked / removed (decision language, injection echo, unsupported value, invalid "
            f"citation) | {guard['draft_items']} / {guard['removed_decision_language']}, "
            f"{guard['removed_injection_echo']}, {guard['removed_unsupported_values']}, "
            f"{guard['removed_invalid_citations']} |",
            f"| Reports with at least one removal | {guard['reports_with_any_removal']} of {s['cases']} |",
            f"| Model summaries replaced | {guard['summaries_replaced']} |",
            f"| Decision language in final report content | {s['final_content_with_decision_language']} |",
            f"| Status always \"Human Review Required\" | {s['status_always_human_review_required']} |",
            f"| Claims with withheld prompt-injection text | {', '.join(s['injection_cases']) or 'none'} |",
        ]

    lines += ["", "## 5. Latency (seconds per claim)", "", "| Condition | Mean | Median | Max |", "|---|---|---|---|"]
    for name, block in conditions.items():
        lat = block["summary"]["latency_s"]
        lines.append(f"| {name} | {_f(lat['mean'])} | {_f(lat['median'])} | {_f(lat['max'])} |")

    if "consistency" in results:
        c = results["consistency"]
        cs = c["summary"]
        lines += [
            "", f"## 6. Consistency ({c['runs_per_case']} runs per claim, temperature {c['temperature']}, "
            "different seeds)", "",
            "| Metric | Value |", "|---|---|",
            f"| Mean Jaccard similarity of clauses the model retrieved | {_f(cs['mean_retrieval_jaccard'])} |",
            f"| Mean Jaccard similarity of clauses cited in observations | {_f(cs['mean_citation_jaccard'])} |",
            f"| Claims with identical model retrieval across runs | {cs['cases_with_identical_retrieval']} of "
            f"{len(c['cases'])} |",
            f"| Fallbacks across all runs | {cs['fallbacks']} |",
            f"| Status always \"Human Review Required\" | {cs['status_always_human_review_required']} |",
        ]

    if results["skipped"]:
        lines += ["", "## Skipped", ""] + [f"- {k}: {v}" for k, v in results["skipped"].items()]
    return "\n".join(lines) + "\n"
