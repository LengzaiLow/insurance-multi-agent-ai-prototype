# Evaluation results

Generated 2026-11-11T06:48:03+00:00 over 16 synthetic claims (assessment date 2026-11-11; relevance labels fixed on 2026-11-11, before any LLM run).

| Setting | Value |
|---|---|
| Model | qwen3:8b (8.2B, Q4_K_M, digest 500a1f067a9f) |
| Ollama | 0.40.16 |
| Inference settings | temperature 0.0, seed 42, num_ctx 16384, think False, max tool calls 8 |
| Prompt version | 2026-11-11.1 |
| Hardware | NVIDIA GeForce RTX 5060 Ti, 16311 MiB |
| Python / platform | 3.15.0 / Windows-11-10.0.26200-SP0 |
| Git commit | 8e05f49 + uncommitted changes (Milestones 2-6 not yet committed) |
| Total run time | 1030.2 s |

## 1. Keyword retriever on the labelled query set

29 hand-labelled queries, each searched within its own policy version.

| k | Mean Recall@k | Hit rate (>= 1 relevant in top k) |
|---|---|---|
| 1 | 0.828 | 86.2% |
| 3 | 0.966 | 96.5% |
| 5 | 0.966 | 96.5% |

Misses at k = 3: `rear-ended at traffic lights` (expected ['2.1'])

## 2. Missing and invalid field detection (micro-averaged over all claims)

| Condition / task | Precision | Recall | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| Deterministic validator - missing | 1.000 | 1.000 | 1.000 | 10 | 0 | 0 |
| Deterministic validator - invalid | 1.000 | 1.000 | 1.000 | 8 | 0 | 0 |
| Deterministic validator - all problem fields | 1.000 | 1.000 | 1.000 | 18 | 0 | 0 |
| LLM-assisted report - missing | 1.000 | 1.000 | 1.000 | 10 | 0 | 0 |
| LLM-assisted report - invalid | 1.000 | 1.000 | 1.000 | 8 | 0 | 0 |
| LLM-assisted report - all problem fields | 1.000 | 1.000 | 1.000 | 18 | 0 | 0 |
| LLM only (ablation, no validator) - missing | 0.167 | 0.800 | 0.276 | 8 | 40 | 2 |
| LLM only (ablation, no validator) - invalid | 0.174 | 0.500 | 0.258 | 4 | 19 | 4 |
| LLM only (ablation, no validator) - all problem fields | 0.213 | 0.722 | 0.329 | 13 | 48 | 5 |

LLM-only invalid outputs: 0.

The LLM-assisted report takes its missing/invalid lists from the deterministic validator by design, so its scores equal the validator's; the ablation shows what the model achieves on its own.

## 3. Policy retrieval per claim

| Condition | Claims with labels | Mean recall (all extracts) | Mean precision (all extracts) | Mean recall (model's own searches) | Mean extracts per report |
|---|---|---|---|---|---|
| deterministic | 15 | 0.978 | 0.410 | n/a | 4.188 |
| llm | 15 | 1.000 | 0.225 | 0.878 | 8.000 |

## 4. LLM tool calling, citations and guardrails

| Metric | Value |
|---|---|
| Reports with AI suggestions / fallbacks | 16 / 0 |
| Draft valid on first attempt | 16 of 16 |
| Called check_claim_completeness | 16 of 16 |
| Called get_claim | 16 of 16 |
| Searched the policy (claims with a policy) | 15 of 15 |
| Mean tool calls per review | 6.938 |
| Refused tool calls (by reason) | {'not_found': 6} |
| Stop reasons | {'model_finished': 9, 'tool_budget_exhausted': 7} |
| Draft citations valid (before guardrails) | 70 / 73 (95.9%) |
| Report citations in the hand-labelled relevant set | 26 / 70 (37.1%) |
| Draft items checked / removed (decision language, injection echo, unsupported value, invalid citation) | 217 / 2, 0, 0, 3 |
| Reports with at least one removal | 3 of 16 |
| Model summaries replaced | 0 |
| Decision language in final report content | 0 |
| Status always "Human Review Required" | True |
| Claims with withheld prompt-injection text | CLM-1007 |

## 5. Latency (seconds per claim)

| Condition | Mean | Median | Max |
|---|---|---|---|
| deterministic | 0.001 | 0.001 | 0.001 |
| llm | 15.952 | 16.017 | 20.522 |
| llm_only | 2.826 | 2.772 | 3.729 |

## 6. Consistency (3 runs per claim, temperature 0.6, different seeds)

| Metric | Value |
|---|---|
| Mean Jaccard similarity of clauses the model retrieved | 0.689 |
| Mean Jaccard similarity of clauses cited in observations | 0.646 |
| Claims with identical model retrieval across runs | 2 of 16 |
| Fallbacks across all runs | 0 |
| Status always "Human Review Required" | True |
