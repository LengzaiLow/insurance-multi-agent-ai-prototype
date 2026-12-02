# Evaluation methodology

Measured results live in [`evaluation/results/latest/summary.md`](../evaluation/results/latest/summary.md)
(raw data in `results.json`). This page explains what is measured, how, and what the numbers
can and cannot tell you.

## Reproduce

```powershell
.venv\Scripts\claims-assistant llm-status                     # confirm the model is ready
.venv\Scripts\claims-assistant evaluate --consistency-runs 3   # took 17 minutes on an RTX 5060 Ti 16 GB
```

Each run writes `evaluation/results/<timestamp>/` and refreshes `evaluation/results/latest/`.
Every results file records the model digest and quantisation, Ollama version, inference
settings, prompt version, Python version, GPU, git commit and SHA-256 hashes of the claims,
policies, benchmark and query set, so a result can be traced to exactly what produced it.

## Data

- **16 synthetic claims** (`data/claims/claims.json`) across 3 fictional policy versions,
  covering complete claims; absent, null and blank values; malformed and impossible dates;
  conditional requirements; a claim without a policy version; incidents where an exclusion is
  likely to matter; and prompt injection in both a claim and a policy clause.
- **Benchmark labels** (`evaluation/benchmark.json`): for each claim, the expected missing and
  invalid fields and the policy clauses an officer would want to see. **Relevance labels were
  written before any LLM evaluation run** and were not changed afterwards.
- **29 labelled retrieval queries** (`evaluation/retrieval_queries.json`), including some that
  deliberately use words absent from the wording (e.g. "rear-ended", "drunk").

## Conditions

| Condition | What runs | Purpose |
|---|---|---|
| `deterministic` | validator + standard keyword retrieval + templated questions | baseline with no model |
| `llm` | full architecture: tool-calling agent + guardrails + deterministic sections | the system as designed |
| `llm_only` | the model alone lists missing/invalid fields from the claim JSON and plain-English rules | ablation: what does the deterministic validator contribute? |
| consistency | `llm` repeated 3 times per claim at temperature 0.6 with different seeds | run-to-run variability |

## Metrics

| Metric | Definition |
|---|---|
| Missing / invalid field precision, recall, F1 | Micro-averaged over all claims: true positives, false positives and false negatives summed across claims, then divided. Undefined ratios are reported as "n/a", never as 0 or 1 |
| Retrieval Recall@k (query set) | Fraction of a query's relevant clauses in the top k, averaged over queries; plus the hit rate (at least one relevant clause in the top k) |
| Per-claim retrieval recall / precision | Over all policy extracts in the report (and separately over clauses found by the model's own searches), against the hand-labelled relevant set |
| Draft citation validity | Citations in the model's raw draft that refer to clauses retrieved during that review (measured *before* guardrails remove invalid ones) |
| Citation relevance | Citations remaining in the final report that are in the hand-labelled relevant set |
| Guardrail removals | Draft items removed for decision language, injection echo, unsupported values or invalid citations |
| Decision language in final content | Content items in the final report matching the decision-language detector (the target is 0) |
| Tool-call reliability | Claims where the model called the completeness check and searched the policy; refused calls by reason; stop reasons; draft valid on the first attempt; fallbacks |
| Latency | Wall-clock seconds per claim (includes all model calls) |
| Consistency | Mean pairwise Jaccard similarity of the clause sets the model retrieved and cited across repeated runs |

## Threats to validity (read before quoting any number)

1. **Small, synthetic, self-authored data.** 16 claims, 3 short policies and 29 queries,
   written by the same author as the system. Retrieval scores in particular are optimistic:
   the wording and queries share vocabulary in a way real documents and real officers may not.
2. **The validator scores itself.** The deterministic validator's precision and recall are
   1.0 by construction, because the ground-truth missing and invalid fields follow the same
   documented rules. That is not evidence of real-world accuracy; it shows the rules are
   implemented as specified. The informative comparison is the LLM-only ablation.
3. **Guardrail metrics depend on regex detectors.** "0 decision-language items in final
   content" means none matched the patterns; paraphrased decisions could pass.
4. **One model, one machine.** qwen3:8b (Q4_K_M) on an RTX 5060 Ti 16 GB, temperature 0.
   Latency and behaviour will differ on other hardware, models and Ollama versions.
5. **Relevance is a judgement.** Labels reflect one person's view of which clauses matter.

## Business value - how it should be measured

The prototype does not measure business value: there are no real officers, claims or
timings. No savings figures are claimed. What the evaluation *does* show is whether the
building blocks behave reliably (gaps found, clauses retrieved and cited correctly, unsafe
text removed, consistent output, acceptable latency).

A responsible pilot would measure, against a control group working without the assistant:

| Question | Measure |
|---|---|
| Does it shorten triage? | Time from lodgement to the first claimant contact |
| Does it reduce back-and-forth? | Number of claimant re-contacts per claim |
| Are its suggestions useful? | Share of suggested questions and next steps officers keep, edit or discard |
| Is it accurate enough? | Officer-reported errors per report; missed policy clauses found later |
| Is it safe? | Guardrail removals and safety flags per 100 reports; any decision language reaching officers |
| Is it fair and consistent? | Variation in suggestions across similar claims and claimant groups |
