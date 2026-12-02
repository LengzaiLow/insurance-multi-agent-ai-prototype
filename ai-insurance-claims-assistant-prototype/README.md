# AI Insurance Claims Assistant (prototype)

A **local-LLM decision-support** prototype that helps a human claims officer carry out a
preliminary review of **fictional** motor insurance claims: it finds missing or inconsistent
information, retrieves and cites the relevant policy wording, drafts follow-up questions, and
hands everything to the officer, clearly marked **Human Review Required**.

> **Part of the [Insurance Multi-Agent AI Prototype](../README.md).**
>
> **Read this first**
> - All claims, people and policy wording are **synthetic**. "FMI" (Fictional Motor Insurer)
>   is not a real company. This is an independent educational and portfolio project using
>   fictional insurance data. It is not affiliated with, endorsed by, or based on confidential
>   material from any insurer, employer or other organisation.
> - The assistant **never approves, rejects, determines liability for or pays a claim**. It
>   prepares information; a person decides.
> - All inference runs **locally** through [Ollama](https://ollama.com) (`qwen3:8b` by default).
>   No paid or cloud LLM APIs are used, and no claim data leaves the machine.

## What it does

| Step | How | Who decides |
|---|---|---|
| Check the claim for gaps | 26 declarative field rules distinguish *absent*, *null*, *empty* and *invalid* values, including conditional rules (e.g. police report for theft) and date consistency | Python (deterministic) |
| Investigate | The local model **calls tools** to fetch the claim, run the completeness check and search the policy. It chooses the tools and writes the search queries itself | the LLM, within allowlisted, read-only, claim-scoped tools |
| Retrieve policy wording | BM25 keyword search, always scoped to the claim's own policy product and version; each clause has a citation ID such as `FMI-COMP@2025.1#3.3`, plus file and line | Python |
| Draft a preliminary review | Structured JSON (Ollama structured outputs), validated with Pydantic | the LLM |
| Guard the draft | Remove decision language, echoed injections, values not found in the evidence, and citations to clauses never retrieved; every removal is shown | Python |
| Present for review | Report with every item labelled *rule-based*, *policy wording*, *claim record (unverified)* or *AI suggestion*; status fixed to **Human Review Required** | the **claims officer** |

## The business problem

Before an officer can assess a motor claim, they check that the lodgement is complete, find
the policy clauses that apply, and work out what to ask the claimant. That triage is repetitive,
and gaps discovered late cause extra contact with the claimant and delays. This prototype
explores how a small, locally hosted model, constrained by deterministic checks and a few
controlled tools, can prepare an evidence-backed starting point for that work, while every
decision stays with a person.

## Architecture

```mermaid
flowchart LR
    officer([Claims officer]) --> ui["Streamlit app / CLI"]
    ui --> service["ReviewService"]
    service --> agent["Agent loop<br/>(tool calling)"]
    agent <--> llm["qwen3:8b<br/>local Ollama"]
    agent --> tools["3 allowlisted tools<br/>scoped to one claim"]
    tools --> claims["Claims repository<br/>+ rule-based validator"]
    tools --> policies["Policy retriever<br/>BM25, version-scoped"]
    service --> builder["Guardrails + report builder"]
    claims --> builder
    policies --> builder
    agent --> builder
    builder -->|"status: Human Review Required"| officer
    builder --> audit[("Audit log<br/>JSON Lines")]
```

Design principles:

1. **Facts Python can determine are decided by Python**: missing fields, date checks, the
   policy version and which clauses were retrieved. The model explains and suggests; it cannot
   overrule them.
2. **The model chooses tools; Python executes them**: validated arguments, one claim in scope,
   a call budget, read-only tools.
3. **Claims and policies are untrusted input**: sentences addressed to an AI system are withheld
   from the model and flagged for the officer.
4. **Make unsafe states unrepresentable**: the report schema only allows the status "Human Review
   Required".
5. **Degrade gracefully**: if the model is unavailable or its output is invalid, the officer
   still receives a complete rules-only report, labelled as such.

Detailed diagrams and decisions: [docs/architecture.md](docs/architecture.md).

## Responsible AI safeguards

| Risk | Safeguard | Tested by |
|---|---|---|
| Autonomous decisions | `status: Literal["Human Review Required"]`; no decision tools; decision-language filter; no approve/reject/pay buttons in the UI | `test_status_cannot_be_anything_but_human_review_required`, `test_decision_language_*`, UI tests |
| Prompt injection (claims and policies) | Sentence-level filtering before the model sees text; "untrusted data" notice on tool results; injection echoes removed from output | `test_injected_*_never_reach_the_model` (fake and **live** model) |
| Hallucinated facts or citations | Draft values must appear in the evidence the model saw; citations must name clauses retrieved in that review | `test_guardrails.py` |
| Wrong policy version | One index per policy version; the version comes from the claim, never from the model; no guessing when it is missing | `test_search_never_mixes_policy_versions`, CLM-1009 tests |
| Tool misuse | Allowlist, Pydantic arguments (`extra="forbid"`), claim scoping, call budget, read-only handlers | `test_tools.py` |
| Missing information | Deterministic validator; the model cannot remove rule-based findings | `test_validation.py`, golden dataset table |
| Model unavailable or erratic | Deterministic fallback report with the reason; schema validation with one retry | `test_llm_failure_falls_back_*`, consistency evaluation |
| Privacy | Synthetic data only (tests enforce reserved email domains and no real insurer names); local inference; the audit log stores no names, contacts or statements; Streamlit telemetry off | dataset and audit tests |
| Auditability | Audit record per review: model name and inference settings, prompt version, every tool call, guardrail counts, safety-flag kinds, SHA-256 of the report (evaluation results additionally record the model digest) | `test_audit_record_*` |

## Screenshots

These screenshots were taken on 2026-11-11 and show the interface before its 2026-11-15
visual refresh; the content and behaviour shown are unchanged.

| Claim as lodged (injection detected before any model call) | Report: status, metrics, rule-based gaps, policy extracts |
|---|---|
| ![Claim view](docs/images/01_claim_view.png) | ![Report summary](docs/images/02_report_summary.png) |
| **Safety flags and the tool calls the model chose** | **Measured evaluation results in the app** |
| ![Safety flags and agent trace](docs/images/05_safety_flags.png) | ![Evaluation tab](docs/images/06_evaluation_tab.png) |

## Evaluation results

Measured on 2026-11-11 over the **16 synthetic benchmark claims** with qwen3:8b (Q4_K_M,
temperature 0, seed 42) on an RTX 5060 Ti 16 GB. Full results, configuration and provenance:
[evaluation/results/latest/summary.md](evaluation/results/latest/summary.md). Methodology and
threats to validity: [docs/evaluation.md](docs/evaluation.md).

| What was measured | Result |
|---|---|
| **Why the validator is deterministic**: the LLM alone finding missing/invalid fields (ablation) | precision **0.21**, recall **0.72** (48 false positives, 5 misses across 16 claims) |
| Deterministic validator on the same task | precision 1.00, recall 1.00 (by construction; see the caveats) |
| Genuine tool calling | completeness check called in **16/16** reviews; policy searched in **15/15** claims with a policy; mean **6.9** tool calls per review |
| Structured output | **16/16** drafts valid on the first attempt; **0** fallbacks |
| Citations in model drafts that referred to clauses actually retrieved | **70/73 (95.9%)**; the 3 invalid ones (invented when no policy could be retrieved) were removed by the guardrails |
| Report citations in the hand-labelled "most relevant" set | 26/70 (37.1%): the model often cites supporting clauses (excess, information needed) rather than the key cover or exclusion clause |
| Guardrails | 217 draft items checked, 5 removed (2 decision language, 3 invalid citations); **0** decision-language items in final reports; status always "Human Review Required" |
| Policy retrieval per claim (recall of labelled clauses) | model's own searches **0.88**; model + standard searches **1.00** (precision 0.23); rules-only 0.98 |
| Keyword retriever, 29 labelled queries | Recall@1 0.83, Recall@3 **0.97** (only miss: the synonym "rear-ended") |
| Latency per LLM-assisted review | mean **16.0 s**, max 20.5 s (rules-only: about 1 ms) |
| Consistency (3 runs per claim at temperature 0.6) | Jaccard similarity of retrieved clauses **0.69**, of cited clauses 0.65; 0 fallbacks in 48 runs |

**What this shows:** the hybrid design matters. Left to itself, the model flags many fields that
are present or not required (it does not apply conditional rules reliably), so missing
information is computed deterministically and the model's role is limited to investigating,
summarising and suggesting, which it does reliably within the guardrails.

**What it does not show:** real-world accuracy or business value. The data is small, synthetic
and written by the same author as the system, and the validator is scored against rules it
implements. No time or cost savings are claimed; [docs/evaluation.md](docs/evaluation.md)
describes how a pilot should measure them.

## Quick start

**Requirements:** Git, Python 3.11+ (developed and tested on Python 3.15.0 / Windows 11), and
[Ollama](https://ollama.com/download) for LLM-assisted reviews. Without Ollama, everything
still works in rules-only mode.

```powershell
# from the root of the portfolio repository
cd ai-insurance-claims-assistant-prototype
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest                      # fast suite, no model needed

ollama pull qwen3:8b                                # about 5.2 GB, one-off
.venv\Scripts\claims-assistant llm-status           # checks Ollama; never downloads anything
.venv\Scripts\streamlit run app\streamlit_app.py    # open http://localhost:8501
```

On macOS/Linux use `python3` and `.venv/bin/...` instead of `.venv\Scripts\...`.
Configuration is optional: copy `.env.example` to `.env` to change the model, host,
temperature, context size or tool-call budget.

## Using the CLI

| Command | What it does |
|---|---|
| `claims-assistant list --as-of 2026-11-11` | All claims with a data-completeness summary |
| `claims-assistant validate CLM-1004 [--json]` | Deterministic validation report |
| `claims-assistant policies` | The fictional policy documents |
| `claims-assistant search "windscreen excess" --policy FMI-COMP@2024.1` | Keyword search with citations |
| `claims-assistant llm-status` | Is Ollama running, and is the model pulled and tool-capable? |
| `claims-assistant trace CLM-1007` | Runs the agent and lists every tool call the model chose |
| `claims-assistant review CLM-1013 [--mode deterministic] [--markdown \| --json]` | Full preliminary review report |
| `claims-assistant evaluate --consistency-runs 3` | Runs the benchmark and writes `evaluation/results/` |

Exit codes: 0 ok, 1 claim or policy not found, 2 usage error, 3 data/config error, 4 LLM unavailable.

## Testing

```powershell
.venv\Scripts\python -m pytest              # unit, integration and Streamlit UI tests (fake model)
.venv\Scripts\python -m pytest -m ollama    # opt-in live tests against the real local model
```

The fast suite uses a scripted fake model (`tests/fakes.py`), so tool-calling behaviour,
retries, budgets, refusals and fallbacks are tested deterministically without a GPU. The live
tests confirm that qwen3:8b genuinely calls the tools and that injected instructions never
reach it.

## Project layout

```
app/streamlit_app.py          Streamlit interface
src/claims_assistant/
  claim_schema.py, validation.py, claims_repository.py   claims data and deterministic validation
  policies/                   policy parsing (citation IDs) and BM25 retrieval
  llm/                        Ollama client, tools, prompts, draft schema, agent loop
  safety.py                   prompt-injection and decision-language detection
  reporting/                  report schema, guardrails, builder, renderers
  review.py, audit.py         review service (single entry point) and audit log
  evaluation/                 benchmark, metrics, LLM-only ablation, runner
  cli.py                      command-line interface
data/claims/, data/policies/  synthetic claims and fictional policy wording
evaluation/                   benchmark labels, query set, results
tests/                        unit, integration, ui, live
docs/                         architecture, evaluation methodology, claim schema, roadmap
```

## Limitations

- **Synthetic, small and self-authored data**: 16 claims, 3 short policies; metrics are
  optimistic and not evidence of real-world performance.
- **Pattern-based guardrails**: they catch known phrasings, values and citations, not every
  paraphrased decision or value-free invented fact. For example, in one live run an observation
  stating "the policy covers accidental damage to the claimant's vehicle ..." passed the filter
  (it catches "is covered", not this active-voice form); the verbatim clause is always shown.
- **Keyword retrieval** misses synonyms (e.g. "rear-ended" vs "collision").
- **One model, one machine**: tested with qwen3:8b on an RTX 5060 Ti 16 GB; latency varies elsewhere.
- **Not perfectly repeatable**: even at temperature 0 with a fixed seed, repeated runs of the
  same claim occasionally differ (e.g. 6 vs 8 tool calls), so treat single outputs as samples.
- **Conservative guardrails over-block some neutral text**: e.g. a model sentence paraphrasing
  an exclusion ("as it states that ... is not covered") is removed; the verbatim clause stays
  visible to the officer.
- **Not a production system**: no authentication, case management integration, monitoring
  or data retention controls.

## Future improvements

Semantic or hybrid retrieval if real queries show synonym gaps; an entailment check for
value-free claims; streaming responses in the UI; evaluation with officer feedback on real
(de-identified, approved) data; model comparison (e.g. qwen3:14b) against the same benchmark.

## Documentation

- [docs/architecture.md](docs/architecture.md) - components, sequence diagram, design decisions, trust boundaries
- [docs/evaluation.md](docs/evaluation.md) - methodology, metrics, threats to validity, how business value should be measured
- [docs/claims-schema.md](docs/claims-schema.md) - claim fields, rules and the 16 sample claims
- [data/policies/README.md](data/policies/README.md) - fictional policy format and deliberate test content
- [docs/roadmap.md](docs/roadmap.md) - milestones

## Licence

Copyright (c) 2026 Low Keng Hong. All rights reserved: no licence is granted for this folder,
including its code, data and screenshots. See [COPYRIGHT.md](COPYRIGHT.md) and the repository's
[LICENSE.md](../LICENSE.md).
