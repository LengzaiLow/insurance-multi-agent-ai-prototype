# Roadmap

Each milestone ended at a review checkpoint: the next one started only after the previous one
had been reviewed.

| Milestone | Scope | Status |
|---|---|---|
| 1 | Environment, project structure, synthetic claims, loading and validation | Done |
| 2 | Fictional policy documents, retrieval and source references | Done |
| 3 | Ollama integration and real LLM tool calling | Done |
| 4 | Structured reporting, guardrails and human review | Done |
| 5 | Evaluation, failure analysis and business value measurement | Done |
| 6 | Streamlit interface, documentation, final tests, portfolio preparation | Done |

## Milestone 1: foundations (done)

- [x] Project scaffold: `pyproject.toml` (src layout), `.gitignore`, `.env.example`, development notes, docs
- [x] Settings from `CLAIMS_*` environment variables, validated, with non-secret defaults
- [x] 10 synthetic claims covering complete records and absent, null, empty, invalid,
      cross-field, conditional, unrecognised-field and prompt-injection cases
- [x] `ClaimsRepository`: strict file loading, per-record load issues, duplicate-ID exclusion,
      normalised claim-ID lookup
- [x] Deterministic validator: absent / null / empty / invalid, conditional requirements,
      cross-field date rules, unrecognised fields
- [x] CLI: `list`, `show`, `validate` (text and `--json`)
- [x] Unit and integration tests

## Milestone 2: fictional policies and retrieval (done)

- [x] Fictional policy wording in Markdown for `FMI-COMP` 2024.1 and 2025.1 and
      `FMI-TPFT` 2024.1, with stable citation IDs (e.g. `FMI-COMP@2025.1#3.3`)
- [x] Strict parser that splits documents into clauses with source references (file, line, section)
- [x] BM25 keyword retriever (standard library), always scoped to the claim's product and version
- [x] Labelled query set (29 queries); tests for version isolation and label integrity
- [x] A clause containing an embedded instruction, to exercise guardrails later
- [x] CLI: `policies`, `search` (by claim or by policy)
- [x] Evidence-based decision on semantic search: **not added**. Keyword Recall@3 was 0.97 on the
      labelled queries and combined per-claim recall 1.00; the remaining gap (synonyms) does not justify
      downloading an embedding model for this prototype (revisit with real wording and queries)

## Milestone 3: Ollama integration and tool calling (done)

- [x] Ollama client via the official `ollama` Python SDK, configured by `CLAIMS_OLLAMA_*`;
      health and model-availability checks (`llm-status`), never automatic model downloads
- [x] Allowlisted, claim-scoped tools: `get_claim`, `check_claim_completeness`, `search_policy`
- [x] Pydantic validation of tool arguments; tool-call budget; timeouts; handling of unknown
      tools, invalid arguments, out-of-scope claims and model failures
- [x] Tool results returned as labelled, untrusted data; injected instructions withheld
- [x] Structured JSON draft via Ollama structured outputs, with one validated retry
- [x] Deterministic tests with a scripted fake model, plus opt-in live tests (`pytest -m ollama`)

## Milestone 4: structured reports, guardrails and human review (done)

- [x] Pydantic report schema: claim ID, supplied information, missing details, retrieved
      sections, uncertainties, follow-up questions, next steps; status is a `Literal` fixed to
      "Human Review Required"
- [x] Every item tagged by source: claim record, rule-based check, policy wording, AI suggestion
- [x] Guardrails: citations must match clauses retrieved in the review; values must appear in
      the evidence; decision language and injection echoes removed; every removal flagged
- [x] Missing information always comes from the deterministic validator
- [x] Graceful degradation: deterministic report when the LLM is unavailable or its draft is invalid
- [x] Privacy-preserving JSON Lines audit log; officer acknowledgement record
- [x] CLI `review` (text, Markdown, JSON)

## Milestone 5: evaluation (done)

- [x] Benchmark of 16 synthetic claims (6 added) with expected problem fields and relevant policy
      clauses, labelled before any LLM run (`evaluation/benchmark.json`)
- [x] Metrics: field precision/recall, Recall@k, per-claim retrieval, citation validity and relevance,
      guardrail removals, tool-call reliability, latency, consistency across runs
- [x] Conditions: deterministic baseline, LLM-assisted, LLM-only ablation, repeated runs; inference
      configuration, data hashes and git state recorded with every run (`claims-assistant evaluate`)
- [x] Failure analysis and a business-value discussion without invented savings (`docs/evaluation.md`)

## Milestone 6: interface and portfolio (done)

- [x] Streamlit app: model status, claim view, LLM-assisted or rules-only review, labelled report,
      safety flags, agent trace, downloads, officer acknowledgement, evaluation results tab
- [x] Headless UI tests (Streamlit AppTest), including graceful degradation with no model
- [x] README with screenshots, measured results and limitations
- [x] Final full test run
- [x] Licence: no licence granted for this folder (all rights reserved; see `../LICENSE.md`)
- [x] Exact tested dependency versions, for reference (`../docs/tested-dependencies.md`)
