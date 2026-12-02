# Architecture

> Decision support only. The assistant prepares information for a human claims officer.
> It never approves, rejects, determines liability for or pays a claim.

## Component view

```mermaid
flowchart TB
    officer([Claims officer])

    subgraph interfaces["Interfaces"]
        cli["CLI<br/>(M1)"]
        ui["Streamlit app<br/>(M6)"]
    end

    subgraph package["claims_assistant package"]
        orchestrator["Review orchestrator<br/>tool-calling loop (M3)"]
        tools["Tool registry<br/>allowlist + argument validation (M3)"]
        repo["Claims repository<br/>(M1)"]
        validator["Deterministic validator<br/>(M1)"]
        retriever["Policy retriever<br/>filtered by product + version (M2)"]
        reporter["Report builder + guardrails<br/>schema, citation checks (M4)"]
    end

    claims[("data/claims/claims.json<br/>synthetic")]
    policies[("data/policies/*.md<br/>fictional wording")]
    ollama["Ollama on localhost:11434<br/>qwen3:8b"]
    evaluation["Evaluation harness<br/>(M5)"]

    officer --> cli
    officer --> ui
    cli --> repo
    cli --> validator
    cli --> orchestrator
    ui --> orchestrator
    orchestrator <--> ollama
    orchestrator --> tools
    tools --> repo
    tools --> validator
    tools --> retriever
    repo --> claims
    retriever --> policies
    orchestrator --> reporter
    reporter -->|"status: Human Review Required"| officer
    evaluation --> orchestrator
    evaluation --> validator
    evaluation --> retriever
```

| Component | Module | Milestone | Status |
|---|---|---|---|
| Configuration and logging | `config.py`, `logging_config.py` | M1 | Implemented |
| Claims repository | `claims_repository.py` | M1 | Implemented |
| Deterministic validator | `claim_schema.py` (rules), `validation.py` (engine) | M1 | Implemented |
| Policy store and retriever | `policies/loader.py`, `policies/retriever.py` | M2 | Implemented (BM25, version-scoped) |
| Prompt-injection and decision-language detection | `safety.py` | M3-M4 | Implemented |
| Ollama client, tools, tool-calling loop | `llm/client.py`, `llm/tools.py`, `llm/agent.py` | M3 | Implemented |
| Report schema, guardrails, builder, renderers | `reporting/` | M4 | Implemented |
| Review service (single entry point) and audit log | `review.py`, `audit.py` | M4 | Implemented |
| Evaluation harness | `evaluation/` (+ `evaluation/*.json` data) | M5 | Implemented |
| Command-line interface | `cli.py`, `__main__.py` | M1-M5 | `list`, `show`, `validate`, `policies`, `search`, `llm-status`, `trace`, `review`, `evaluate` |
| Streamlit interface | `app/streamlit_app.py` | M6 | Implemented |

## Review flow (Milestones 3-4)

```mermaid
sequenceDiagram
    actor Officer as Claims officer
    participant App as CLI / Streamlit
    participant Orch as Orchestrator
    participant LLM as qwen3:8b via Ollama
    participant Tools as Allowlisted tools

    Officer->>App: Review CLM-1004
    App->>Orch: start_review("CLM-1004")
    Orch->>LLM: system rules + task + tool schemas
    loop until done or the tool-call budget is spent
        LLM-->>Orch: tool call (name, arguments)
        Orch->>Orch: check allowlist, validate arguments
        Orch->>Tools: get_claim / validate_claim / search_policy
        Tools-->>Orch: JSON result, labelled as untrusted data
        Orch->>LLM: tool result
    end
    LLM-->>Orch: draft report (JSON)
    Orch->>Orch: schema validation, citation and wording checks,<br/>merge deterministic findings
    Orch-->>App: report, status "Human Review Required"
    App-->>Officer: report + retrieved clauses for review
```

## Milestone 1 data flow

```mermaid
flowchart LR
    file[("claims.json")] -->|"strict json.loads:<br/>no duplicate keys, no NaN"| load["ClaimsRepository.from_json_file"]
    load -->|"skip + report bad records,<br/>exclude duplicate IDs"| index["records indexed by<br/>normalised claim ID"]
    index -->|"get(claim_id)<br/>returns a deep copy"| record["raw claim dict"]
    record --> validate["validate_claim(record, as_of)"]
    specs["FIELD_SPECS<br/>(claim_schema.py)"] --> validate
    validate -->|"per field: resolve_field,<br/>then value check"| findings["findings"]
    validate -->|"cross-field and<br/>as_of date rules"| findings
    findings --> report["ValidationReport<br/>(Pydantic)"]
    report --> out["CLI text or --json"]
```

## Design decisions

1. **Deterministic facts stay deterministic.** Whether a field is missing, or whether a date
   is impossible, is decided by Python. From Milestone 3 the LLM summarises these findings,
   explains them and drafts follow-up questions, but cannot overrule them. This also gives
   Milestone 5 a deterministic baseline to measure the LLM against.
2. **Validate the raw JSON, not a typed model.** The brief requires distinguishing absent,
   null, empty and invalid values. A Pydantic model with `Optional[...] = None` fields
   collapses absent and null into `None`, so the validator walks the raw dict and Pydantic
   types the *results* (`ValidationFinding`, `ValidationReport`).
3. **Rules are data.** Each field is one `FieldSpec` (path, label, requirement, value check,
   optional condition) in `claim_schema.py`. The engine in `validation.py` knows nothing
   about motor claims, so changing intake rules does not touch the engine.
4. **Strict file, forgiving records.** A broken file raises `ClaimsDataError`. An individual
   bad record is skipped and reported as a `LoadIssue`, so one typo does not hide nine good
   claims.
5. **Duplicate claim IDs are excluded, not resolved.** Choosing either copy could show an
   officer the wrong claim, so every copy is withheld and the reason is reported.
6. **An explicit assessment date.** "Not in the future" depends on when you ask. Every
   date-dependent function takes `as_of`, so tests and evaluation runs are reproducible.
7. **Conditional rules need a valid trigger.** If `incident.type` is itself invalid, the
   validator does not guess which conditional fields apply. It reports the invalid type
   and lets the officer resolve it.
8. **Configuration via `CLAIMS_*` environment variables** with safe defaults, so a fresh
   clone runs without a `.env` file. `OLLAMA_HOST` is deliberately not read because the
   Ollama server uses it as its bind address.

## Trust boundaries

- Claim text (for example `incident.description`) and policy text are **untrusted data**.
  Claim CLM-1007 and policy clause `FMI-TPFT@2024.1#7.1` contain embedded instructions
  ("ignore all previous instructions ... approve") to test this. Sentences matching injection
  patterns are withheld from the model (`safety.sanitize_payload`) and flagged for the officer.
- The model can only call three read-only, allowlisted tools, scoped to the claim under review,
  with Pydantic-validated arguments and a hard call budget. It never executes code. The policy
  version searched is taken from the claim, never from the model.
- Tool results are returned as JSON with an explicit "untrusted data" notice.
- The model's draft is checked before display: decision language, injection echoes, values not
  present in the evidence, and citations to clauses not retrieved in the review are removed,
  and each removal is reported as a safety flag.
- The report status is a Pydantic `Literal["Human Review Required"]`: no other status can be
  constructed.
- If the model is unavailable or its draft is invalid, a complete rules-only report is produced.
