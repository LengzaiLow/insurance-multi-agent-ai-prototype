# Architecture

This page describes the system as it is built. Each project's own documentation goes deeper:

- the claims assistant's [architecture](../ai-insurance-claims-assistant-prototype/docs/architecture.md);
- the operations lab's [architecture](../insurance-multi-agent-operations-lab/docs/architecture.md),
  [workflow engine](../insurance-multi-agent-operations-lab/docs/workflow-engine.md),
  [knowledge base](../insurance-multi-agent-operations-lab/docs/knowledge-base.md),
  [agents](../insurance-multi-agent-operations-lab/docs/agents.md),
  [portals](../insurance-multi-agent-operations-lab/docs/portals.md) and
  [gateway](../insurance-multi-agent-operations-lab/docs/gateway.md).

## Two separate workflows

1. **Claims Review (independent).** One agent prepares a preliminary review of one claim for
   a claims officer. It takes no part in the business workflow.
2. **Business change proposals (collaborative).** The Business Operations Agent and the Risk &
   Compliance Agent work on one proposal through a workflow that code controls. A Risk Officer
   checkpoint comes first, then a Business Approver checkpoint.

The two workflows share only the local model and the optional 3D monitoring view.

## Components

```mermaid
flowchart TB
    subgraph people["People: fictional FMI staff, simulated identities"]
        officer(["Claims officer"])
        bm(["Business Manager"])
        ro(["Risk Officer"])
        ba(["Business Approver"])
        ops(["AI operations staff"])
    end

    subgraph claims["Claims Review: independent workflow"]
        capp["Claims app (Streamlit :8501) / CLI"]
        review["ReviewService"]
        validate["Deterministic validator<br/>26 field rules"]
        retrieve["Policy retrieval<br/>BM25, version-scoped"]
        cagent["Claims Review Agent<br/>bounded tool-calling loop"]
        guard["Guardrails + report<br/>status: Human Review Required"]
        caudit[("Audit log<br/>JSON Lines + report SHA-256")]
        adapter["Claims adapter :7770"]
        viewer["Read-only report viewer :8502<br/>hash-checked"]
    end

    subgraph lab["Business change proposals: collaborative workflow"]
        portals["Business portal :8510<br/>Risk portal :8511<br/>opslab CLI"]
        app["Application layer<br/>queries, actions, runner"]
        engine["Workflow engine<br/>persistent state machine"]
        bagent["Business Operations Agent"]
        ragent["Risk & Compliance Agent"]
        kb["Fictional knowledge base<br/>access-controlled BM25, citations"]
        checks["Evidence and guardrail checks<br/>citations, controls, quotes,<br/>confidentiality, coverage"]
        approvals["Approval Service<br/>role, segregation of duties,<br/>package SHA-256"]
        store[("SQLite system of record<br/>hash-chained audit events")]
    end

    gateway["Operations gateway :7780<br/>read-only"]
    h3d["Hermes3D AI Operations Centre :3000<br/>(public fork, optional)"]
    llm["Ollama :11434<br/>qwen3:8b, local"]

    officer --> capp --> review
    review --> validate
    review --> cagent
    cagent -->|"tool calls"| validate
    cagent -->|"tool calls"| retrieve
    review --> guard --> caudit
    guard -->|"draft for human review"| officer

    bm --> portals
    ro --> portals
    ba --> portals
    portals --> app --> engine
    engine --> bagent
    engine -->|"mandatory consultation"| ragent
    bagent -->|"tool calls"| kb
    ragent -->|"tool calls"| kb
    bagent --> checks
    ragent --> checks
    checks --> engine
    app --> approvals
    engine --> store
    approvals --> store

    cagent --> llm
    bagent --> llm
    ragent --> llm

    ops --> h3d --> gateway
    gateway -->|"reads only"| store
    gateway -->|"claims chat forwarded"| adapter --> review
    adapter --> viewer
```

| Component | Technology | Notes |
|---|---|---|
| Agents and services | Python 3.11+ (developed on 3.15), Pydantic v2 | Typed contracts with `extra="forbid"`; statuses are `Literal` types that cannot hold anything else |
| Local inference | Ollama, `qwen3:8b` | The official `ollama` Python SDK. No cloud or paid LLM API, and no API keys |
| Retrieval | BM25, implemented in each project | Citation IDs such as `FMI-COMP@2025.1#3.3` or `RCS-IDV@2026.1#3.2`. Document versions are chosen by the claim or the proposal's date, never by the model |
| Workflow and audit | SQLite (standard library) | WAL mode; immutable tables, governance triggers and a hash-chained event log |
| User interfaces | Streamlit | Claims app (:8501), report viewer (:8502), Business portal (:8510) and Risk portal (:8511), all bound to `127.0.0.1` |
| Integration | Standard-library HTTP servers | The claims adapter (:7770) and the operations gateway (:7780) implement Hermes3D's Custom Runtime contract. Both check the `Host` header and browser origins before doing any work ([security](security-and-governance.md#deployment-boundaries)) |
| 3D monitoring (optional) | Hermes3D fork (Next.js, Node.js) | Shows recorded status and hand-offs; no approvals happen there |

## The three agents

| | Claims Review Agent | Business Operations Agent | Risk & Compliance Agent |
|---|---|---|---|
| **Responsibility** | Preliminary review of one fictional motor claim: gaps, relevant policy wording, follow-up questions | Analyse a proposal, ask the Risk department questions, consolidate its findings into a recommendation | Assess the proposal against internal guidance and controls, with evidence-backed findings and severities |
| **Tools (read-only)** | `get_claim`, `check_claim_completeness`, `search_policy`, scoped to one claim | `search_knowledge`, `get_knowledge_section`, `list_knowledge_documents` (business and shared documents) | The same, plus `get_control_information` (risk and shared documents, including confidential ones) |
| **Hands its work to** | The claims officer | The Risk Agent (through the workflow), then the human checkpoints | The Business Agent (through the workflow) |
| **Can never** | Approve, reject, pay or decide liability | Approve, drop or reword a risk finding, or accept risk | Approve its own findings, waive or downgrade a control, or reveal confidential text outside Risk |

**Code, not the model, decides:**

- missing fields;
- finding IDs and completeness;
- which documents were retrieved;
- the mandatory Risk consultation;
- the minimum severity for a stated effect on a control (from the fictional risk policy,
  RMP-POLICY 5.1, and the key-control list).

The model investigates, drafts and suggests.

## The collaborative workflow

The Business Manager submits a proposal. Each agent produces a typed output, which code
validates. The workflow definition then decides the next state.

```mermaid
stateDiagram-v2
    [*] --> business_analysis: Business Manager submits
    business_analysis --> risk_consultation: Business Agent analysis (consultation request)
    risk_consultation --> business_consolidation: Risk Agent assessment complete
    risk_consultation --> risk_consultation_failed: incomplete, failed or fallback
    business_consolidation --> awaiting_risk_review: package for review
    awaiting_risk_review --> awaiting_business_decision: Risk Officer accepts
    awaiting_risk_review --> returned_for_revision: Risk Officer returns
    awaiting_business_decision --> approved_for_planning: Business Approver approves
    awaiting_business_decision --> rejected: Business Approver rejects
    awaiting_business_decision --> returned_for_revision: Business Approver returns
    returned_for_revision --> business_analysis: resubmitted (new revision)
    risk_consultation_failed --> risk_consultation: human retry
    approved_for_planning --> [*]
    rejected --> [*]
```

This diagram is simplified. Retries, withdrawals and the other failure states are in the
lab's [architecture](../insurance-multi-agent-operations-lab/docs/architecture.md#34-workflow-engine).

- **Automated states** are advanced by a single runner, because one local model serves every
  agent.
- **The `awaiting_*` states are human checkpoints.** Only the Approval Service can leave them,
  and only with a valid human decision.
- **A failed or incomplete Risk consultation** cannot reach a checkpoint. It waits for a person
  to retry or withdraw it.
- **`approved_for_planning` is deliberately not "implemented".** Implementation is out of scope.

## The claims review pipeline

1. **Deterministic validation.** Absent, null, empty and invalid values are kept distinct.
   Conditional rules apply, such as a police report for theft.
2. **The agent investigates with tools.** It chooses which tools to call and writes its own
   search queries. Code executes the calls, with validated arguments, one claim in scope and a
   call budget.
3. **The agent drafts a structured review.** The draft follows Ollama structured outputs and is
   validated with Pydantic.
4. **Guardrails clean the draft.** They remove decision language, echoed injections, values not
   found in the evidence, and citations to clauses that were never retrieved. Every removal is
   shown.
5. **The report and audit record are written.** The report's status is always "Human Review
   Required", and the audit record holds the report's SHA-256.

If the model is unavailable or its output is invalid, the officer still receives a complete
rules-only report, labelled as such.

## Interfaces

| Interface | Who uses it | What it can do |
|---|---|---|
| Claims app and `claims-assistant` CLI | Claims officer | Review a claim. Record that the review was read (an acknowledgement, never a claim decision) |
| Business portal and `opslab` CLI | Business Manager, Business Approver | Submit and resubmit proposals; read the recommendation and risk findings; record the business decision |
| Risk portal and `opslab` CLI | Risk Officer | Read the assessment and its evidence; accept it, accept it with conditions, or return it |
| Operations gateway and Hermes3D | AI operations staff | Watch the agents' recorded status and hand-offs. Read short summaries. Open links into the portals. **Read-only**: typing "approve" there changes nothing |
