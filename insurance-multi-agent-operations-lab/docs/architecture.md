# Architecture: Insurance Multi-Agent Operations Lab

> **Status:** design for Milestones 1–6, all now built (see `docs/roadmap.md`). Where this
> design and an as-built reference differ, the as-built reference wins.
>
> - **M1 is implemented:** contracts, the SQLite store, the workflow engine, the human
>   approval service and resume. Its as-built reference is `docs/workflow-engine.md`.
> - **M2 is implemented:** the fictional knowledge base, access-controlled, versioned and
>   cited retrieval, and evidence checks in every agent step. Its as-built reference is
>   `docs/knowledge-base.md`.
> - **Also implemented**, each with its as-built reference: the agents (M3, `docs/agents.md`),
>   the CLI (M4, `docs/cli.md`), the portals (M5, `docs/portals.md`) and the Hermes3D AI
>   Operations Centre gateway (M6, `docs/gateway.md`).
>
> All organisations, people, documents and data are fictional (insurer "FMI").

## 1. Goals and non-goals

**Goals**

- Several department agents with separate responsibilities, instructions, tools and permissions,
  all served by one local model (Ollama `qwen3:8b`).
- Explicit, persistent, auditable workflows. State survives restarts, and every step can be traced.
- Structured, typed communication between agents, routed only by the orchestrator.
- Mandatory human checkpoints. No agent approves its own work, waives a control, makes a claims
  decision or bypasses an approval.
- Hermes3D as the **AI Operations Centre**, a monitoring view for the AI/Technology department.
  Human employees in other departments work in **department portals**.

**Non-goals (for now)**

- Real authentication, multi-user networking, cloud deployment or paid model APIs.
- Agents implementing changes. The system ends at a recorded human decision.
- Changing v1's behaviour. The Claims Review Agent reuses v1 unmodified.

## 2. System context

```mermaid
flowchart TB
    subgraph humans["Human employees (fictional FMI staff)"]
        bm([Business Manager])
        ro([Risk Officer])
        ba([Business Approver])
        ai([AI/Tech operations staff])
    end

    subgraph portals["Department portals (Streamlit, localhost)"]
        bp["Business Operations Portal :8510<br/>submit proposals, final business decision"]
        rp["Risk & Compliance Portal :8511<br/>review risk findings, risk sign-off"]
    end

    h3d["Hermes3D AI Operations Centre :3000<br/>agent status, short summaries, links (read-only)"]

    subgraph lab["ops_lab (this repository)"]
        gw["Hermes3D gateway :7780<br/>Custom Runtime contract, 3 agents"]
        orch["Orchestrator<br/>workflow engine + runner"]
        appr["Approval service<br/>gate rules enforced in code"]
        agents["Agents<br/>Business Ops / Risk & Compliance / Claims Review"]
        kb["Knowledge base<br/>fictional guidance + BM25 retrieval"]
        store[("SQLite system of record<br/>workflows, messages, artifacts,<br/>approvals, hash-chained events")]
    end

    v1["Claims Assistant v1 (frozen)<br/>ReviewService"]
    ollama["Ollama :11434<br/>qwen3:8b"]

    bm --> bp
    ba --> bp
    ro --> rp
    ai --> h3d
    bp --> orch
    rp --> appr
    bp --> appr
    h3d --> gw --> store
    orch --> agents
    orch --> appr
    agents --> kb
    agents --> ollama
    agents -->|"claims agent only"| v1
    orch --> store
    appr --> store
```

**Who does what**

| Place | Who uses it | What they can do |
|---|---|---|
| Business Operations Portal | Business Manager, Business Approver | Submit a proposal; read the consolidated recommendation and the risk findings; record the final business decision. |
| Risk & Compliance Portal | Risk Officer | Read the risk assessment and its evidence; accept it, accept it with conditions, or return it. |
| Hermes3D | AI/Technology staff | Watch agent status and activity; read short deterministic summaries; open trusted portal links. **No approvals happen in Hermes3D.** |
| CLI (`opslab`, M4) | Developers and learners | Submit, run the agents, inspect outputs, evidence, messages, metrics and the audit log, and make the simulated human decisions (`docs/cli.md`). |

## 3. Component design

### 3.1 Package layout

`[M1]`–`[M5]` mark what is built. Everything else is planned.

```
src/ops_lab/
  config.py, canonical.py, ids.py, staff.py   [M1] settings, hashing, IDs, staff directory
  contracts/             [M1] Pydantic schemas: principals, messages + routing, artefacts
  store/                 [M1] SQLite schema + governance triggers, store, hash-chained event log
  workflows/             [M1] definitions, rules, engine (runner), approvals, integrity
  agents/ports.py        [M1/M2] agent interfaces (input models + a KnowledgeSession in, contracts out)
  safety.py              [M2] prompt-injection and confidential-leak detection
  knowledge/             [M2] loader, catalogue, access control, BM25, sessions, citations, CLI
  errors.py              [M3] ControlledError: messages written for the audit log
  llm/                   [M3] ChatClient protocol, Ollama client, toolbox, bounded tool-calling loop
  agents/                [M3] prompts, drafts, knowledge tools, guardrail, business.py, risk.py, runtime.py
                         (claims_review planned)
  knowledge/evidence.py  [M3] citation, control, quote and confidential-disclosure checks
  metrics.py, demo.py    [M3] measured workflow metrics; the PRP-0001 demonstration
  app/                   [M4] application layer shared by every front end: LabApp, read models,
                         human actions, runner (lock, recovery, model check), identity, access
  cli/, __main__.py      [M4] the `opslab` command line (docs/cli.md)
  gateway/               [M6] read-only Hermes3D Custom Runtime for all three agents, the
                         fmi-ops/1 event feed, Claims chat forwarding (docs/gateway.md)
  portals/               [M5] Streamlit apps: business (:8510), risk (:8511), shared ui kit, launcher
                         (docs/portals.md); built on ops_lab.app only
data/
  staff.json             [M1] fictional staff directory with roles
  knowledge/             [M2] catalogue.json, controls.json, business/*.md, risk/*.md, example_queries.json
  proposals/             [M2] PRP-0001.json, the sample proposal; [M4] PRP-0002.json, a second one
```

### 3.2 Agents

Each agent is a Python class with a fixed **AgentProfile**: id, display name, system instructions,
tool allowlist, corpus scopes, allowed message types and a tool-call budget. Agents are stateless
between steps. Everything they need comes from the workflow's persisted messages and artefacts.

| | Business Operations Agent | Risk & Compliance Agent | Claims Review Agent |
|---|---|---|---|
| Agent id (Hermes3D) | `business-operations` | `risk-compliance` | `claims-review` |
| Responsibility | Analyse business proposals; draft the business case; consolidate specialist input | Assess proposals against internal guidance; identify control weaknesses with evidence | Preliminary claim review (v1) |
| Tools (read-only; M3 as built) | `search_knowledge`, `get_knowledge_section`, `list_knowledge_documents` (the proposal is in the prompt) | the same plus `get_control_information` (the consultation request is in the prompt) | v1's `get_claim`, `check_claim_completeness`, `search_policy` |
| Corpus scope | `business` | `risk` | v1 policy wording |
| May send | `ConsultationRequest` (to Risk, via orchestrator), `ConsolidatedRecommendation` | `ConsultationResponse` only, back to the requester | `ClaimReviewResult` |
| Must never | approve or reject the proposal; decide on risk acceptance; contact humans directly | approve its own findings; waive, downgrade or accept a control gap; mark risk as accepted | approve, reject, pay or decide liability (v1 rules) |
| Implementation | new | new | v1 `ReviewService` via a thin wrapper, `claims` extra |

**Agents never call each other.** An agent produces a typed output. The orchestrator validates it
and decides what happens next. "The Business Agent requests a consultation" means its draft
contains `consultation_questions`, and the workflow definition turns them into a
`ConsultationRequest` routed to the Risk Agent.

**Consultation is mandated by code, not by model choice.** Workflow type
`process_change_proposal` always requires a Risk consultation. The model writes the questions;
it cannot skip the consultation.

### 3.3 Structured communication

Every inter-agent or agent-to-human interaction is an **envelope** stored in `messages`:

```text
MessageEnvelope
  message_id        MSG-<ulid-like>
  workflow_id       WF-0001
  correlation_id    links a response to its request
  type              TaskAssignment | ConsultationRequest | ConsultationResponse |
                    ConsolidatedRecommendation | ApprovalRequest | ApprovalDecision | StatusNotice
  schema_version    "1"
  sender            Principal(kind="agent"|"human"|"system", id)
  recipient         Principal
  created_at        UTC timestamp
  payload           type-specific Pydantic model (validated)
  payload_sha256    hash of canonical JSON payload
```

Key payloads:

- **ConsultationRequest**: proposal reference, the questions (1–5), the context excerpt
  and the specific process steps in scope.
- **ConsultationResponse / RiskAssessment**:
  - a list of `RiskFinding`, each with:
    - `finding_id`, `title`, `description`;
    - `affected_change` (which proposed change);
    - `control_ids` (must exist in the control catalogue);
    - `citations` (must have been retrieved in this run);
    - `severity` (`low|medium|high|critical`) with `severity_rationale`;
    - `suggested_mitigations`.
  - plus `open_questions` and `limitations`.
  - The status is always `"Pending Human Risk Review"`, a `Literal` that cannot be changed.
- **ConsolidatedRecommendation**: business summary, expected benefits (with citations), the
  risk findings included **verbatim by reference** (by `finding_id`; the Business Agent cannot
  rewrite or drop them), proposed mitigations, a decision request, and the status
  `"Pending Human Decision"`.
- **ApprovalDecision** (human only):
  - `checkpoint`, `decision` (`accept|accept_with_conditions|return_for_revision|reject` for
    Risk; `approve|reject|return_for_revision` for Business);
  - `conditions`, `rationale`, `reviewer_id`;
  - `reviewed_artifact_sha256`, the exact package the human saw.

### 3.4 Workflow engine

A workflow definition is an explicit state machine. Each **step** is a function
`(context) -> StepOutcome` that reads persisted inputs, does its work, and returns new artefacts,
messages and an *outcome label*. The definition, not the step, maps the label to the next state.

The runner commits a step's outputs and its state transition in **one SQLite transaction**.
That gives at-most-once commits per step and safe resume: a step that crashed mid-way left
nothing committed and is simply re-run.

`process_change_proposal` v1 (as built in M1):

```mermaid
stateDiagram-v2
    [*] --> business_analysis: Business Manager submits
    business_analysis --> risk_consultation: analysis completed (ConsultationRequest)
    risk_consultation --> business_consolidation: consultation COMPLETED only
    risk_consultation --> risk_consultation_failed: incomplete / failed / attempts exhausted
    business_consolidation --> awaiting_risk_review: ReviewPackage + ApprovalRequest(risk)
    business_analysis --> business_analysis_failed: attempts exhausted
    business_consolidation --> business_consolidation_failed: attempts exhausted
    awaiting_risk_review --> awaiting_business_decision: Risk Officer accepts / with conditions
    awaiting_risk_review --> returned_for_revision: Risk Officer returns
    awaiting_business_decision --> approved_for_planning: Business Approver approves
    awaiting_business_decision --> rejected: Business Approver rejects
    awaiting_business_decision --> returned_for_revision: Business Approver returns
    returned_for_revision --> business_analysis: submitter resubmits (new revision)
    business_analysis_failed --> business_analysis: human retry (AI operator)
    risk_consultation_failed --> risk_consultation: human retry (AI operator / Risk Officer)
    business_consolidation_failed --> business_consolidation: human retry (AI operator)
    returned_for_revision --> withdrawn: submitter withdraws
    risk_consultation_failed --> withdrawn: submitter withdraws
    approved_for_planning --> [*]
    rejected --> [*]
    withdrawn --> [*]
```

The submitter may also withdraw from either gate and from the other `*_failed` states. The
diagram omits those edges for readability.

- Automated states (`business_analysis`, `risk_consultation`, `business_consolidation`) are
  advanced by the **runner**, a single worker because one local model serves all agents.
- `awaiting_*` states are **human checkpoints**. The runner cannot advance them. Only
  `ApprovalService.decide()` can, and only with a valid human decision.
- `approved_for_planning` is deliberately not "implemented". Implementation is out of scope and
  would need its own human-owned workflow.

### 3.5 Human approval checkpoints (enforced in code)

`ApprovalService.decide()` rejects a decision unless **all** of these hold. Each rule has its own
test:

1. The workflow is currently in the matching `awaiting_*` state. Decisions are not replayable,
   and a second decision on the same checkpoint is refused.
2. The decider is a **human** principal from `data/staff.json`. Agent and system principals
   are refused at the type level and again at runtime.
3. The decider holds the checkpoint's required role (`risk_reviewer`, `business_approver`).
4. **Segregation of duties:** the decider is not the proposal's submitter, and the Business
   Approver is not the Risk Officer who signed off.
5. `reviewed_artifact_sha256` equals the hash of the package currently awaiting review, so a
   decision applies only to the exact content the human saw.
6. A rationale is present. Conditions are required for `accept_with_conditions`.
7. *(added in M1)* The workflow passes integrity verification: the audit chain, the hashes,
   and a replay of the state history.
8. *(added in M1)* For the risk checkpoint, the stored consultation behind the package is
   re-read and must be `completed` with a `complete` assessment.

The full list of refusal codes is in `docs/workflow-engine.md`. The database repeats the key
rules as triggers and checks (architecture §3.6).

Agents have **no tool** that writes approvals, changes workflow state or edits findings. The
guardrails also strip decision or waiver language from agent drafts ("approved", "risk
accepted", "control waived", "proceed with implementation") and flag each removal for the
human.

Identity is **simulated**: the portal asks who is acting from the fictional staff directory.
That demonstrates the authorisation model. It is not security. Real deployments need real
authentication (out of scope).

### 3.6 Persistence and audit

SQLite (standard library `sqlite3`), file `var/opslab.db` (git-ignored). WAL mode.

| Table | Purpose |
|---|---|
| `workflows` | id, type, revision, state, `version` (optimistic concurrency), `retry_epoch`, submitter, timestamps |
| `messages` | envelopes (section 3.3), immutable once written |
| `artifacts` | canonical JSON of every agent output and package, with SHA-256 |
| `approvals` | human decisions per checkpoint and revision (unique), with the decider's roles and the staff-directory hash |
| `events` | **append-only, hash-chained** audit log: each row stores `prev_hash` and `hash = sha256(prev_hash + canonical event)`. `verify_chain()` detects edits or deletions. |
| `step_runs` | *(M1)* one row per agent-step attempt (`running`, `succeeded`, `failed` or `abandoned`), used for retries and crash recovery |
| `llm_calls` | *(planned, M3)* per-call metadata (agent, phase, duration, tokens, model, prompt version); no hidden reasoning stored |

Governance triggers (M1) repeat the critical approval rules in the database itself:

- immutable tables;
- human-only approvals at the open checkpoint, never by the submitter;
- a business decision needs an independent risk acceptance;
- final states need the matching decision;
- closed workflows are frozen.

See `docs/workflow-engine.md` for details.

Portals and Hermes3D summaries read from this store. They never rerun an LLM to display
something.

### 3.7 Knowledge base and retrieval

> **As built in M2** (details in `docs/knowledge-base.md`), the design below was refined in
> three ways:
>
> - **Governance metadata moved out of the documents.** Owner and classification
>   (`shared`, `restricted`, `confidential`) live only in the trusted `catalogue.json`, so a
>   document cannot reclassify itself.
> - **Access is decided per section.** Restricted sections of another department open only
>   through a workflow grant. Confidential sections never open to another department.
> - **Retrieval runs through a per-step `KnowledgeSession`.** Its ledger decides what is
>   citable: only passages actually retrieved in that step, from authorised documents in
>   force on the proposal's date. Each step's ledger is stored as a `retrieval_record`
>   artifact.
>
> The original M0 design text follows.

- Markdown documents with front matter (`doc_id`, `version`, `title`, `owner_department`,
  `corpus`, `effective_from`) and numbered sections. Citation IDs are
  `DOC-ID@VERSION#SECTION`, for example `RCF-CTRL@2026.1#4.2`. This is the same convention as v1
  policy clauses.
- BM25 keyword retrieval (standard library), the same approach as v1 for the same reasons: a
  small controlled corpus, explainable `matched_terms`, nothing to download. An embedding model
  is a later evaluation question.
- **Corpus access is a permission:** each agent's retriever is constructed with the corpora its
  profile allows. The Risk Agent cannot cite business marketing material as control evidence,
  and the Business Agent cannot retrieve the full control catalogue.
- A **control catalogue** (structured `controls.json`, mirrored in the control-framework
  document) lets code verify that every `control_id` in a finding exists.
- Document text is **untrusted data**. One fictional document contains an embedded injection
  for testing.

### 3.8 LLM layer

Built in M3. The as-built reference is `docs/agents.md`.

- Same `ChatClient` protocol shape as v1: a small interface, an Ollama SDK implementation and a
  scripted fake for tests. Temperature 0, seed 42, `think=false`, `num_ctx` 12288, a 180 s
  timeout per call.
- Investigate phase: a tool-calling loop with a per-agent allowlist, Pydantic-validated
  arguments, a call budget, a duplicate-call guard, a result size cap and an untrusted-data
  notice on every tool result. It is bounded by rounds, tool calls and a wall-clock budget.
- Draft phase: Ollama structured output against the agent's draft JSON schema. Up to 3
  attempts, each repair prompt listing the problems as field or citation IDs with codes.
- **Failure behaviour:**
  - If the model is unavailable, the step fails with a controlled error. The engine
    retries and then parks the workflow in a `*_failed` state.
  - If the draft is still invalid, the step produces a **labelled deterministic fallback**
    (`produced_by=deterministic_fallback`).
  - A fallback Risk assessment is always incomplete and so goes to
    `risk_consultation_failed`.
  - A fallback Business analysis or consolidation still reaches human review, clearly
    labelled.
  - The step never silently retries with another model.

### 3.9 Hermes3D integration (Milestone 6)

Verified by reading `Hermes3D/src/lib/runtime/custom/provider.ts`
(branch `feature/claims-agent-integration`):

- If `/state` returns an `active` map, Hermes3D creates **one office agent per key** with a
  non-empty model value (`id = key`, `name = titleCase(key)`). Example:
  `{"business-operations": "qwen3:8b", "risk-compliance": "qwen3:8b", "claims-review": "qwen3:8b"}`.
- `chat.send` posts to `/v1/chat/completions` with `role = <agent id>` and
  `session_id = agent:<id>:main`. One gateway can therefore route each office agent's chat by
  `role`.
- `agents.message` / `agents.handoff` are implemented as a templated `chat.send` to the target
  agent. They are UI conveniences, **not** the lab's inter-agent protocol. The gateway treats
  them as ordinary (status) requests.
- There is still no streaming and no runtime-event consumption. Live progress is visible only
  as the office "working" state during a request and via the runtime's own endpoints (the
  adapter's `GET /activity`; the lab gateway's `/ops/*`, M6).

Gateway behaviour (as built in M6; full reference `docs/gateway.md`):
- **Business and Risk: monitoring only**: chat `status`, `workflows`, `WF-0001` and `help` give deterministic
  summaries built from the read-only store; no model is run and nothing can be changed;
- links are built from a trusted localhost registry plus validated IDs, and open portal
  pages directly (deep links);
- an operations feed (`fmi-ops/1`: `/ops/agents`, `/ops/workflows`, `/ops/events?after=`)
  exposes recorded activity with gap-free, replayable sequence numbers;
- the `claims-review` agent keeps v1 behaviour (`Review CLM-1004`). **Change from this design:**
  its chat is forwarded unchanged to the existing `hermes3d-claims-adapter` on :7770, rather
  than the gateway calling `ReviewService` itself. This keeps a single claims code path (the
  adapter's lock, observed client, snapshots and viewer links) and needs no adapter change;
- **Claims Review chat can start a claims review** through the adapter, exactly as when
  Hermes3D connects to the adapter directly.
- Hermes3D does not animate backend activity by itself. A fork change that makes it consume
  the feed was designed on 2026-11-13 (`docs/gateway.md` §11) and is developed separately on a
  fork branch.

## 4. Reuse of existing components

| Need | Decision | Why |
|---|---|---|
| Claims review | **Reuse v1 `ReviewService` unchanged**, installed editable as an optional `claims` extra, as the adapter does | No duplicated claims logic. v1 is frozen and tested. |
| Ollama client, tool loop, BM25, guardrail patterns | **Re-implement the same patterns in `ops_lab`**, keeping v1's interfaces and conventions | v1's versions are claims-shaped (`PolicyClause.product_id`, the claims `Settings`, claim-scoped toolbox). Coupling the lab core to a frozen claims package would block the business/risk workflow from evolving, and would make the core depend on claims data. Each is small, well understood and test-covered. |
| Summaries and trusted links | Same design as the adapter: a deterministic summary and a `DEPARTMENT_APPS`-style registry | Proven, safe pattern |
| Snapshot plus hash verification | Generalised to all artefacts (`artifacts.sha256`, `events` hash chain) | Proven pattern, extended |

The lab core (Business → Risk → Human Review) runs **without** v1 installed. Only the claims
agent needs it.

## 5. Orchestration engine decision (LangGraph evaluation)

**Question:** should the orchestrator be built on LangGraph?

**Evidence gathered on 2026-11-12:**
- LangGraph 1.2.20 and `langgraph-checkpoint-sqlite` 3.1.3 are current on PyPI.
- Installing them on this machine's **Python 3.15** fails. The chain
  `langgraph → langchain-core → langsmith` requires `zstandard`, which has no cp315 wheel and
  fails to build without a C toolchain. All other compiled dependencies (`orjson`, `xxhash`,
  `ormsgpack`, `uuid-utils`, `pydantic-core`) have cp315 wheels. This was verified in a
  throwaway venv; nothing was installed into any project.
- Only Python 3.15 is installed (`py -0p`).

**What LangGraph would give us:**
- graph definition;
- checkpointing (`SqliteSaver`);
- `interrupt()` / `Command(resume=…)` for human-in-the-loop;
- streaming of node updates;
- recognisable industry vocabulary.

**Why it is not the right core for Milestones 1–4:**
1. **Installation blocker** on the project's Python. Working around it means installing a
   second interpreter (3.13) just for this project.
2. **Checkpoints are not an audit record.** LangGraph's checkpoints are serialised framework
   state, optimised for resuming, not for a human-readable, tamper-evident business record. We
   need our own system of record (section 3.6) regardless, and that would mean two persistence
   stores that can disagree.
3. **The approval gate must be domain code anyway.** `interrupt()` pauses a graph, but it does
   not know about roles, segregation of duties or the reviewed-artefact hash. Those rules live
   in `ApprovalService` either way.
4. **Resume semantics need care.** On resume, LangGraph re-executes the interrupted node from
   its start. Any LLM call or side effect before the `interrupt()` runs again. That is
   manageable, but it is a sharp edge in a workflow whose steps are slow LLM calls.
5. **Dependency surface.** It pulls in `langchain-core` and `langsmith`, a tracing client. The
   lab's local-only principle would require verifying that tracing stays off. The lab needs
   neither LangChain model wrappers nor its tool abstractions. We use the Ollama SDK directly,
   as v1 does.
6. **The workflow is small.** It is a linear state machine with two human gates and one
   revision loop. A transparent engine is about 300 lines and is fully explainable.

**Decision (2026-11-12: Option A; implemented in M1):**
- Build a small explicit engine on SQLite, behind a `WorkflowEngine` interface.
- Design steps as pure `(context) -> StepResult` functions with typed state. Those map 1:1 onto
  LangGraph nodes, and our `awaiting_*` states map onto `interrupt()` points.
- **Revisit LangGraph at Milestone 8**, when workflows gain branching, parallel consultations
  (Risk plus Claims) or sub-graphs. Do it as a spike: a `LangGraphEngine` implementing the same
  interface, in a Python 3.13 venv, with the same test suite.

**Option B (LangGraph now; not chosen):**
1. Install Python 3.13 via the Python install manager.
2. Create the lab `.venv` on 3.13.
3. Use LangGraph for control flow and `SqliteSaver` for resume.
4. Keep the SQLite system of record and `ApprovalService` exactly as designed.
5. Make every step idempotent against the system of record so resume re-execution is harmless.

This costs roughly one extra milestone of integration work.

## 6. Security and safety model (summary)

- Least privilege per agent: tool allowlist, corpus scope, message types and a call budget.
- Untrusted inputs: proposal text and documents pass through injection detection. Matching
  sentences are withheld and flagged.
- Output guardrails:
  - schema validation;
  - citations must have been retrieved in this run;
  - control IDs must exist;
  - quotes must be verbatim text of the cited section;
  - no confidential quote, verbatim run or confidential-only figure may leave the Risk
    department;
  - every change in scope must be covered by a finding or a cited no-finding rationale;
  - consolidation positions must respect finding severity (RMP-POLICY 5.1);
  - decision, waiver and implementation language is removed and flagged;
  - risk findings cannot be dropped or rewritten during consolidation (included by ID, and code
    checks that the set is complete).
- Statuses are `Literal` types that only a human decision can move past.
- Everything is localhost-only, with trusted link registries and Markdown-escaped summaries.

## 7. Configuration

`OPSLAB_*` environment variables, with safe defaults so a fresh clone runs:

- `OPSLAB_OLLAMA_HOST`, `OPSLAB_OLLAMA_MODEL=qwen3:8b`, `OPSLAB_OLLAMA_TIMEOUT_SECONDS`,
  `OPSLAB_OLLAMA_TEMPERATURE`, `OPSLAB_OLLAMA_SEED`, `OPSLAB_OLLAMA_NUM_CTX`, `OPSLAB_OLLAMA_THINK`;
- `OPSLAB_DB_PATH=var/opslab.db`, `OPSLAB_DOCUMENTS_DIR`, `OPSLAB_STAFF_PATH`;
- `OPSLAB_GATEWAY_PORT=7780`, `OPSLAB_BUSINESS_PORTAL_URL`, `OPSLAB_RISK_PORTAL_URL`,
  `OPSLAB_CLAIMS_VIEWER_URL`, `OPSLAB_CLAIMS_ADAPTER_URL`, `OPSLAB_GATEWAY_ALLOWED_ORIGINS` (M6).

`OLLAMA_HOST` is never read, as in v1, because the Ollama server uses it as its bind address.
v1's `CLAIMS_*` variables continue to configure the claims agent.
