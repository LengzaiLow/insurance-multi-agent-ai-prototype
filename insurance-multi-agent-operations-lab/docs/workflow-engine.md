# Workflow engine, contracts and approvals (M1 as built)

This is the reference for what Milestone 1 implemented. The design rationale is in
`docs/architecture.md`, and the plan is in `docs/roadmap.md`.

## Module map

```
src/ops_lab/
  config.py            Settings from OPSLAB_* variables (DB path, staff path, attempt budget)
  canonical.py         canonical JSON + SHA-256 (everything hashed goes through here)
  ids.py               WF-0001 / MSG-… / ART-… / APR-… / EVT-… / RUN-… and UTC timestamps
  staff.py             fictional staff directory + roles (data/staff.json)
  contracts/           principals, artifacts, messages + routing rules (Pydantic v2, frozen)
  agents/ports.py      the only interface agents get: input models + a KnowledgeSession in, contracts out
  knowledge/           (M2) see docs/knowledge-base.md
  safety.py            (M2) prompt-injection and confidential-leak detection
  store/               SQLite schema + governance triggers, SqliteStore, hash-chained events
  workflows/
    model.py           engine-agnostic: WorkflowDefinition, Transition, authorise_transition, StepSpec
    rules.py           pure rules: mandated consultation, classification, consolidation completeness
    evidence.py        (M2) citation, control and confidential-leak checks on agent outputs
    process_change.py  the process_change_proposal definition and its three steps
    transitions.py     the ONLY code that changes workflows.state
    integrity.py       replay + hash verification (verify_workflow)
    engine.py          WorkflowEngine protocol + SqliteWorkflowEngine (runner, retries, recovery)
    service.py         WorkflowService: submit, resubmit, withdraw, retry
    approvals.py       ApprovalService: the only way past a human checkpoint
```

Dependencies only point downwards: `engine/service/approvals → transitions/integrity →
process_change → rules/model → contracts`. A LangGraph engine (M8) would replace only
`engine.py`.

## States

| Category | States | Who moves it on |
|---|---|---|
| Automated | `business_analysis`, `risk_consultation`, `business_consolidation` | the runner (`system:orchestrator`), from the step's outcome label |
| Human gates | `awaiting_risk_review`, `awaiting_business_decision` | `ApprovalService` only, with a recorded human approval |
| Attention | `returned_for_revision`, `business_analysis_failed`, `risk_consultation_failed`, `business_consolidation_failed` | a human (resubmit, retry or withdraw) |
| Terminal | `approved_for_planning`, `rejected`, `withdrawn` | nobody (frozen by a database trigger) |

`WorkflowDefinition` validates itself when it is constructed, and refuses definitions where:
- a system actor could leave a gate;
- a human could leave an automated state;
- a terminal state has an exit;
- a checkpoint transition does not require the checkpoint's role.

Tests prove the following on the real definition:
- `approved_for_planning` is unreachable if either gate is removed from the graph;
- consolidation is entered only from `consultation_completed` (or a human retry of
  consolidation itself);
- `risk_consultation_failed` can only be retried or withdrawn.

## Messages and routing

| Type | Sender → recipient | Notes |
|---|---|---|
| `task_assignment` | orchestrator → agent | written when a step starts |
| `consultation_request` | Business Agent → Risk Agent | always includes the mandated `Q-1` and every change ID |
| `consultation_response` | Risk Agent → Business Agent | `completed` / `incomplete` / `failed`; fields must agree with the outcome |
| `consultation_response` | orchestrator → Business Agent | **`failed` only**, when every attempt errored |
| `claim_review_request` / `claim_review_result` | Business ↔ Claims Review Agent | the contract is ready for M6/M8; the result keeps v1's "Human Review Required" |
| `approval_request` | orchestrator / approval service → role queue | the role must match the checkpoint; pins the package hash |
| `approval_decision` | **human only** → approval service | also enforced by a SQL `CHECK` |
| `status_notice` | system → human / agent / role | informational, never a decision |

Routing is checked when a message is built *and* when it is read back from the database.

## Artifacts

| Kind | Only producer | Status (a `Literal`) |
|---|---|---|
| `proposal` | a human | – |
| `business_analysis` | Business Agent | "Draft - Pending Risk Consultation" |
| `risk_assessment` | Risk Agent | "Pending Human Risk Review"; `completeness` = `complete` or `incomplete` |
| `consolidated_recommendation` | Business Agent | "Pending Human Decision" |
| `review_package` | orchestrator | "Pending Human Risk Review"; `consultation_outcome` can only be `completed` |
| `decision_package` | approval service | "Pending Human Decision" |
| `retrieval_record` (M2) | orchestrator | none; the ledger of one agent step: grants, queries, passages with hashes, denials, withheld injections, verified citations |

Since M2, each agent step stores a `retrieval_record` alongside the agent's output.
`ConsultationRequest.evidence_ref` and `ConsultationResponse.evidence_ref` point at the
records for the analysis and the consultation, and `ReviewPackage.evidence_refs` pins all
three. A step whose output cites anything not verified by its session is rejected
(`step.output_rejected`). See `docs/knowledge-base.md`.

**The one write a step may make.** `StepContext.record_access_denial(agent, denial)`
appends a `knowledge.access_denied` event immediately, in its own transaction. Every agent
session reports refused reads through it. The hook is append-only and limited to that single
event type. It exists so that refused access survives rejected outputs, failures and crashes;
everything else a step produces is still committed only in the engine's single transaction.

**Failure messages are audit-safe.** `engine.describe_error` records Pydantic validation
failures as field locations and rules only, never the rejected input values. Agent output can
contain text the reader's department may not see. Since M3, an exception's message is logged
only if it is a `ControlledError` (`ops_lab.errors`), whose messages are written for the audit
log. Any other exception is logged as its type name with "(details withheld from the audit
log)", so text from the Ollama SDK or the model never reaches the event chain.

**Agent telemetry (M3).** `StepContext.record_agent_event` appends `agent.llm_call`,
`agent.tool_call`, `agent.input_sanitised` and `agent.run` events in their own small
transactions. They are size-limited and type-checked, and carry metadata only (timings,
tokens, codes, audit-safe tool arguments), never model text. `ops_lab.metrics` reads them back.

## How a failed or incomplete consultation is kept from passing as a success

1. **Port contract.** `RiskConsultationCompleted` requires an assessment marked
   `complete`. `RiskConsultationIncomplete` requires a partial one marked `incomplete`.
2. **Assessment contract.** A `complete` assessment must have been produced by the model
   (not a fallback), answer the questions, and report findings or an explicit
   no-findings rationale. Every finding needs control IDs and citations.
3. **Classification** (`rules.classify_consultation`) can only downgrade:
   - unanswered or unasked questions, or findings outside the scope, make it `incomplete`
     (with a `consultation.downgraded` event);
   - an assessment of a different request makes it `failed`.
4. **Message contract.** `ConsultationResponse` fields must agree with the outcome, and
   the system can only ever send `failed`.
5. **State machine.** `incomplete`, `failed` and exhausted all lead to
   `risk_consultation_failed`. There is no transition from there to consolidation or to any
   gate.
6. **Package contract.** `ReviewPackage.consultation_outcome` is `Literal["completed"]`.
7. **Approval service.** Before a risk decision, it re-reads the consultation response and
   the assessment from the store and refuses (`consultation_not_completed`) unless they are
   completed and complete.

## Approval refusal codes

Every refusal raises `ApprovalRefused(code, message)` and writes an `approval.refused` event.

`invalid_checkpoint`, `not_human`, `unknown_staff`, `inactive_staff`, `unknown_workflow`,
`integrity_failure`, `already_decided`, `wrong_state`, `missing_role`, `submitter_conflict`,
`same_reviewer_conflict`, `invalid_decision`, `missing_rationale`, `missing_conditions`,
`unexpected_conditions`, `no_open_request`, `stale_package`, `consultation_not_completed`,
`evidence_not_verified` (M2: an assessment citation is missing from the Risk Agent's pinned
retrieval record), `package_mismatch`.

`WorkflowService` refusals raise `TransitionRefused` and write `transition.refused`. Their
codes are:

`transition_not_defined`, `agent_cannot_change_state`, `system_only`, `human_only`,
`unknown_staff`, `inactive_staff`, `missing_role`, `submitter_only`, `approval_required`,
`approval_mismatch`, `submitter_mismatch`, `unknown_workflow`.

## Database backstop (schema v1)

These triggers and checks hold even for code or scripts that bypass the services:

- artifacts, messages, approvals and events cannot be updated or deleted;
- workflows and step runs cannot be deleted;
- finished step runs are final;
- closed workflows are frozen, and new workflows cannot start at or past a gate;
- `awaiting_business_decision` requires a recorded risk acceptance;
- `approved_for_planning` and `rejected` require the matching business decision;
- approvals can only be made by a human, only while the workflow waits at that checkpoint for
  that revision, never by the submitter, and a business decision requires a risk acceptance
  by a different person;
- `approval_decision` messages need a human sender.

Someone with file access can drop triggers. `verify_workflow` detects that: missing triggers,
a broken event chain, hash mismatches, state that disagrees with the replayed audit trail,
gate transitions without approvals, and approvals not linked to any transition. The engine,
`WorkflowService` and `ApprovalService` all refuse to act on a workflow that fails
verification.

## Restart and resume

- Each step runs in three phases:
  1. **start**, committed: a step run, a task assignment and an event;
  2. **agent work**, with no transaction open;
  3. **commit**: outputs, the step run's success and the state transition, in one
     transaction.
- If the process dies in phase 2 or 3, nothing partial remains, and the step run stays
  `running`.
- At start-up, `engine.recover()` marks such runs `abandoned`, which counts as an attempt.
  `engine.run_pending()` then continues every workflow in an automated state.
  `run_workflow()` refuses to start while a run is marked `running`, so it never guesses.
- After `max_attempts` (default 3) failed or abandoned attempts, the step's `on_exhausted`
  outcome moves the workflow to its `*_failed` state, with an explicit failure message.
  A human `retry` restarts the attempt budget by incrementing `retry_epoch`.
- Gates need nothing special. State, packages and approval requests are all in SQLite, so
  a restarted `ApprovalService` continues exactly where it stopped.

## Using it

Since M4, use the operational CLI: `opslab submit`, `run`, `review`, `decide` and the other
commands described in `docs/cli.md`. From Python (for example in a notebook or a future
portal), use the application layer rather than wiring the services by hand:

```python
from ops_lab.app import LabApp, acting_as, actions, queries, runner

with LabApp.open() as app:                       # settings, store, staff, knowledge, services
    me = acting_as(app.staff, "STF-006")          # simulated identity
    workflow = actions.submit(app, "data/proposals/PRP-0002.json", me).workflow
    runner.run_once(app)                          # lock, recover(), model check, run_pending()
    view = queries.checkpoint_view(app, workflow.workflow_id)   # what the human must review
    request = actions.prepare_decision(
        app, workflow.workflow_id, actor=acting_as(app.staff, "STF-003"), checkpoint="risk_review",
        decision="accept", rationale="...", package=view.checkpoint.package_sha256)
    actions.decide(app, request)                  # ApprovalService.decide() checks every rule
```

`build_ollama_ports` gives the real M3 agents (Ollama `qwen3:8b`; see `docs/agents.md`).
The tests use the scripted agents in `tests/fakes.py`, or the real agents with a scripted
model (`ScriptedChatClient`), so every path is exercised without Ollama.

**Progress observer (M4).** `SqliteWorkflowEngine(..., observer=f)` calls
`f(event_type, workflow_id, data)` after each step event is committed. It is display-only,
gets a copy of audit-safe metadata, and cannot affect the step. An exception it raises is
logged by type and ignored.
