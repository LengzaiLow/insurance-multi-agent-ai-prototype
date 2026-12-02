# Operational CLI and application layer (M4 as built)

`opslab` operates the lab end to end without writing Python: submit proposals, run the
agents, inspect what they did, and make the simulated human decisions. It is a thin front
end over a new **application layer** (`ops_lab.app`), which the M5 Streamlit portals will
reuse. Every change still goes through the M1 services and the engine. The CLI adds no rule
of its own that the services would not enforce.

## Architecture

```
opslab (ops_lab.cli)          parse arguments, print text: no business rules, no database writes
   |
ops_lab.app                   shared by the CLI now and the portals (M5) later
   context.LabApp             opens settings, store, staff, knowledge base, services, engine
   queries                    read models: lists, details, findings, evidence, messages, audit,
                              review packages, provenance (model output vs fallback). Read-only.
   actions                    input checks, then WorkflowService / ApprovalService
   runner                     single-runner lock, recovery, model check, run / watch
   identity, access, explain  simulated "acting as", what a person may read, refusal explanations
   |
M1-M3 core                    WorkflowService, ApprovalService, SqliteWorkflowEngine, agents, knowledge
```

A unit test scans `ops_lab/app` and `ops_lab/cli` and fails if either uses `transaction(`,
`insert_`, `update_workflow`, `append_event`, `apply_transition`, `sqlite3` or `.execute(`.
Front ends can only read through `SqliteStore` queries and act through the services.

**Engine change (additive).** `SqliteWorkflowEngine` accepts an optional progress
`observer(event_type, workflow_id, data)`. It is called *after* each step event is committed
(`step.started`, `agent.*`, `step.succeeded`, `step.failed`, `step.output_rejected`,
`step.exhausted`, `step.abandoned`), with the same audit-safe metadata as the event log.
It is display-only. It receives a copy of the data, and an exception it raises is logged by
type and ignored. `opslab run` uses it to show the agents working live.

## Commands

| Command | Who | What it does |
|---|---|---|
| `staff` | anyone | the fictional staff, roles and departments |
| `llm-status` | anyone | Ollama reachable, model pulled, tool calling supported |
| `submit FILE --as STF` | Business Manager (the file's submitter) | create a workflow (`--run` to start the agents) |
| `run [WF...] [--watch] [--wait-lock S]` | the runner | recover interrupted steps, check the model, run agents to the next stop (`--wait-lock` waits for a finishing runner; the portals' background runs use it) |
| `list [--open] [--state S]` | anyone | every workflow, its state and who it waits for |
| `show WF` | anyone | state, next actions, every step attempt, artifacts with hashes and provenance, decisions, integrity |
| `findings WF [--revision N]` | anyone | analysis, consultation (questions, findings, quotes, verified citations), recommendation |
| `evidence WF` | anyone | each step's retrieval record: searches, passages, refusals, withheld injections |
| `citation ID [--as STF] [--workflow WF]` | depends on department | one section's text, by the classification rules below |
| `messages WF` | anyone | every typed message, plus the handoffs (state changes) |
| `metrics WF [--json]` | anyone | measured model and tool metrics, attempts, time to each state |
| `audit [WF] [--type P] [--limit N]` | anyone | the hash-chained audit log, and whether the chain is intact |
| `verify [WF...]` | anyone | chain, triggers, hashes, state replay, approval linkage |
| `review WF [--as STF]` | anyone | the package awaiting a decision, its full SHA-256, and an advisory eligibility check |
| `decide WF --as STF --checkpoint C --decision D --rationale R --package-sha256 H` | Risk Reviewer / Business Approver | record a decision through the Approval Service |
| `resubmit WF FILE --as STF` | the submitter | new revision after a return for revision |
| `retry WF --as STF --reason R` | AI Operator (Risk Reviewer for consultations) | retry a failed step |
| `withdraw WF --as STF --reason R` | the submitter | withdraw the proposal |

Every command has `--help` with examples. `--db PATH` selects another database (default
`OPSLAB_DB_PATH`, otherwise `var/opslab.db`). Read commands never create a database, and
`staff`, `llm-status` and `citation` (without `--workflow`) do not open one.

**Exit codes:** 0 success; 1 refused, failed verification, not found or cancelled; 2 input,
configuration or environment problem (nothing attempted); 130 interrupted.

## Human decisions are tied to what was reviewed

1. `opslab review WF --as STF` prints the package awaiting the decision and its **full
   SHA-256**. It also lists every artifact the package pins (proposal, analysis, assessment,
   recommendation, the three evidence records) and renders exactly those pinned outputs,
   never "whatever is newest".
2. `opslab decide ... --package-sha256 <hash>` must quote that hash. A prefix is not accepted.
   The CLI shows the decision and asks you to **type the workflow ID** to confirm. Without a
   terminal, `--yes` is required, so a decision is never recorded by accident.
3. `ApprovalService.decide()` re-checks everything:
   - role, active staff and segregation of duties;
   - state, revision and that the checkpoint has not been decided already;
   - that the hash equals the package awaiting the decision (otherwise `stale_package`);
   - for the risk review, that the consultation was completed with verified evidence.
4. A refusal is printed with its code, the rule, why the rule exists and what to do next, and
   is recorded as `approval.refused` (or `transition.refused`). Malformed input (a typo in an
   ID or hash) is rejected *before* the service is called and is not recorded.

### Choosing the decision (reviewer guidance)

The Approval Service checks *who* decides, *on what* and *in which state*. It cannot check
whether the AI's risk assessment is right. That is the Risk Reviewer's job. Code verifies
that citations were retrieved and quotes are verbatim, but not that a finding names the
**applicable** control or the **right severity** under RMP-POLICY 5.1. M4's live runs
produced findings that passed every check while naming a real but inapplicable control, and
severities that were inconsistent within and across runs.

| What the reviewer finds | Recommended decision |
|---|---|
| Findings are correct and complete; risks are acceptable as stated | `accept` |
| Findings are correct; the business must also meet specific requirements | `accept_with_conditions` |
| **Materially incorrect control mappings, mis-rated severities, or a missing or spurious finding** | **`return_for_revision`** |

**Why not accept with conditions that "fix" the mapping?**
- The assessment artifact is immutable and hash-pinned. Conditions are recorded *next to* it,
  but the wrong control IDs and severities stay in the record that the Business Approver,
  the audit trail and every later reader rely on.
- An acceptance would present a flawed AI assessment as accepted.
- Conditions are for requirements on the *change*, not corrections to the *assessment*.

**What to do instead.** Return the proposal with a rationale naming the incorrect mappings,
so the submitter can resubmit a revision and a new consultation produces a new assessment.
That revision gets a new package and a new hash. If the agents keep mislabelling a control,
record it as an evaluation finding (roadmap: standing priority).

## Simulated identity

`--as STF-xxx` names a fictional person from `data/staff.json`. Nothing checks that you are
that person. It demonstrates the authorisation rules (roles, submitter-only actions,
segregation of duties); it is **not authentication**. The CLI prints this notice whenever it
acts as someone. Malformed IDs are rejected as typos. Well-formed unknown or inactive IDs go
to the services, which refuse and record them.

## The runner

- **One runner per database.** `opslab run` takes an operating-system lock on
  `<database>.runner.lock` before it recovers or runs anything. A second runner is refused
  (`RUNNER BUSY`), so it can never mark the first runner's in-progress step as abandoned. The
  OS releases the lock when the process ends, even after a crash.
- **Recovery first.** Step runs left `running` by a dead process are marked `abandoned`
  (`step.abandoned`); each counts as one attempt and the step runs again from its stored
  inputs. Outputs are only ever committed in one transaction at the end of a step, so
  nothing is duplicated.
- **Model check.** If Ollama or the model is not ready, no step is started, so no attempt is
  used up. `--watch` waits and checks again on each poll.
- **Ctrl+C.** The step in progress is not committed. The runner still holds the lock, so it
  marks the attempt abandoned at once and exits with code 130.
- **Progress.** Each step start and finish, each tool call and model round, refused access,
  withheld text, and the agent's outcome (`MODEL OUTPUT` or `DETERMINISTIC FALLBACK`) are
  printed as they happen. `--quiet` hides the tool-level lines.

## What a person may read

Listing views (`findings`, `evidence`, `review`, `show`) print citation IDs, classification,
verification status and, except for confidential documents, document and section titles.
They never print section text. `citation` shows text after this check, applied to the
department of the person you act as:

| Classification | Who may read the text |
|---|---|
| shared | anyone, even without `--as` |
| restricted | the owning department; another department's staff only with `--workflow WF`, when an agent output of that workflow cites the section and the person is its submitter, a Risk Reviewer or a Business Approver |
| confidential | the owning department only, never through a workflow |

Excerpts of withheld injected text are never printed; only their location and pattern.

## Safe output and errors

- Everything printed passes through `safe_text`:
  - control characters, including ANSI escape sequences, are removed;
  - typographic punctuation becomes ASCII;
  - anything else non-ASCII becomes `?`.

  Proposal text and model output therefore cannot rewrite the terminal.
- Errors from our own code (`ControlledError`) are shown as written. Any other exception is
  shown by **type name only**, because its text could contain model or document text.
- Logs go to stderr at `OPSLAB_LOG_LEVEL` (default WARNING) and data goes to stdout.

## User guide (Windows PowerShell)

Run these from the project folder. The first line makes `opslab` available in this
PowerShell window. (`.\.venv\Scripts\python -m ops_lab` works too.)

```powershell
Set-Alias opslab "$PWD\.venv\Scripts\opslab.exe"
opslab staff                     # who is who (simulated identities)
opslab llm-status                # is qwen3:8b ready?

# 1. A Business Manager submits a proposal (PRP-0002 names STF-006 as its submitter)
opslab submit data\proposals\PRP-0002.json --as STF-006

# 2. The agents analyse, consult and consolidate (several minutes on a laptop GPU)
opslab run

# 3. Look at what happened
opslab list
opslab show WF-0001
opslab findings WF-0001
opslab evidence WF-0001
opslab messages WF-0001
opslab metrics WF-0001
opslab audit WF-0001 --type agent.tool_call
opslab verify

# 4. The Risk Reviewer reads the package, checks each finding's control and severity, and copies its SHA-256
opslab review WF-0001 --as STF-003
opslab citation RCS-CLAIMS-INTAKE@2026.1#3.2 --as STF-003     # read the guidance a finding should rest on

#    If a control mapping or severity is materially wrong: return it (see "Choosing the decision")
opslab decide WF-0001 --as STF-003 --checkpoint risk_review --decision return_for_revision --rationale "RF-1 and RF-2 name CTL-FRAUD-02; CHG-1 and CHG-2 affect CTL-INTAKE-01, and CHG-2 is under-rated" --package-sha256 PASTE_HASH_HERE
opslab resubmit WF-0001 data\proposals\PRP-0002.json --as STF-006 --run

#    If the findings are correct, accept (conditions are requirements on the change)
opslab decide WF-0001 --as STF-003 --checkpoint risk_review --decision accept_with_conditions --condition "Keep the 30-day verification period after contact changes" --rationale "Findings, controls and severities are correct" --package-sha256 PASTE_HASH_HERE

# 5. The Business Approver (a different person) decides on the new package
opslab review WF-0001 --as STF-002
opslab decide WF-0001 --as STF-002 --checkpoint business_decision --decision approve --rationale "Plan the changes with the risk conditions" --package-sha256 PASTE_NEW_HASH_HERE

# Other actions
opslab retry WF-0001 --as STF-005 --reason "Ollama was restarted" --run
opslab withdraw WF-0001 --as STF-006 --reason "Superseded"
opslab citation RCS-CLAIMS-INTAKE@2026.1#3.1 --as STF-002 --workflow WF-0001
opslab run --watch --interval 10     # a long-running runner; Ctrl+C to stop
```

To try the rules, act as the wrong person. For example, STF-006 cannot approve the proposal
it submitted, and STF-004 cannot make the business decision after accepting the risk review.
A hash from before a resubmission is refused as stale. Use a separate database for
experiments with `--db var\scratch.db`, and delete `var\` files freely; they are git-ignored.

## Tests

- `tests/unit/app/test_app_layer.py`:
  - every refusal code raised in `ops_lab` has an explanation;
  - terminal safety;
  - identity and input validation;
  - proposal loading;
  - the human access policy;
  - the runner lock;
  - next actions and provenance labels;
  - the front ends never write to the database.
- `tests/integration/test_cli_workflows.py` drives `opslab` in-process, one invocation per
  call, as separate commands would. It covers:
  - every command's help;
  - the full journey to `approved_for_planning`;
  - views never writing;
  - role, inactive, unknown and segregation-of-duties refusals, each recorded;
  - stale and wrong hashes, and confirmation;
  - malformed input that is not recorded;
  - failed steps and retry, incomplete or failed consultations;
  - the model being down, crash recovery without duplicates, Ctrl+C;
  - a second runner;
  - persistence across restarts, tampering;
  - watch mode;
  - citation access and confidential text never shown;
  - withheld injections, unexpected errors, terminal control sequences;
  - the real M3 agents on a scripted model (live progress, model and fallback labels);
  - the review showing the pinned outputs even if newer ones are written later.
- `tests/integration/test_engine_observer.py`: the progress observer.
- `tests/live/test_live_cli.py` (`-m ollama`): PRP-0001 through the CLI with qwen3:8b and
  both human gates. Any deterministic fallback fails it. At M4 (2026-11-12) all 5 live tests
  passed (244 s). After M5 only 3 of 5 passed: the two end-to-end tests fell back safely
  (see the roadmap's M5 entry).

**What the tests prove, and what they do not.**
- They prove the *mechanics*:
  - state transitions, refusals, hash binding, recovery and access rules;
  - the evidence checks;
  - correct labelling of model and fallback output.
- They do **not** prove that an assessment is *correct*:
  - the live tests check that the model did genuine work and that the result is well-formed
    and safely handled;
  - they do not check that each finding names the applicable control or the right severity.

Passing tests must never be presented as evidence that a risk assessment is right. That is
measured separately (roadmap: standing priority, M7).
