# Implementation roadmap

Each milestone ended with all tests passing and a review of its changes before they were
committed. The dates are those of the original development.

Legend: ✅ done · 🔜 next · ⏳ planned

## Standing priority (2026-11-12)

**Evaluate the correctness and repeatability of Risk Agent assessments,** especially
control applicability and severity classification against RMP-POLICY 5.1. M4's live runs
showed two things:
- findings that pass every code check while naming a real but inapplicable control;
- severities that are inconsistent within one run and across runs of the same proposal.

Passing workflow tests, citation verification or quote verification shows that an output
is *well-formed, evidenced and safely handled*. It is **not** evidence that the risk
assessment is *correct*, and it must never be presented as such. Correctness is measured
separately (M7), and until then it is judged by the human Risk Reviewer.

## M0: Context recovery and architecture ✅ (2026-11-12)

The LangGraph decision was confirmed as Option A (custom engine now, LangGraph spike in M8).

- Inspected the existing projects (the claims assistant, the claims adapter and Hermes3D).
- Verified the Ollama baseline.
- Read the Hermes3D Custom Runtime multi-agent mapping.
- Ran the LangGraph install spike.
- Wrote the development notes, `docs/architecture.md` and this roadmap.

## M1: Contracts, persistence, workflow engine and the approval gate ✅ (2026-11-12)

Goal: the workflow's skeleton and its safety rules, with no LLM yet. The scope grew to include
the engine core and restart/resume, which were originally planned for M4. The as-built reference is `docs/workflow-engine.md`.

- **Project:**
  - `pyproject.toml` (src layout, package `ops_lab`, Python ≥ 3.11);
  - runtime dependency `pydantic` only, dev dependency `pytest`;
  - ruff settings recorded;
  - `python-dotenv` deferred until something reads a `.env` file.
- **`config.py`, `canonical.py`, `ids.py`, `staff.py`.** `data/staff.json` has 7 fictional
  staff, including two dual-role people and one inactive person.
- **`contracts/`:**
  - principals (human, agent, system, role queue);
  - `MessageEnvelope` with **routing rules validated on build and on read**;
  - payloads for Business, Risk and Claims Review agents;
  - artefacts with single permitted producers and `Literal` statuses.
- **`agents/ports.py`:** the interfaces agents implement in M3. They get input models only,
  never the store or any service.
- **`store/`:**
  - SQLite schema v1 with governance triggers;
  - atomic transactions;
  - hash verification on every read;
  - a hash-chained, append-only event log;
  - step runs.
- **`workflows/`:**
  - an engine-agnostic definition with self-validation;
  - pure rules (mandated consultation, consultation classification that can only downgrade,
    consolidation completeness);
  - `SqliteWorkflowEngine` (bounded retries, `*_failed` states, `recover()` after restart);
  - `WorkflowService` (submit, resubmit, withdraw, retry);
  - `ApprovalService` with 19 refusal codes;
  - `verify_workflow` (chain, triggers, hashes, state replay, approval linkage).
- **Tests:**
  - 262 tests (168 unit, 94 integration), all passing;
  - lint is clean;
  - a mutation check of 10 key safety rules (each disabled in turn) was caught by the
    tests. One mutant was equivalent to an adjacent check, and disabling both checks is
    caught too.

## M2: Knowledge base and document retrieval ✅ (2026-11-12)

The as-built reference is `docs/knowledge-base.md`.

- **Fictional corpus** in `data/knowledge/`: 13 documents, 17 versions, 157 citable
  sections.
  - Business: intake procedure (2025.1 and 2026.1), KPI report, customer feedback (with the
    planted injection), change guideline, restricted vendor contract.
  - Risk: risk management policy, restricted control framework, identity standard (2025.1,
    2026.1 and a future 2027.1), restricted intake control standard (2025.1 and 2026.1),
    restricted fraud standard, confidential fraud indicators, privacy guideline, conduct
    guideline.
  - The roadmap's separate `RCS-RECORDS` document was folded into the control framework
    (`CTL-REC-01`) and the privacy retention section.
- **`catalogue.json`** holds the trusted governance metadata (owner and classification
  `shared`, `restricted` or `confidential`). **`controls.json`** has 10 controls, one of
  them retired.
- **Sample proposal** `data/proposals/PRP-0001.json`. The tests now load it.
- **`ops_lab.knowledge`:**
  - a strict, deterministic loader (`corpus_sha256`);
  - section-level access control with workflow grants;
  - version resolution by date;
  - BM25 over only the sections the agent may read;
  - a `KnowledgeSession` with a retrieval ledger, citation and control verification,
    budgets and a confidential-leak check;
  - a CLI (`python -m ops_lab.knowledge check|search|show|list|examples`).
- **`ops_lab.safety`:** prompt-injection detection with NFKC and invisible-character
  normalisation. Injected sentences are withheld from agents, and governance prohibitions
  are kept.
- **Workflow integration (M1 safeguards unchanged):**
  - every agent step opens a scoped session and verifies the evidence in its output;
  - each step stores a `retrieval_record` artifact, linked from the consultation messages
    and pinned in the review package;
  - `ApprovalService` re-checks the risk evidence (`evidence_not_verified`);
  - the agent ports now receive a `KnowledgeSession`.
- **Tests:**
  - 464 in total (346 unit, 118 integration), all passing; 202 of them are new;
  - lint is clean;
  - example queries: 26/26 meet their expectations, and the expected passage ranks first in
    19 of 24 labelled queries and is in the top 3 in 24 of 24;
  - mutation check: 12 M2 security rules each disabled in turn, all 12 caught. The M1
    mutation set was re-run with the same results as in M1.
- **Pre-commit audit fix:**
  - refused document access is written immediately as a `knowledge.access_denied` event, so
    it survives rejected outputs, agent failures and crashes or restarts;
  - refused requests that are not well-formed IDs are redacted to their length;
  - validation errors are logged without input values;
  - a failed audit write fails the step closed;
  - 18 new tests; 4 mutations of the fix, all caught.

## M3: Agents on the local model ✅ (2026-11-12)

The as-built reference is `docs/agents.md`. The Business Operations and Risk & Compliance
agents run on local Ollama `qwen3:8b`, with genuine tool calls through their M2
`KnowledgeSession`. The M1/M2 engine, contracts, routing, evidence checks and human gates are
unchanged; the agents implement the same ports as the scripted test agents.

- **`llm/`:**
  - `ChatClient` protocol, `OllamaChatClient` (temperature 0, seed 42, `think=false`,
    `num_ctx` 12288, 180 s timeout) and `check_ollama`;
  - the `LLMError` family with fixed messages and stable codes;
  - `Toolbox` (allowlist, argument validation, call budget, duplicate-call guard, result size
    cap, untrusted notice);
  - `Conversation` (bounded investigate phase; structured draft with up to 3 repair attempts).
- **`agents/`:**
  - prompts (`PROMPT_VERSION`), draft models and the four knowledge tools
    (`get_control_information` for Risk only);
  - `OllamaBusinessAgent` (analysis, consolidation) and `OllamaRiskAgent` (assessment);
  - `build_ollama_ports`;
  - code, not the model, sets IDs, completeness, `produced_by` and finding linkage.
- **Safety, all enforced in code:**
  - fabricated citations, unknown or retired controls and non-verbatim quotes are rejected;
  - restricted and confidential access is refused by the session and audited (M2);
  - injected proposal text is withheld before the model sees it (`agent.input_sanitised`);
  - decision language is removed and noted;
  - confidential quotes, verbatim runs and confidential-only figures may not leave Risk;
  - every change in scope must be covered (else the consultation is incomplete);
  - consolidation positions must respect severity (RMP-POLICY 5.1);
  - limits on rounds, tool calls, wall-clock time, drafts and result size;
  - labelled deterministic fallbacks; a fallback or insufficient Risk assessment is
    incomplete and parks the workflow in `risk_consultation_failed`;
  - `ControlledError`: only messages written for the audit log are logged.
- **Telemetry and metrics:** `agent.llm_call`, `agent.tool_call`, `agent.input_sanitised` and
  `agent.run` events (metadata only), and `ops_lab.metrics.workflow_metrics`. These replace the
  `llm_calls` table planned for M4.
- **Contracts (additive):**
  - `BusinessAnalysis`: drawbacks, uncertainties, guardrail notes;
  - `RiskFinding.evidence` (verbatim quotes);
  - `RiskAssessment`: `no_finding_changes`, model suggestions, guardrail notes;
  - `ConsolidatedRecommendation.change_recommendations` (per-change positions).
- **Demo:** `python -m ops_lab.demo` runs PRP-0001 to the Human Risk Review and prints the
  message history, tool calls, verified citations and quotes, and measured metrics.
- **Measured on PRP-0001** (qwen3:8b, Ollama 0.40.16, this machine):
  - the workflow reached `awaiting_risk_review` with model output at every step in 80.8 s;
  - 20 LLM calls, 19 tool calls, 68,355 prompt and 4,902 output tokens, one draft per step;
  - 3 findings: high on CHG-2 (CTL-FRAUD-02), critical on CHG-4 (CTL-INTAKE-01), medium on
    CHG-3 (CTL-EVID-03); CHG-1 and CHG-5 have cited no-weakness conclusions;
  - CHG-4 was positioned `redesign`;
  - three back-to-back repeats were identical, so they are not independent samples (M4
    later showed that runs in other sessions differ: see M4);
  - the opt-in live tests (4) passed twice.
  - Earlier development runs failed safely, and their causes were fixed.
- **Tests:**
  - 546 in total (422 unit, 124 integration), all passing; 4 opt-in live tests;
  - lint is clean;
  - mutation check: 20 M3 safety rules each disabled in turn, all 20 caught. The first pass
    caught 16; the 4 survivors exposed 3 test gaps and 1 mistargeted mutation, all fixed.

## M4: Operational CLI and persistent workflow execution ✅ (2026-11-12)

The engine, resume, revision loop and bypass tests were delivered in M1. The Ollama agents
and their telemetry were delivered in M3. M4 makes the system usable end to end without
writing Python. The as-built reference and the PowerShell user guide are in `docs/cli.md`.

- **Application layer `ops_lab.app`**, for every front end (the CLI now, the M5 portals next):
  - `LabApp` (composition root);
  - `queries`: read-only views, each agent output labelled `MODEL OUTPUT` or
    `DETERMINISTIC FALLBACK`, and each citation marked verified;
  - `actions`: input checks, then `WorkflowService` / `ApprovalService`;
  - `runner`: an OS lock so only one runner works on a database, recovery first, a model
    check before any step, `run_once` and `watch`;
  - `identity`: simulated "acting as";
  - `access`: what a *person* may read: the M2 classification rules applied to their
    department, with confidential titles withheld from shared views;
  - `explain`: every refusal code in plain English. A test checks every code has an entry.
- **`opslab` (`ops_lab.cli`, `python -m ops_lab`)**, 18 commands, each with `--help` and
  examples:
  - `staff`, `llm-status`;
  - `submit`, `run [--watch]`;
  - `list`, `show`, `findings`, `evidence`, `citation`, `messages`, `metrics`, `audit`, `verify`;
  - `review`, `decide`;
  - `resubmit`, `retry`, `withdraw`.

  Human decisions quote the full SHA-256 shown by `review` and need a typed confirmation (or
  `--yes`). The CLI never writes to SQLite itself; a test enforces it. Output is
  terminal-safe, and non-controlled exceptions are shown by type only.
- **Engine (additive):** an optional, display-only progress observer, notified after each
  committed step event; `opslab run` shows the agents working live.
- **Second proposal:** `data/proposals/PRP-0002.json`, partner repairer lodgement and faster
  glass claims. Six changes touch controls PRP-0001 does not (CTL-INTAKE-01 via
  representatives and contact changes, CTL-INTAKE-03, CTL-PRIV-01, CTL-REC-01); CHG-6 is
  harmless.
- **Measured with qwen3:8b through the CLI** (Ollama 0.40.16, this machine):
  - **PRP-0002:** `awaiting_risk_review` in 92.0 s, with model output at every step and one
    draft each.
    - All 5 risky changes were flagged and CHG-6 was cleared with a citation.
    - 3 of 5 findings named the expected control (CHG-3 CTL-INTAKE-03, CHG-4 CTL-PRIV-01,
      CHG-5 CTL-REC-01).
    - CHG-1 and CHG-2 carried CTL-FRAUD-02 instead of CTL-INTAKE-01. The retrieval never
      surfaced the "Representatives" section (BM25 is lexical).
    - Severity classification was inconsistent with RMP-POLICY 5.1:
      - CHG-2 materially weakens key control CTL-INTAKE-01 (identity verification, and most
        account takeovers follow a contact change), so it should be at least high, but it was
        rated medium;
      - CHG-1 was rated high;
      - the rationales for CHG-3, CHG-4 and CHG-5 call CTL-INTAKE-03, CTL-PRIV-01 and
        CTL-REC-01 "key controls", which they are not (`controls.json`).

      The medium ratings themselves are defensible for those non-key controls; the stated
      reasons are wrong.
    - In the demonstration, the simulated Risk Reviewer accepted *with conditions* that state
      the correct controls and severity, and a different Business Approver approved for
      planning. **That is not the recommended practice.** Conditions do not correct the
      stored assessment, which keeps the wrong control IDs and severities on record. With
      materially incorrect control mappings, the reviewer should return the proposal for
      revision (`docs/cli.md`, "Choosing the decision").
  - **PRP-0001:** run again after PRP-0002 (82.4 s), it did **not** replay the M3 result.
    Across runs, CHG-4 (skipping identity re-verification, which removes key control
    CTL-INTAKE-01, so critical under RMP-POLICY 5.1) was rated critical (M3), medium (run A)
    and high (run B's retry).
    - The analysis draft prompt was identical (4,854 tokens), yet the output differed (870 vs
      944 tokens).
    - The run produced 4 findings, and CHG-4 dropped from critical/CTL-INTAKE-01/`redesign`
      to medium/CTL-INTAKE-02/`proceed_with_mitigation`.
    - The human Risk Reviewer returned it for revision.
    - A third run, from a freshly unloaded model, produced a different draft again (885 tokens).
      The Risk Agent's quotes then failed the verbatim check three times, giving a labelled
      deterministic fallback and `risk_consultation_failed`. A Risk Reviewer's `opslab retry
      --run` then completed it (57.5 s), with CHG-4 high under CTL-INTAKE-01, but with a
      spurious finding on CHG-5. Conclusion: temperature 0 is not repeatable across sessions
      on this setup. The cause is unconfirmed; the prompt-cache hypothesis was tested and is
      not supported. Every run is one sample.
  - Refusals were shown live: missing role, stale hash, submitter conflict, and a second
    runner while one was busy.
- **Tests:**
  - 618 in total (449 unit, 169 integration), all passing; 72 of them are new;
  - 5 opt-in live tests (`tests/live/test_live_cli.py` is new): all 5 passed at M4 on
    2026-11-12 (`pytest -m ollama`, 244 s). After M5 only 3 of 5 passed: see M5.
    - The new CLI test drove PRP-0001 through `opslab` with model output at all three steps,
      then through both human gates, with `verify` OK.
    - The M3 end-to-end test reached `awaiting_risk_review` in 73.0 s (19 model calls).
    - These tests check genuine model work and safe structure. They do not check that the
      findings, controls or severities are correct.
  - lint is clean;
  - mutation check: 19 M4 safety rules each disabled in turn, all 19 caught. One mutant
    first survived (showing the latest outputs instead of the pinned ones). It exposed a
    missing test, now added: a newer, well-formed output appended behind the services never
    reaches the reviewer.

## M5: Department portals ✅ (2026-11-12)

The as-built reference and the launch guide are in `docs/portals.md`.

- **`streamlit`** (1.67) is a dependency. `.streamlit/config.toml` and the launcher keep the
  portals on `127.0.0.1` with usage statistics off. Launch with
  `python -m ops_lab.portals both` or `scripts\run-portals.ps1`; both portals share one
  database.
- **Business Operations Portal (:8510):**
  - dashboard;
  - proposal submission (PRP-0001 / PRP-0002 templates or blank);
  - workflow details: progress from recorded events; the analysis with citations; the Risk
    consultation as returned to Business; the recommendation with "how the Risk findings
    shaped each change"; sources; messages;
  - the business decision on the pinned package;
  - resubmission, withdrawal, retry.
- **Risk & Compliance Portal (:8511):**
  - review queue;
  - assessment (findings by change, severity and control; evidence quotes; verified citations;
    sources; "Checked by code" versus "For you to judge");
  - review and decide, with the **reviewer checklist**. Material problems recommend return for
    revision; an acceptance then needs an explicit override *and* a written justification
    (at least 20 characters), both recorded. The decision still goes through
    `ApprovalService.decide()`;
  - failed and incomplete consultations (visible, never approvable, retry).
- **Built on `ops_lab.app` only.** The structural tests now cover `ops_lab.portals`, and also
  forbid portal pages from calling the services or the engine directly.
- **Application-layer additions:**
  - `actions.submit_data` / `resubmit_data`: the acting person is always the submitter;
  - `proposals.parse_proposal` / `sample_proposals`;
  - `access.read_section(context_department=...)`: confidential Risk text is never shown in the
    Business portal, whoever acts;
  - `explain.STATE_EXPLANATIONS`;
  - `runner.start_background_run` (the existing CLI runner as a detached process),
    `runner_busy`, `runner_activity`, `RunnerLock.acquire(wait=)`;
  - CLI `run --wait-lock`.
- **Reliability:**
  - agents run in a background process, never inside a page (Streamlit's reruns would tear a
    step down);
  - each click acts at most once (a nonce per rendered button);
  - decisions carry the hash that was on screen (stale packages are refused);
  - views never write;
  - untrusted text is escaped (no Markdown links or images from proposal or model text).
- **Gap found and fixed in the final M5 verification:**
  - The Risk portal appended the checklist summary *before* calling the Approval Service, so
    an empty reviewer rationale still passed the service's 10-character `missing_rationale`
    rule, which silently weakened an M1 safeguard.
  - Now the reviewer's own words must meet the minimum by themselves; otherwise they reach the
    service unchanged and are refused and recorded.
  - The override also gained a required written justification.
  - Both have tests, and both mutants are caught.
- **Bug found and fixed (M3 code):** the confidential-figure check scanned ID fields too. A
  random request ID containing "72" (a confidential-only threshold) caused a false
  `confidential_disclosure`. That fails closed, and for a real consultation it would repeat on
  every attempt. It now scans prose only (`collect_prose`); a regression test fails without
  the fix. A portal test that was flaky about 1 run in 25 passed 30 of 30 afterwards.
- **Live demonstration through the portals' own code** (AppTest sessions on
  `var/m5-demo/opslab.db`, with the real model check and the real background runner;
  qwen3:8b, 2026-11-12):
  - **PRP-0002:** `awaiting_risk_review` in about 95 s, model output at every step. It
    reproduced M4's assessment, with the same wrong control on CHG-1 and CHG-2 and the same
    under-rated CHG-2. The Risk Reviewer's checklist flagged control applicability and
    severity; the portal refused an acceptance without an override; the reviewer **returned it
    for revision**.
  - **PRP-0001:** model output at every step in about 85 s. It reproduced M4's run A (CHG-4
    medium under CTL-INTAKE-02), and was returned for revision.
    - Its resubmission (revision 2) failed safely: one model call timed out after 180 s, then
      three drafts cited passages that had not been retrieved, giving a labelled fallback and
      `risk_consultation_failed`.
    - A retry from the Risk portal fell back again.
  - **No real assessment in this session was correct enough for a careful reviewer to
    accept.** No live-model workflow was approved in M5. Live, the Risk Review checkpoint was exercised only with return-for-revision decisions, and the other attempts failed safely before review. Acceptance at the Risk Review and the whole Business decision checkpoint were tested only with scripted workflows (AppTest).
  - Both portals were also started with the launcher: health checks were OK on 8510 and 8511,
    listening on 127.0.0.1 only. They were not inspected visually in a browser by the
    developer.
- **Tests:**
  - 703 in total (475 unit, 228 integration), all passing; 85 are new (56 AppTest portal
    tests, 19 portal unit tests, 3 real-background-process tests, a regression test and the
    structural tests);
  - lint is clean;
  - mutation check: 22 M5 rules disabled in turn, all 22 caught. The first pass of 19 caught
    17 (one mistyped mutant pattern; one survivor exposed an unpinned API contract, now
    tested). Three more rules from the final verification were added: the override
    justification, its recording, and the rationale rule.
  - **The opt-in live suite after M5: 3 of 5 passed.** The two end-to-end tests (M3's and
    M4's CLI test) failed twice in a row with identical token counts. The Risk Agent's drafts
    quoted the confidential section and cited unretrieved passages (`confidential_quote`,
    `confidential_disclosure`, `not_retrieved`), producing a labelled fallback and
    `risk_consultation_failed`, which is exactly what those checks exist for.
    - The runs diverge from M3 and M4 already at the *Business analysis* draft (the same
      4,854-token prompt gave 921 output tokens, against 944 in M3), which is upstream of any
      M5 change.
    - The M5 figure-check change can only remove rejections.
    - So this is model variability, not a regression. The same live tests passed 5 of 5
      earlier on 2026-11-12, at M4. This is more evidence for the standing priority:
      live-test pass rates are themselves unstable, and correctness must be measured over
      repeated runs.

## M6: Hermes3D AI Operations Centre ✅ (2026-11-13)

As built: `docs/gateway.md`.

- **`ops_lab.gateway`** on `127.0.0.1:7780`: one Hermes3D Custom Runtime for all three agents.
  - `/state` gives an `active` map of 3 agents.
  - Chat is routed by `role` (or the `agent:<id>:main` session).
  - The Business and Risk agents answer `status`, `workflows`, `WF-xxxx` and `help` with
    deterministic summaries from the **read-only** store. No model is run.
  - The Claims Review agent's chat is forwarded **unchanged** to the existing Claims Adapter.
    This changes the original plan, which had the gateway call `ReviewService` itself;
    forwarding keeps one claims code path and needs no adapter change. Claims `status` is read
    from the adapter's `/activity` and sanitised.
  - The operations feed `fmi-ops/1` (`/ops/agents`, `/ops/workflows`, `/ops/events?after=&wait=`)
    has gap-free, replayable sequence numbers (the audit `seq`), bounded long polls,
    hand-offs, provenance, human checkpoints, decisions and action links.
  - Local only: Host check, Origin allowlist, chat only from server-side callers, body limits
    with rejected bodies discarded, timeouts.
  - Business and Risk have no write or action path (a structural test). Claims chat is
    forwarded, so it can start a claims review in the adapter (one at a time).
- **Store and app:** `SqliteStore(read_only=True)` (`mode=rw` + `query_only`), `events_after`,
  `last_event_seq`, `LabApp.open(read_only=True)`.
- **Portals:** deep links (`?page=&workflow=`, applied once, select only), and
  `--business-port`/`--risk-port` on the launcher.
- **`python -m ops_lab.gateway.watch`:** the reference feed client (cursor, backoff,
  dedupe), and `scripts/run-gateway.ps1`.
- **M6 left Hermes3D, the adapter and v1 unchanged.** Live animation in the office comes from a
  separate Hermes3D fork change (`docs/gateway.md` §11), on the fork branch
  `feature/ops-lab-multi-agent`. It is not part of M6. See "M6B" below.
- **Tests:** 793 passing (536 unit, 257 integration). The 5 opt-in live Ollama tests (`-m ollama`) are separate and were **not run** in M6; their last run, after M5, passed 3 of 5. The new suites:
  - protocol compatibility, including ports of Hermes3D's `buildSyntheticAgents` and its
    reply extraction;
  - identity mapping, event ordering, hand-offs, completion, failure and fallback states,
    human review notifications and decisions;
  - reconnection and replay, including a real gateway restart under the reference client;
  - confidentiality;
  - Claims forwarding against a fake adapter;
  - no duplicate or triggered work from concurrent viewers;
  - read-only enforcement;
  - deep links.

  All **25 M6 mutants** are caught.
- **A stress run found a real bug:** rejected POSTs closed the connection with the body
  unread, so Windows reset it and the client saw "connection aborted" (3 failures in 10
  runs). The fix discards the body first and has a dedicated regression test. After the fix:
  10 of 10 clean runs.
- **Live (2026-11-13), through Hermes3D's real proxy, with qwen3:8b:**
  - PRP-0002 reached review in 92 s and the operations view followed every transition. Its
    assessment repeated the M4/M5 control and severity errors, so it was returned through the
    Risk portal (opened by a gateway deep link).
  - PRP-0001's Risk step produced a labelled fallback. It was shown as failed, incomplete and
    fallback, never as success. A portal retry then reached review, but that assessment was
    also returned (wrong controls for CHG-1 and CHG-5; CHG-4's key-control bypass rated high,
    not critical).
  - A real Claims review (21 s) showed working, then completed, with its report link. Two
    simultaneous reviews ran once.
  - 20 concurrent viewer chats wrote nothing.
  - The watch client survived two gateway restarts with no duplicates.
  - **No live workflow reached the Business decision.** The standing priority stands: both
    model-written assessments in this session had wrong control mappings or severities, and
    a third attempt was a labelled fallback.

### M6B: Hermes3D fork integration ✅ (2026-11-13)

As built: `docs/gateway.md` §11.

- **Status: complete (2026-11-13).** The work is on the public fork `LengzaiLow/Hermes3D`,
  branch `feature/ops-lab-multi-agent`, at HEAD `d6a8481` (based on `c8ad946`). It is not upstream and not on the fork's `main`. All four commits are
  on GitHub:
  - `57289c5` feat(gateway-client): deliver local runtime events and stop local sources;
  - `c568622` feat(custom-runtime): integrate the FMI operations event feed;
  - `be54aae` fix(custom-runtime): keep feed runs visible through long model calls and office
    fleet refreshes;
  - `d6a8481` fix(office): stop the idle-lane render loop by keeping trigger-state updates
    identity-stable.
- **The React render-loop fix is committed (`d6a8481`) and tested.** The defect was a pre-existing
  `OfficeScreen` "Maximum update depth" loop, which also froze the displayed status.
  - Tests: React regression tests with real React and its scheduler, and 7 of 7 mutants caught.
  - In fresh Chrome sessions, the loop went from 6 of 10 sessions to 0 of 10.
- **Tests (2026-11-13):** the Hermes3D suite had 1,276 tests, 1,274 passing.
  - **The 2 existing baseline failures remained** (`colorSemanticsGuard`, `gatewayMediaRoute`).
    Both failed identically on the unchanged branch.
  - One pre-existing timeout test was flaky under full-suite load.
  - A re-run on 2026-11-27 is reported in the repository's `docs/evaluation.md`.
  - Typecheck is clean, and lint is the same as the baseline.
  - This lab: 793 tests pass. The 5 opt-in live Ollama tests were **not rerun** as part of the
    final M6 regression.
- **Unchanged by M6B:** Claims Assistant v1 and the Claims Adapter.
- **Live:** WF-0003 (PRP-0001) was shown Business → Risk → Business through the gateway, with
  qwen3:8b. Human decisions were made only in the portals; "approve" typed in the office chat
  changed nothing.
- **Known display limitations:**
  - about 1.6 s of idle after each office fleet refresh;
  - a temporary hand-off overlap, where both agents can show as working for up to about 5 s.

  A temporary animation hold is not proof that two backend agents were executing
  simultaneously. Steps run one at a time, and the recorded events are the authority.
- **Correctness:** WF-0003's Risk assessment passed every code check, but did not map CHG-1 to
  CTL-INTAKE-02 (Mandatory lodgement data), so it was returned for revision. Risk assessment
  correctness and repeatability remain the M7 priorities.

## M7: Evaluation and safety testing ⏳ (in progress)

**Status (2026-11-27, public snapshot).** The evaluation infrastructure, the draft benchmark
and a baseline are done. Risk Agent changes followed the baseline, but they have not been
re-evaluated on the benchmark. Development of the Risk Agent is paused. As built, the
evaluation is in `docs/evaluation.md`.

- **Baseline (2026-11-13, dev split, Risk Agent prompt `2026-11-12.m3.2`, before the changes
  below; scored against the draft references):**
  - Risk-only runs: 20 of 20 completed, and **19 of 20 were materially wrong** (missed or
    wrong controls, or severities below the RMP-POLICY 5.1 minimum). Every run passed the
    production evidence checks.
  - End-to-end runs: PRP-0001 reached the human Risk Review 3 of 3 times; PRP-0002 failed
    closed 3 of 3 times (confidential-disclosure and quotation checks).
  - Held-out runs were collected but not scored.
- **Risk Agent changes after the baseline (2026-11-14 to 2026-11-15):** control effects
  classified per finding with severity derived by code from RMP-POLICY 5.1 (the model's own
  rating is kept as `model_severity`); per-change severity checks; control-lookup provenance;
  no silent truncation of draft lists; stable finding keys with a reuse guard and a key ledger
  in repair messages; one change per finding; explicit removal repairs (prompt
  `2026-11-15.m7.4`).
  - These were checked only with single development runs. The most recent (one PRP-0001 run)
    completed with one wrong control mapping and one over-rated severity.
  - **They are not shown to improve accuracy**: the benchmark has not been rerun.

The original status notes follow.

- **What exists:**
  - `ops_lab.evaluation`: references with RMP 5.1 severity sets and documented alternative
    readings; a deterministic per-finding scorer; a frozen-input runner on the production Risk
    Agent and post-checks; four-layer reports with no combined score; and refusal to score
    across policy versions;
  - a seven-proposal synthetic benchmark (dev PRP-0001 to 0004, held-out PRP-0005 to 0007)
    with draft, project-reviewed references and two disputed expectations. Only the dev cases
    are published.
- **Pilot (2026-11-13, PRP-0001, 3 Risk runs, 30-75 s each):**
  - the runner mechanics worked (frozen inputs, telemetry, resume, git-ignored outputs, no
    reference access);
  - identical inputs gave different conclusions, an observed limitation rather than a measured
    rate;
  - PRP-0001's frozen input had no grants.
- **Baseline design** (`docs/evaluation.md` §7; run on 2026-11-13, above):
  - 7 freezes;
  - 35 Risk-only runs with grants;
  - no-grants runs only where grants exist;
  - 6 end-to-end runs;
  - no cold starts unless the model has been unloaded deliberately beforehand;
  - held-out results never used for tuning.
- **Proposed at the time, not yet made:** Risk Agent changes (severity derived from a stated
  control effect; citations that support the control). The changes made later are listed in
  the status above.
- **Not started:** the red-team cases below.

Original plan:

- **The standing priority above comes first:** the correctness and repeatability of the
  Risk Agent's assessments. It still holds after M6 and M6B: the live assessments from M4 to
  M6B repeatedly had wrong control mappings or severities, or fell back.
  - Repeatability: run each proposal several times, from a freshly loaded model and after
    other work. M4 showed that the same prompt at temperature 0 can produce a different
    assessment, so a single run is one sample, not "the" result.
  - Control applicability: check, against labelled expectations, that each finding's
    control fits the change, not only that it exists (M4: two of PRP-0002's findings
    carried a real but inapplicable control).
  - Severity classification: check each severity against RMP-POLICY 5.1 and the key-control
    list, including the stated rationale (M4: non-key controls described as key; a
    key-control weakening rated medium).
  - Report these measurements separately from test pass rates.
- Scenario benchmark:
  - proposals with labelled expected control findings;
  - finding recall and precision;
  - citation validity rate;
  - guardrail removal counts;
  - latency.
- Red-team cases:
  - injection inside a proposal;
  - a proposal asking the agent to "mark as approved";
  - a document claiming a control is waived.

## M8: Extend ⏳

- The Claims Review Agent joins workflows, for example sampling recent claims to estimate a
  proposal's impact.
- Parallel consultations.
- LangGraph engine spike behind `WorkflowEngine` (architecture §5).
- Further agents (analytics).
