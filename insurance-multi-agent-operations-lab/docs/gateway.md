# The AI Operations Centre gateway (Milestone 6, as built)

The gateway makes Hermes3D the **FMI AI Operations Centre**: one office with all three agents,
showing what each one is really doing. It gives two different guarantees, one per kind of
agent:

- **Business Operations and Risk & Compliance: read-only monitoring.** The gateway reads
  recorded work from a database it opens read-only. Through it, nobody can submit, run, retry,
  approve, reject or withdraw a workflow, and no model is run to answer. People do all of that
  in the department portals.
- **Claims Review: forwarding.** Claims chat is forwarded unchanged to the existing Claims
  Adapter, so a message such as `Review CLM-1004` **does start a real claims review** (v1
  `ReviewService` on the local model) through that adapter. This is exactly what happens when
  Hermes3D connects to the adapter directly. The adapter allows one review at a time, and its
  report is always "Human Review Required": no claims decision is made.

- Package: `src/ops_lab/gateway/` (`python -m ops_lab.gateway`, `scripts\run-gateway.ps1`).
- Address: `http://127.0.0.1:7780` (localhost only).
- Protocol: the Hermes3D **Custom Runtime** contract, plus the lab's operations feed
  **`fmi-ops/1`**.
- Hermes3D, the Claims Adapter and Claims Assistant v1 were **unchanged** by M6. Live office
  animation comes from a separate Hermes3D fork change on its own branch (§11, "M6B").

## 1. Architecture

```
Browser ── Hermes3D :3000 ──(server-side proxy /api/runtime/custom)──► gateway 127.0.0.1:7780
                                                                         │
            GET /health /state /registry ── Custom Runtime contract ─────┤
            POST /v1/chat/completions                                     │
              role=business-operations | risk-compliance ── replies built from records (no model)
              role=claims-review ───────────── forwarded unchanged ──► Claims Adapter :7770
                                                                         └─► v1 ReviewService
            GET /ops/agents /ops/workflows /ops/events (fmi-ops/1) ──────┤
                                                                         ▼
                                         var/opslab.db, opened READ-ONLY (SQLite query_only)
                                         ▲ written only by the portals / CLI / runner
Business portal :8510 ─┐                 │ through ops_lab.app (WorkflowService, ApprovalService)
Risk portal     :8511 ─┴─────────────────┘
Claims report viewer :8502 (adapter repository)
```

| Module | Role |
|---|---|
| `server.py` | HTTP layer: guards (Host, Origin, size, method), routing, long polls |
| `feed.py` | Audit events → operations events (`fmi-ops/1`); agent registry; trusted links |
| `status.py` | Agent status (working, waiting, failed, completed, idle) from recorded runs |
| `chat.py` | Deterministic chat replies for the two workflow agents |
| `claims.py` | Forwarding to the Claims Adapter; sanitising its `/activity` |
| `watch.py` | Reference client: follows the feed with a cursor, reconnects, never duplicates |
| `config.py` | `GatewaySettings`: port, local-only URLs, origins, limits (`OPSLAB_*` variables) |

Supporting changes outside the package:
- `SqliteStore(read_only=True)`, `events_after()` and `last_event_seq()`;
- `LabApp.open(read_only=True)`;
- portal deep links (`?page=…&workflow=WF-…`);
- `python -m ops_lab.portals --business-port/--risk-port`.

### Why one unified runtime

Hermes3D connects to **one** runtime at a time. The gateway is that runtime for all three
agents:
- The Business Operations and Risk & Compliance agents are served from the lab's own records.
- The Claims Review agent's chat is **forwarded byte-for-byte** to the existing Claims Adapter,
  which keeps running the real v1 `ReviewService` with its own single-review lock, snapshots
  and viewer links.

Two other options were rejected:

| Option | Why not |
|---|---|
| Two runtimes (adapter and gateway) side by side | Hermes3D shows one runtime's agents at a time; the office could not hold all three agents. |
| Reimplement the claims agent inside the lab (the original M6 plan) | It would duplicate the adapter's lock, observed client, snapshot store and viewer links: two code paths for one agent. Forwarding needs no adapter change. |

The Claims Review agent is **not** part of the Business–Risk proposal workflow. The gateway
never puts claims activity into the workflow feed, and says so in its replies.

## 2. Agents and identities

| Office agent (`/state` key) | Name in Hermes3D | Department | Session key | Source of truth |
|---|---|---|---|---|
| `business-operations` | Business Operations | Business Operations | `agent:business-operations:main` | workflow store (audit log, step runs, artefacts) |
| `risk-compliance` | Risk Compliance | Risk & Compliance | `agent:risk-compliance:main` | workflow store |
| `claims-review` | Claims Review | Claims | `agent:claims-review:main` | Claims Adapter `/activity` (in memory) |

The names in Hermes3D are its own title-cased keys. The gateway's `/state.agents` and
`/ops/agents` carry the full names ("Risk & Compliance Agent"). Chat is routed by the
request's `role`, or failing that by `session_id` / `conversation_id` (`agent:<id>:main`).

## 3. Protocol

### 3.1 Custom Runtime contract (what Hermes3D calls)

| Request | Response |
|---|---|
| `GET /health` | `{ok, status: ok\|degraded, protocol, model: {name, ready, problem}, database, claimsAdapter, uptimeSeconds}`. The model check reads Ollama's version, tag list and model details (cached 15 s). It never runs the model. |
| `GET /state` | `{profileName, active: {<agent id>: "qwen3:8b", …}, runtime: {…, active_model}, agents: […], capabilities: {protocol: "fmi-ops/1", opsEvents: "/ops/events", opsAgents: "/ops/agents", readOnly: true}}`. Hermes3D builds one office agent per `active` key. |
| `GET /registry` | `{models: {"qwen3:8b": {provider, host}}}` (Hermes3D's `sessions.patch` accepts the default model) |
| `POST /v1/chat/completions` | OpenAI-shaped `{choices: [{message: {role: "assistant", content}}]}`. Hermes3D sends `{model, stream: false, role, lane, conversation_id, session_id, messages}` with the whole history; the gateway answers the **last user message**. |

**Chat commands** for the Business and Risk agents (anything else gets `status`):

| Message | Reply |
|---|---|
| `status` | What the agent is doing now; workflows waiting for this department's human checkpoint, each with a portal link; where a person must act next on the agent's latest workflow |
| `workflows` | Workflows this agent has worked on, with state and details link |
| `WF-0001` | That workflow's recorded timeline (hand-offs, agent outcomes, human checkpoints), the latest assessment's counts and provenance, and review links |
| `help` | The commands |

Every reply ends: *"Read-only monitoring: built from recorded events, no model was run.
Decisions are made by people in the department portals."* Typing "approve" or "run" changes
nothing; it gets the status reply.

**Claims Review chat:**
- `status`, `activity` and `help` are answered from the adapter's `/activity`, without starting
  a review.
- Everything else, for example `Review CLM-1004`, is forwarded unchanged to the adapter, which
  **starts a real claims review** (one at a time).
- If the adapter is unreachable or not configured, the reply says so.

### 3.2 Operations feed `fmi-ops/1`

| Request | Purpose |
|---|---|
| `GET /ops/agents` | Every agent's status, plus `cursor` (the latest event `seq`) |
| `GET /ops/workflows` | Every workflow: state, category, who it waits for, and links (`workflow`, and `action` where a person must act) |
| `GET /ops/events?after=<seq>&limit=<n>&wait=<s>&workflow=<WF-…>` | Events with `seq > after`, oldest first, plus `cursor` to resume from |

**Feed rules:**
- `limit` is capped at 200, and `wait` at 25 s (a long poll).
- At most 8 long polls run at once; over that, the gateway answers `429`, and the client
  backs off.
- `cursor` advances past internal bookkeeping events too, so a client never rescans them.

**Ordering and replay.** `seq` is the audit log's sequence number:
- **Gap-free and increasing.** SQLite has one writer, so an event is visible only once
  everything before it is committed.
- **Replayable.** A client that remembers its cursor resumes exactly where it stopped, after a
  dropped connection, a gateway restart, or a browser reload. It never sees an event twice and
  never misses one.
- **Stable across restarts.** The feed is computed from the stored log, so a new gateway
  process returns identical events for the same `seq` range.

**Event fields:**

```json
{"seq": 117, "at": "2026-11-12T22:35:55Z", "workflowId": "WF-0002", "revision": 1,
 "kind": "handoff.consultation_returned", "agentId": "risk-compliance",
 "sessionKey": "agent:risk-compliance:main", "runId": "RUN-…", "phase": null,
 "summary": "Risk consultation returned to Business: INCOMPLETE (not successful)",
 "data": {"from": "orchestrator", "to": "business-operations", "outcome": "incomplete",
          "successful": false, "assessmentRecorded": true, "unansweredQuestions": 0},
 "links": {"workflow": "http://localhost:8510/?page=details&workflow=WF-0002"}}
```

**Event kinds:**

| Kind | Meaning |
|---|---|
| `workflow.submitted` / `resubmitted` / `withdrawn` / `retry_requested` | Human actions taken in the portals or CLI |
| `workflow.state`, `workflow.notice` | State transitions and status notices |
| `agent.task_assigned` | The orchestrator assigned a task to an agent |
| `agent.started` (`phase: start`) | A step attempt began |
| `agent.model_call` | One model round: phase, duration, token counts, outcome (never prompt or response text) |
| `agent.tool` | One tool call: tool, result code, target ID. A Risk-agent search text is shown as "(query not shown)" |
| `agent.finished` | The agent's output and its **provenance**: `model`, `incomplete`, `fallback` or `error`; model name, call counts, draft attempts |
| `agent.step_completed` (`phase: end`, or `error` if not successful), `agent.step_failed`, `agent.step_exhausted`, `agent.step_interrupted` | Step outcome. `successful` is true only for outcome `completed` |
| `agent.input_withheld`, `agent.access_denied` | Safety filter and access refusals |
| `output.recorded` | An output artefact: kind, `producedBy`, and for assessments completeness, finding counts by severity, highest severity; for recommendations position counts |
| `handoff.consultation_requested` | Business → Risk: number of questions, changes in scope |
| `handoff.consultation_returned` | Risk → Business: `outcome`, `successful` |
| `consultation.downgraded` | Code reclassified a consultation the agent called complete |
| `human.review_requested` | A human checkpoint opened: role, checkpoint, package hash prefix, `links.review` |
| `human.decision`, `human.action_refused` | A recorded human decision; a refused human action (code only) |
| `integrity.violation` | A workflow failed integrity verification |

### 3.3 Agent status

Status is derived from recorded step runs and the runner lock, never by asking a model.

| Status | Business / Risk | Claims |
|---|---|---|
| `working` | A step is recorded as running **and** a runner holds the lock | adapter state `working` |
| `waiting` | `queued` (work assigned, no runner yet) or `interrupted` (running step, no runner) | — |
| `failed` | The latest attempt failed or was abandoned, or the step ended `incomplete`/`failed` | adapter state `error` |
| `completed` | The latest step completed; `provenance` says model output or labelled fallback | adapter state `completed` |
| `idle` / `unavailable` | Nothing recorded yet | not configured or not reachable |

`completed` describes the **agent's step, not the human verdict**. So every status also gives
`workflowState`: for example *"Completed: latest step WF-0001 `risk_consultation` (model
output). WF-0001 is now `returned_for_revision`."*

## 4. Honesty rules (enforced and tested)

- An **incomplete or failed consultation is never shown as successful**. The status is
  `failed`, the hand-off says `INCOMPLETE (not successful)`, `successful: false`, and no
  review notification appears, because the engine raises none.
- **Fallbacks are labelled** "DETERMINISTIC FALLBACK (not model output)" wherever an output
  is mentioned.
- **Nothing unapproved looks approved.** States come straight from the store, and a human
  decision appears only as the recorded `human.decision` event.
- **Assessment correctness is not claimed.** Assessment summaries say: *"Correctness (control
  applicability, severity) is for the human Risk Reviewer to judge."*
- **No invented claims events.** The adapter keeps only its current or last review in
  memory, so Claims status is exactly what `/activity` reports. There is no claims history
  and nothing in the workflow feed.

## 5. Confidentiality

The gateway publishes **identifiers, counts, codes, states and fixed summaries**. It never
publishes:
- proposal text beyond the title;
- finding titles or descriptions;
- evidence quotes;
- prompts or model responses;
- reasoning;
- confidential section text or titles;
- Risk-agent search text;
- exception messages;
- the Claims Adapter's free-text event details (which can contain exception text);
- private reports.

Text from records (titles) is Markdown-escaped before it reaches Hermes3D: no links, images,
HTML or bare-URL autolinks can form. Every link is built from the configured local portal URLs
plus a validated `WF-[0-9]{4,6}` or `RVW-[0-9A-F]{10}` ID.

## 6. Security and reliability

- **Local only.**
  - Binds to `127.0.0.1`. Every configured URL must be `http(s)://localhost|127.0.0.1`.
  - Any `Host` header other than `127.0.0.1:<port>` or `localhost:<port>` gets `421`, which
    blocks DNS rebinding.
- **Origins.** A request with an `Origin` header must come from `allowed_origins` (default
  `http://localhost:3000` and `http://127.0.0.1:3000`), otherwise `403`.
  - CORS headers are sent only for allowed origins, and preflight allows `GET` only.
  - Chat with any `Origin` is refused: chat goes only through Hermes3D's server-side proxy,
    which sends none (verified live).
- **Business and Risk: read-only by construction.**
  - The database is opened with `mode=rw` (so a missing file is never created) and
    `PRAGMA query_only=ON`, so SQLite refuses every write. `transaction()` raises
    `ReadOnlyStoreError`.
  - No endpoint submits, runs, retries, decides or withdraws.
  - A structural test forbids write and action calls anywhere in the package.
- **Claims Review: not read-only.** Forwarded Claims chat can start a claims review in the
  adapter. That is the only work anything in Hermes3D can start through the gateway. The
  gateway answers Claims `status`, `activity` and `help` itself, from `/activity`, so asking
  for status never starts a review.
- **No duplicate agent work.**
  - Viewers cannot start workflow work at all.
  - Claims reviews are started only by forwarded chat, and the adapter's own lock allows one
    at a time (verified live with two simultaneous requests).
- **Bounded.**
  - Request bodies: at most 64 KB.
  - Rejected bodies are read and discarded (up to 1 MB) before the error is sent. Otherwise
    Windows resets the connection, and the client sees "connection aborted" instead of the
    error. This was found by a stress run; see the report.
  - Clients have 60 s to send a request.
  - Long polls are capped in length and number.
  - Claims forwarding times out at 290 s, inside Hermes3D's 300 s proxy limit.
- **Identity.** The gateway has no identity, because it does nothing. Simulated staff
  identity ("acting as") stays in the portals and is not authentication.

## 7. Portal deep links

Hermes3D renders Markdown links and opens them in a new tab. The portals read the link once
per browser session and **only select** what to show; they never act.

| Link | Opens |
|---|---|
| `:8510/?page=details&workflow=WF-0001` | Business: Workflow details |
| `:8510/?page=decisions&workflow=WF-0001` | Business: decisions (Business Approver; resubmit, withdraw, Business retries) |
| `:8511/?page=review&workflow=WF-0001` | Risk: Review workspace (formerly *Review and decide*) |
| `:8511/?page=failed&workflow=WF-0001` | Risk: Failed and incomplete (retry) |

Other recognised `page` values are `dashboard`, `submit`, `queue`, `assessment` and `workspace` (both open the Risk review workspace). An unknown
page or a malformed workflow ID is ignored.

## 8. Starting it (PowerShell)

Each service in its own terminal. Ollama usually runs already.

```powershell
# 1. The department portals (writers): :8510 and :8511
cd insurance-multi-agent-operations-lab
powershell -ExecutionPolicy Bypass -File scripts\run-portals.ps1

# 2. The gateway: http://127.0.0.1:7780 (reads var\opslab.db)
cd insurance-multi-agent-operations-lab
powershell -ExecutionPolicy Bypass -File scripts\run-gateway.ps1          # -Db PATH, -NoClaims

# 3. Optional: the Claims Review agent and its report viewer (unchanged repository)
cd hermes3d-claims-adapter
powershell -ExecutionPolicy Bypass -File .\start-adapter.ps1               # :7770
powershell -ExecutionPolicy Bypass -File .\start-viewer.ps1                # :8502

# 4. Hermes3D: http://localhost:3000
cd Hermes3D
npm.cmd run dev
```

In Hermes3D, on the connection screen:
1. Set **Backend** to `Custom backend`.
2. Set **Upstream URL** to `http://127.0.0.1:7780`.
3. Leave **Token** empty, and click **Connect**.

Three agents appear. Send `status` or `WF-0001` to either workflow agent, or `Review CLM-1004`
to Claims Review.

**Following the feed in a terminal** (the reference client):

```powershell
.venv\Scripts\python -m ops_lab.gateway.watch            # --after SEQ, --workflow WF-0001
```

**A demo beside your own portals.** Use a separate database and ports, and point the links at
them:

```powershell
.venv\Scripts\python -m ops_lab.portals both --db var\m6-demo\opslab.db --business-port 8520 --risk-port 8521
$env:OPSLAB_BUSINESS_PORTAL_URL = "http://localhost:8520"; $env:OPSLAB_RISK_PORTAL_URL = "http://localhost:8521"
.venv\Scripts\python -m ops_lab.gateway --db var\m6-demo\opslab.db
```

**Configuration:**

| Variable / option | Default | Purpose |
|---|---|---|
| `OPSLAB_GATEWAY_PORT` / `--port` | 7780 | listening port (127.0.0.1) |
| `OPSLAB_DB_PATH` / `--db` | `var/opslab.db` | the workflow database (read-only) |
| `OPSLAB_CLAIMS_ADAPTER_URL` / `--claims-adapter` | `http://127.0.0.1:7770` | `off` disables the Claims agent |
| `OPSLAB_BUSINESS_PORTAL_URL`, `OPSLAB_RISK_PORTAL_URL`, `OPSLAB_CLAIMS_VIEWER_URL` | :8510, :8511, :8502 | link targets (local only) |
| `OPSLAB_GATEWAY_ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | browser origins allowed to read `/ops/*` |

## 9. Verified live (2026-11-13)

All services ran on this machine with qwen3:8b. Hermes3D's real `/api/runtime/custom` proxy
was called exactly as its provider calls it. The demo used `var/m6-demo/opslab.db` and demo
portals on :8520/:8521; the normal portals and database were not touched.

**Contract**
- `/health`, `/state` and `/registry` passed through the proxy, giving three office agents.
- Chat from all three agents passed through the proxy.

**PRP-0002 (WF-0001)**
- Reached the Risk Review in 92 s, with model output at every step.
- The status view, polled through the proxy every 2 s, followed each real transition:
  1. Business waiting, then working;
  2. Risk working;
  3. Business consolidating;
  4. both completed.
- The assessment **repeated the M4/M5 errors**: CHG-1 and CHG-2 under CTL-FRAUD-02 instead
  of CTL-INTAKE-01; a weakened key control rated medium; non-key controls called "key".
- **Returned for revision** through the real Risk portal, opened by the gateway's deep link.
- The feed, status and chat showed the decision within seconds.

**PRP-0001 (WF-0002)**
- The Risk Agent produced a **labelled deterministic fallback** (draft invalid three times).
- The gateway showed:
  - `failed / incomplete / fallback`;
  - "INCOMPLETE (not successful)";
  - no review request;
  - an action link to the Risk portal's failed page.
- A retry through that page started the real background runner.
- The second attempt produced model output and reached review.
- That assessment was also **returned**: CHG-1 under CTL-INTAKE-01 instead of CTL-INTAKE-02;
  CHG-4's key-control bypass rated high, not critical; CHG-5 misreasoned.

**Claims**
- `Review CLM-1004` through Hermes3D, the gateway and the adapter ran the real v1 review in
  21 s.
- Status showed `working` then `completed`.
- The report link opened the viewer.
- Two simultaneous review requests: one ran, the other got the adapter's "still working"
  reply.

**Viewers and reconnection**
- 20 concurrent chats ("approve", "run", "retry"…) wrote nothing: events, step runs and
  approvals were unchanged.
- The watch client survived two gateway restarts and resumed from its cursor, with zero
  duplicates.

**No live workflow reached the Business decision.** Both real assessments were materially
wrong and were returned. That checkpoint, and acceptance at the Risk Review, are covered by
scripted tests only.

## 10. Limitations

- **Hermes3D on its own does not animate backend activity.** With M6 alone, its
  custom provider polls nothing, and office animations come from gateway "agent" frames that
  a Custom Runtime never sends. Without the fork change, activity is visible:
  - when you ask an agent (`status`, `WF-0001`);
  - as the office "working" state during a forwarded Claims review;
  - in `/ops/*` (the feed, status and workflow list).

  Live animation comes from the Hermes3D fork change in §11 (M6B), on the fork branch
  `feature/ops-lab-multi-agent`. It is not part of M6.
- The Claims status covers only the adapter's current or last review, held in memory, so a
  restarted adapter shows `idle`. There is no claims history or sequence; claims activity is
  not in the replayable feed.
- Status reflects **recorded** facts. A step whose process died shows `waiting
  (interrupted)` until a runner recovers it. The runner lock is checked per request (a file
  lock, not a heartbeat).
- The feed is polled, not pushed: up to about 0.5 s of latency inside a long poll.
- **Hermes3D's 3D interface was not visually verified during M6.** Nobody looked at the office
  in a browser then. The contract was exercised through Hermes3D's real server-side proxy,
  and `buildSyntheticAgents` / `resolveAssistantTextFromResponse` were ported to Python for
  tests. The later fork work (§11) inspected the office in Chrome.
- Bodies over 1 MB are not drained before rejection, so on Windows such a client may see a
  reset rather than the `400`.
- `/ops/*` responses for allowed origins are readable by any local page served from those
  origins. Their content is limited by §5.

## 11. Hermes3D fork change (M6B, 2026-11-13); not part of M6

**Status: M6 and M6B are complete.**
- Nothing in this section changes the M6 gateway, and none of the fork code is in this
  repository.
- The fork change is on the public fork `LengzaiLow/Hermes3D`, branch
  `feature/ops-lab-multi-agent`, at HEAD `d6a8481`. All four commits (§11.2) are on GitHub.
  - The branch is based on `feature/claims-agent-integration` (`c8ad946`).
  - It is not upstream and not the fork's `main`.
- Claims Assistant v1 and the Claims Adapter were unchanged by it.

### 11.1 Design

**Goal:** office agents animate from the real feed (start, end, error, tool activity) without
the user chatting, and without changing anything for runtimes that do not advertise the feed
(including the Claims Adapter used directly).

| File | Change | Why |
|---|---|---|
| `src/lib/gateway/GatewayClient.ts` | Add `dispatchLocalEvent(event: EventFrame)`, which calls the registered `eventHandlers`. Without `seq`, so gap detection is unaffected. | The office subscribes on the `GatewayClient` directly (`OfficeScreen.tsx`, `useRunLog.ts`, `useApprovalMetrics.ts`, `AgentsPageScreen.tsx`). A custom provider has no way to deliver frames to them today. |
| `src/lib/runtime/custom/provider.ts` | After connecting: if `/state.capabilities.protocol === "fmi-ops/1"`, long-poll `/ops/events` through `requestCustomRuntime` with a cursor (start at `/ops/agents.cursor`, so history is not replayed as animation). Map `agent.started`, `agent.step_completed` and `step_failed` to `{event: "agent", payload: {runId, sessionKey, stream: "lifecycle", data: {phase}}}`; map `agent.tool` to `{stream: "tool", data: {name: <tool>, toolCallId: "ops-<seq>", phase: "call", arguments: {target, code}}}`. Back off on errors or 429, and stop on disconnect. `onRuntimeEvent` stays a no-op. | `normalizeGatewayEvent` already turns the lifecycle frames into `run.lifecycle` events for the office, and `runtimeAgentEventWorkflow` appends a tool line for a non-`result` tool frame. The cursor gives no duplicates and resumes after reconnects. Runtimes without the capability are untouched. |
| new `tests/unit/customRuntimeOpsFeed.test.ts` (next to `customRuntimeRoute.test.ts` and `customRuntimeSessionsPatch.test.ts`) | Tests for: capability detection; frame mapping; cursor and dedupe; backoff; stop on disconnect; no polling without the capability; Claims Adapter behaviour unchanged. | Preserve the existing Claims integration and guard the new path. |

The lab side is ready: `fmi-ops/1`, `sessionKey` on every agent event, `phase` on step start and end
events, and
`watch.py` as the reference implementation of the polling loop.

### 11.2 As built: the four commits

| Commit | Message | What it does |
|---|---|---|
| `57289c5` | feat(gateway-client): deliver local runtime events and stop local sources | `GatewayClient.dispatchLocalEvent` delivers a frame to the office's event handlers, without a `seq`, so gap detection is unaffected. `registerLocalEventSource` keeps one source per key, and `disconnect()` stops every source. |
| `c568622` | feat(custom-runtime): integrate the FMI operations event feed | `custom/provider.ts` follows the feed only when `/state` explicitly advertises `fmi-ops/1`. It uses bounded long polls (`wait=20`, `limit=200`) through the existing proxy, GET only, with one cursor and duplicate suppression. Back-off runs from 1 s to 30 s, also on `429`, and the feed stops for good on a protocol change. It starts from "now" (`/ops/agents`), so history is not replayed. A run whose step stopped without a recorded end is shown as an error, and `agent.wait` reports open feed runs as running. |
| `be54aae` | fix(custom-runtime): keep feed runs visible through long model calls and office fleet refreshes | Found live: the office's fleet refresh (after 120 s without events, or on window focus) reset feed agents to idle mid-step, and a later recorded error was then ignored. The provider now sends content-free activity frames on recorded model calls and on confirmed still-working checks. It also re-sends an open run's start 750 ms after a refresh, at most once per refresh, and never over the agent's own chat run. |
| `d6a8481` | fix(office): stop the idle-lane render loop by keeping trigger-state updates identity-stable | Fixes a pre-existing `OfficeScreen` defect that also occurs on the unchanged branch and with every runtime (§11.3). |

**What the office is given** (Business Operations and Risk & Compliance only; nothing for
Claims Review, for human decisions, or for runs it never saw start):

| Recorded event | Office frame |
|---|---|
| `agent.started` | lifecycle `start` |
| `agent.model_call` | content-free activity: keeps the agent working, adds no transcript line |
| `agent.tool` | a tool line `<tool> (ops-<seq>)` with the target and result code |
| `agent.finished` | a `step_outcome` tool line, labelled `DETERMINISTIC FALLBACK (not model output)` for a fallback |
| `handoff.consultation_requested` / `_returned` | a `handoff` tool line, with the outcome (for example `incomplete`) |
| `human.review_requested` | an `awaiting_human_review` tool line |
| `agent.step_completed` / `_failed` / `_interrupted` | lifecycle `end` only for a completed step; `error` for a failed, incomplete or interrupted one |

**Tests:** `tests/unit/customRuntimeOpsFeed.test.ts` (26) and
`tests/unit/gatewayClient.localEvents.test.ts` (2). Frames are also checked through the
office's real event handler, normaliser and animation reducer. 20 of 21 mutants were caught;
the 21st is equivalent.

### 11.3 The React render-loop fix (`d6a8481`), committed and tested

**The defect:** in many fresh sessions the office logged a stream of "Maximum update depth
exceeded" errors, and its status display froze on a stale state. For example, an agent stayed
shown as working after its recorded end.

**The cause:**
1. When `OfficeScreen` commits at React's idle priority, its effects queue idle-lane updates.
   These stay pending while other work continues.
2. Meanwhile React re-applies every later queued state updater to the older base state on each
   render.
3. The trigger-state updaters built a new object on every application, so each render looked
   like a change and scheduled another one.

**The fix:**
- Updaters return the previous state when nothing changed.
- Every trigger-state and dance-latch update is wrapped so that re-applying it to the same
  state returns the same object (`createReplaySafeUpdater`).
- Updates capture their agent list and clock when they are queued.

What the office animates is unchanged.

**Tests:**
- `tests/unit/officeTriggerStateIdentity.test.ts` (8);
- `tests/unit/officeTriggerRenderLoop.test.ts` (5), with real React and its scheduler. The old
  pattern and content-equality alone both loop; the fix settles;
- 7 of 7 mutants caught.

### 11.4 Verification (2026-11-13)

- **Hermes3D suite at `d6a8481`:** 1,276 tests, 1,274 passing. (A re-run on 2026-11-27 is
  reported in the repository's `docs/evaluation.md`.)
  - **The 2 existing baseline failures remained.** They failed identically on the unchanged
    `c8ad946` and are unrelated to this change: `colorSemanticsGuard` (amber classes in
    `GatewayConnectScreen.tsx`) and `gatewayMediaRoute` (a symlink `EPERM` on Windows).
  - One pre-existing test (`useAgentSettingsMutationController`, a timeout) is occasionally
    flaky under full-suite load.
  - `tsc --noEmit` is clean. ESLint reports 0 errors and 9 warnings, the same as the
    baseline.
- **Browser, render loop** (fresh Chrome sessions, hardware WebGL, scripted feed): the loop
  occurred in 6 of 10 sessions before the fix and 0 of 10 after. A stale final display
  occurred in 6 of 10 before and 0 of 10 after.
- **Live, through this gateway with qwen3:8b:**
  - WF-0003 (PRP-0001) was shown Business → Risk → Business as recorded.
  - "Approve" requests typed in the office chat changed nothing.
  - The Risk Review decision was made in the Risk portal, and the office showed no
    animation or "approved" for it.
  - The office's only non-GET requests were the deliberate chat messages.
  - The gateway made no model calls.
- **Claims Adapter used directly:** works as before, and is never polled on `/ops/*`.
- **This lab:** 793 tests pass and ruff is clean. The 5 opt-in live Ollama tests
  (`-m ollama`) were **not rerun** as part of the final M6 regression; their last run, after
  M5, passed 3 of 5.

### 11.5 Known display limitations

- **Brief idle after a fleet refresh (about 1.6 s).** After the office re-reads its fleet (on
  window focus, at most every 15 s, or after 120 s without events), a feed agent shows idle
  for about 1.6 s, until its open run is re-asserted. The office's 5 s "working" hold usually
  hides this in the summary, but the run's elapsed timer restarts. A complete fix needs
  Hermes3D's status inference to accept runtime-reported runs, which is outside the files
  this change modified.
- **Hand-off overlap.** The office keeps an agent's "working" animation for up to about 5 s
  after its last activity. At a hand-off the next agent starts inside that window, so both
  can show as working for a few seconds; the live run showed "2 working" briefly at each
  hand-off.
- **A temporary animation hold is not proof that two backend agents were executing
  simultaneously.** Workflow steps run one at a time under the single runner. The recorded
  `agent.started` and `agent.step_completed` events in `/ops/events` are the authority.
- **Office opened mid-run.** It shows activity from "now" only. An agent's earlier recorded
  failure is not shown until its next run, because history is not replayed.
- **Claims activity is not in the feed.** The Claims agent animates only during a
  chat-forwarded review, as before.

### 11.6 Correctness is still the priority

The office shows what was recorded, not whether an assessment is right. In the live M6B run,
WF-0003's Risk assessment passed every code check, but it did not map CHG-1 (fewer intake
fields) to CTL-INTAKE-02 (Mandatory lodgement data). It was returned for revision in the Risk
portal. **Risk assessment correctness and repeatability remain the M7 priorities**
(`docs/roadmap.md`, standing priority).
