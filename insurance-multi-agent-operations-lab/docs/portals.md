# Department portals (M5 as built)

Two Streamlit web apps for the fictional insurer FMI, running on this machine only:

| Portal | URL | Who uses it |
|---|---|---|
| **Business Operations** | http://localhost:8510 | Business Managers (submit, revise, withdraw), Business Approvers (the business decision), AI Operators (retry failed Business steps) |
| **Risk & Compliance** | http://localhost:8511 | Risk Reviewers (review the AI assessment, decide), AI Operators (retry failed consultations) |

Both use the same workflow database and the same application layer (`ops_lab.app`) as the
`opslab` CLI. A workflow submitted in one portal, or in the CLI, appears everywhere.

## Launching (Windows PowerShell)

From the project folder:

```powershell
# Both portals, one window (Ctrl+C stops both):
powershell -ExecutionPolicy Bypass -File scripts\run-portals.ps1

# Or one at a time, each in its own window:
powershell -ExecutionPolicy Bypass -File scripts\run-business-portal.ps1
powershell -ExecutionPolicy Bypass -File scripts\run-risk-portal.ps1

# Without the scripts (equivalent):
.\.venv\Scripts\python -m ops_lab.portals both
.\.venv\Scripts\python -m ops_lab.portals business --db var\scratch.db

# A second pair beside the usual one, e.g. for a demo database (M6):
.\.venv\Scripts\python -m ops_lab.portals both --db var\m6-demo\opslab.db --business-port 8520 --risk-port 8521
```

Then open http://localhost:8510 and http://localhost:8511.

- **One database.** Both portals use `--db` if given, otherwise `OPSLAB_DB_PATH`, otherwise
  `var/opslab.db`. The scripts accept `-Db var\other.db`.
- **Local only.** The servers listen on `127.0.0.1`. Streamlit's usage statistics are off
  (`.streamlit/config.toml` and the launch flags).
- **Agents need Ollama** with `qwen3:8b`. The portals show the model status in the sidebar. If
  the model is not ready, the Run buttons are disabled and nothing is attempted.
- **`-ExecutionPolicy Bypass`** is only needed if PowerShell blocks local scripts; the
  `python -m ops_lab.portals` form never needs it.
- **Deep links (M6).** A URL such as `http://localhost:8511/?page=review&workflow=WF-0001`
  opens that page with that workflow selected, once per browser session. The AI Operations
  Centre gateway builds these links (`docs/gateway.md` §7). A link only *selects* what to show;
  it never acts. Unknown pages and malformed workflow IDs are ignored.
  - Business pages: `dashboard`, `submit`, `details`, `decisions`.
  - Risk pages: `queue`, `assessment`, `review`, `failed`.

## Architecture

```
Browser --HTTP (127.0.0.1)--> Streamlit portal script (one run per interaction)
   ops_lab.portals.business / risk   pages: forms, tables, badges (no business rules)
   ops_lab.portals.ui                shared kit: identity, escaping, one-action-per-click, provenance
        |  read                                   |  act
   ops_lab.app.queries                ops_lab.app.actions -> WorkflowService / ApprovalService
                                      ops_lab.app.runner  -> background `python -m ops_lab run` (lock, recovery)
        |                                         |
   SqliteStore (opened and closed in every script run; never shared between sessions)
```

**Rules, each enforced by a test:**

1. **No writes from portal code.** The portals never open SQLite, change a state, or call the
   M1 services or the engine directly. Everything goes through `ops_lab.app`.
   `test_front_ends_never_write_to_the_database_directly` and
   `test_portal_pages_only_use_the_application_layer` scan the source.
2. **Viewing never changes anything.** A page load or refresh only reads. A test renders every
   page, for several identities, and checks that the audit log did not grow.
3. **Agents never run inside a page.** Streamlit stops and reruns a page script by raising
   `BaseException`s; a step run inside the page would be torn down mid-way. The **Run** buttons
   start the existing runner as a separate background process
   (`ops_lab.app.runner.start_background_run`: `python -m ops_lab run --wait-lock 10`). It uses
   the same runner lock, the same recovery and the same model check. The run survives page
   reloads and even a portal restart. Its log, which holds metadata only, goes to
   `var/runner-logs/` (git-ignored).
4. **Progress is real.** The progress panel lists the step and agent events the runner has
   committed, refreshing itself every 3 s only while a runner holds the lock. There are no
   estimates, percentages or invented steps.
5. **Each click acts at most once.** Actions run in Streamlit callbacks carrying a nonce created
   when the button was drawn. A repeated nonce (a double click) is ignored. After a submission
   or decision the form is replaced by the new state, so a refresh cannot repeat it.
6. **Decisions quote what was on screen.** The decision callback carries the package SHA-256
   that the page displayed. If the package changed meanwhile (for example a resubmission), the
   Approval Service refuses it as `stale_package`, and the portal says to review again.
7. **Untrusted text is escaped.** Proposal and model text is shown through `ui.esc`: control
   characters are removed and every Markdown character is backslash-escaped. Link and image
   syntax cannot form, so no external image is ever fetched. Text inside a code span (citation
   IDs) goes through `ui.code`, which removes backticks and line breaks instead. The only HTML is
   one static stylesheet from `ops_lab.portals.theme` (see "Visual system"); no page text ever
   reaches it, and `unsafe_allow_html` is never used (`tests/unit/portals/test_theme.py`).
   Streamlit's colour and icon directives inside such text are cosmetic. That they stay
   inert was checked at the Markdown-source level, not in a browser.

## The Business Operations Portal (8510)

| Page | What it does |
|---|---|
| **Dashboard** | real counts by state; *your* proposals and the decisions waiting for you; all workflows; "Run all pending agent work" |
| **Submit a proposal** | start from PRP-0001, PRP-0002 or a blank form. One change per line, with an optional detail after ` -- `. The acting Business Manager is always the submitter. Then "Start the AI analysis" |
| **Workflow details** | the state and its explanation, next actions, run and resume, live progress. Tabs: the Business analysis (benefits and drawbacks with citations, assumptions, uncertainties); the Risk consultation as returned to Business (questions, outcome, findings by change, provenance); the recommendation, with **"How the Risk findings shaped each change"** (finding severities, the code-enforced severity rule, the position); sources; messages |
| **Decisions and actions** | the business decision on the pinned package (Risk decision and conditions, findings, recommendation, hash, confirmation); resubmission of a returned proposal (submitter only); withdrawal (submitter only); retry of failed Business steps (AI Operator) |

**Access to source text** uses the Business Operations context:
- shared documents;
- Business documents;
- restricted Risk sections that this workflow's outputs cite, for its participants (the
  submitter, Risk Reviewers and Business Approvers).

**Confidential Risk text is never shown in this portal, whoever is acting.** Even a Risk
employee (STF-004) acting there is treated as a non-Business reader. Confidential section
titles are withheld from every list.

## The Risk & Compliance Portal (8511)

| Page | What it does |
|---|---|
| **Review queue** | counts; packages waiting for *your* review (by the advisory role and segregation-of-duties check), with a button that opens the next one in the review workspace (navigation only); failed or incomplete consultations; all workflows |
| **Review workspace** | one page per workflow (since 2026-11-15; it replaces the former *Assessment* and *Review and decide* pages). **Header:** the workflow or package, its state, revision and recorded timeline, and either the pinned package hash (a Risk review package is open on the current revision) or a **Read-only** badge with the reason. **1 · Assessment:** counts at a glance; **"Checked by code" versus "For you to judge"**; tabs for *Findings and evidence* (provenance and completeness, findings by change, each finding with its severity source, the model's control effects marked unverified, evidence quotes, verified citations, answers, the model's uncertainty, guardrail notes, findings by severity and by control), *Proposed changes* (each change with the findings recorded against it), *Business recommendation* and *Cited sources* (Risk access rules: confidential Risk sections for Risk staff). **2 · Your review and decision:** the reviewer checklist and the decision (accept, accept with conditions, return for revision) with rationale and confirmation, shown **only** when the current revision has an open Risk review package. Historical revisions, decided workflows and failed consultations stay readable and never offer the form. With a package open, the page shows exactly what the hash pins (`queries.checkpoint_view`); otherwise the revision's latest outputs (`queries.findings_view`). |
| **Failed and incomplete** | consultations that failed or are incomplete (fallback and incomplete badges, the reason, unanswered questions); retry (Risk Reviewer or AI Operator) and run. **There is no path from here to an approval.** |

**The reviewer checklist.** Each item is *Not checked yet*, *Confirmed* or *Problem found*:

| Item | The question |
|---|---|
| Control applicability | does each finding name the control the change actually affects, not just a real, active one (all code checks)? |
| Severity accuracy | is each control effect the model classified right, and does each rating meet RMP-POLICY 5.1 including its impact clauses (critical: a key control removed or bypassed, or a likely breach of law; high: a key control materially weakened, or a significant financial, customer or regulatory impact; medium: a partly weakened control, or a noticeable impact)? Code applies only the control-effect clauses, to the model's classifications. |
| Missing risks | is every material risk covered by a fitting finding or a cited no-finding conclusion? |
| Evidence relevance | do the cited passages actually support each finding? |
| Completeness | are all questions answered, and are the limitations acceptable? |

A decision needs every item answered, plus the confirmation that you reviewed the package.
The answers are appended to the recorded rationale (`[Reviewer checklist] ...`).

If **control applicability, severity accuracy or missing risks** is marked *Problem found*:
- the portal recommends **return for revision** and explains why;
- an acceptance is refused unless you tick an explicit **override** *and* write an **override
  justification** (at least 20 characters). Both are recorded in the rationale
  (`[Override: accepted despite material checklist problems] <your justification>`).
- An override only lifts the portal's own guard. The decision still goes to
  `ApprovalService.decide()`, which applies every rule: role, active status, segregation of
  duties, state, package hash and rationale. A test shows an inactive reviewer's override
  refused.
- **Your own rationale must meet the Approval Service's minimum by itself.** If it is shorter,
  it is passed to the service unchanged and refused as `missing_rationale` (recorded), so the
  appended checklist text can never make an empty rationale pass.

**Why not accept with conditions?**
- The assessment is immutable and pinned by hash. Conditions sit *next to* it, so the wrong
  control IDs or severities would stay in the record that the Business Approver and every
  later reader rely on, presented as accepted.
- Conditions are requirements on the *change*, not corrections to the *assessment*.
- A return gets a new consultation, a new assessment and a new package hash.

## Visual system (2026-11-15)

One look for the FMI platform, shared with the Claims Review Assistant and its report viewer
(separate projects, each with its own copy; no runtime coupling).

- **Theme** (`.streamlit/config.toml`): off-white ground, navy ink, a navy navigation rail, soft
  blue and teal accents, 10px radius, heading and metric scales. Red and amber are reserved for
  severity and warnings: critical red, high orange, medium amber, low neutral. The launcher
  passes each portal's accent (`theme.ACCENTS`: Business teal, Risk navy); the developer toolbar
  is hidden (`client.toolbarMode = "minimal"`).
- **Stylesheet** (`ops_lab.portals.theme`): white cards, the page header, and tinted panels that
  say who produced their content. Hooks are the `st-key-*` classes of keyed containers and a few
  `data-testid` attributes.

  | Panel / badge | Means |
  |---|---|
  | blue, "Written by an AI agent", "Model-generated finding" | model output |
  | green, "Checked by code" | verified or computed by deterministic code |
  | amber, "Needs human judgement" | the reviewer's questions; the model's open questions, limitations and suggestions |
  | navy, "Human decision" | a checkpoint decision form |
  | red, "No path to approval" | failed or incomplete consultations |

- **What the Risk portal now shows per finding:** whether the stored severity is the model's
  rating or was raised by code (`model_severity`), and the model's control-effect
  classifications, labelled as not verified by code. Code applies RMP-POLICY 5.1 to the effects
  the model states; it does not check that an effect or a control is right.
- **Workflow timeline:** the states a revision has entered, from the recorded `state.changed`
  events only. Nothing is predicted or shown as complete before the engine records it.
- **Workflow tables:** a Stage column says who a workflow waits for: an AI agent, a human gate,
  attention, or nobody (closed).
- Presentation only: no workflow, agent, policy, approval or database code changed.

## Live demonstration (2026-11-12) and what it did not show

These were run through the portals' own code, against the real model and the real background
runner, on `var/m5-demo/opslab.db`:

| Workflow | Result |
|---|---|
| PRP-0002 | model output at every step. Wrong controls on CHG-1/CHG-2 and an under-rated CHG-2. **Returned for revision** (checklist: control applicability and severity) |
| PRP-0001 | model output at every step. CHG-4 under-rated under the wrong control. **Returned for revision** |
| PRP-0001 revision 2 | the Risk step timed out (180 s), then three unusable drafts. **Labelled fallback**, `risk_consultation_failed` |
| its retry from the Risk portal | **labelled fallback** again |

**No live-model workflow was approved in M5. Live, the Risk Review checkpoint was exercised only with return-for-revision decisions, and the other attempts failed safely before review. Acceptance at the Risk Review and the whole Business decision checkpoint were tested only with scripted workflows (AppTest).**

The opt-in live tests after M5 passed **3 of 5**. The two end-to-end tests fell back safely
twice in a row, through model variability that starts upstream of any M5 change (see the
roadmap's M5 entry). The live suite is therefore **not** fully passing at M5.

## Identity and roles

The sidebar's **Acting as** selector picks a fictional person (`data/staff.json`) and always
shows the notice that this is **simulated identity, not authentication**.

- **The selector is filtered for convenience:** the Business portal lists managers, approvers
  and AI Operators; the Risk portal lists Risk Reviewers and AI Operators.
- **The services still decide everything:** roles, active status, submitter-only actions,
  segregation of duties, state and package hash. Buttons that cannot work for the acting
  person are disabled with an explanation. Any action the services refuse is shown with its
  code, the rule, why it exists and what to do, and is recorded in the audit log.

## Provenance on every AI output

| Badge | Meaning |
|---|---|
| `Ollama model output (qwen3:8b)` | written by the local model in the recorded step attempt |
| `Deterministic fallback (...): NOT written by the model` | rules-only placeholder after unusable drafts; never complete, never approvable |
| `Incomplete assessment` | the consultation is incomplete; it is never packaged for approval |
| `Model output (no agent-run record)` | only seen with test doubles, which record no agent run |

Every assessment shows this note: *verified means retrieved and quoted word for word, not
that the finding is right.* A fallback, or a technically valid citation, is never presented
as proof that an assessment is correct.

## Reliability

| Situation | What happens |
|---|---|
| Ollama down or the model missing | the Run buttons are disabled with the reason; nothing is started and no attempt is used up |
| A runner is already working | the Run buttons are disabled; the runner's progress is shown |
| A slow model call | the runner waits up to the per-call timeout (180 s by default); the page stays usable and shows the recorded progress |
| A model timeout or unusable drafts | the step fails or falls back, as in M3 (labelled), and the workflow parks in a `*_failed` state for a human retry |
| An interrupted step (the runner's process stopped) | a warning; the next run recovers it (abandoned, counts as one attempt) |
| A stale package | `stale_package`: review again |
| A double click or a refresh | nothing is repeated |
| A portal restart | nothing is lost: all state is in SQLite; a background run continues |

## Tests

- **`tests/portals/test_business_portal.py` and `test_risk_portal.py`** (Streamlit AppTest)
  drive the real portal scripts against a real database. The agents are scripted, and the
  background launcher is replaced by the same `run_once` in-process. They cover:
  - navigation and every page for every identity;
  - submissions, the template submitter, non-managers, invalid input, Markdown injection;
  - run, model down, a busy runner, interrupted steps, real-event progress;
  - confidential and restricted source access;
  - provenance and fallback badges;
  - the business decision, confirmation, segregation of duties, stale hashes;
  - resubmission, withdrawal, retry;
  - the checklist, the return-for-revision guidance, the override (which needs a justification,
    is recorded, and cannot bypass the Approval Service), and the rule that the appended
    checklist never satisfies the rationale minimum;
  - inactive and missing roles;
  - failed and incomplete consultations (visible, never approvable, retry);
  - refreshes never repeating an action;
  - persistence across new sessions.
- **`tests/unit/portals/test_portal_units.py`:**
  - escaping;
  - the once-per-click guard;
  - the form round trip of both demonstration proposals;
  - the portal access context;
  - state explanations; the checklist;
  - the runner probe and lock waiting;
  - the launch flags.
- **`tests/integration/test_portals_runner.py`** starts the **real** background runner process:
  its log, the model-down refusal and waiting for a finishing runner.
- **The structural tests** in `tests/unit/app/test_app_layer.py`.

These tests check behaviour, access and integrity. They do not check that any AI assessment
is correct (roadmap: standing priority).
