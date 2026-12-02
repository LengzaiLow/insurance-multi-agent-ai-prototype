# Evaluation

Three kinds of evidence are reported separately and never combined into one score:

1. **Software checks:** does the code enforce its rules?
2. **The Claims Review Agent benchmark:** how well does the hybrid claims pipeline perform on
   synthetic claims?
3. **The Risk & Compliance Agent benchmark:** are the agent's control mappings and severities
   correct?

**Passing software tests is not evidence of AI accuracy.** The tests script the model's turns.
A real model-written assessment can pass every check and still be wrong.

## 1. Software checks

| Suite | Result | What it covers |
|---|---|---|
| Claims assistant | 397 passed (2 opt-in live tests deselected) | Validation rules, retrieval and version scoping, the tool loop and budgets, guardrails, report schema, audit records, untrusted-text escaping, the Streamlit app |
| Claims adapter | 111 passed | The Custom Runtime HTTP contract, chat summaries, link safety, snapshot integrity, the viewer, and 74 HTTP security regression tests: Host allowlist, browser requests, content types, malformed bodies, generic errors, and that a rejected request starts no review and writes no record |
| Operations lab | 1,195 passed (5 opt-in live tests deselected) | Contracts and routing, the workflow engine and resume, approval rules and database triggers, the audit chain, knowledge access control, evidence checks, both agents (scripted), the CLI, both portals, the gateway, the evaluation scorer |
| Hermes3D fork at the pinned commit: the 6 test files of this project's integration | 55 passed; TypeScript typecheck clean | The Custom Runtime session fixes, the operations feed, local runtime events, the office render-loop fix |

These are from a fresh clone on Windows 11 with Python 3.15.0, on 2026-11-27.

**The 55 Hermes3D tests are not the whole Hermes3D suite.** They are the six test files that
cover this project's changes to the fork. The full suite at the same commit (`d6a8481`) was also
run once on 2026-11-27, with Node.js 24.21.0 on the same machine. Vitest reported **189 test
files, 4 of them failed, and 1,276 tests: 1,269 passed, 5 failed and 2 skipped.** The four failed
files were then run on their own:

| Test file | In the full run | Run on its own |
|---|---|---|
| `colorSemanticsGuard` | 1 of 1 test failed | 1 of 1 failed |
| `useAgentSettingsMutationController` | 1 of 22 tests failed | 22 of 22 passed |
| `useRuntimeConnection` | 3 of 4 tests failed (two hit the 5 s test timeout) | 4 of 4 passed |
| `gatewayMediaRoute` | **The file failed to load:** its `beforeAll` hook timed out after 10 s, so its 2 tests did not run. These are the 2 skipped tests | 1 failed (`EPERM`: Windows refused to create a symbolic link), 1 passed |

So the 5 failed tests are 1 in `colorSemanticsGuard` and 4 that failed only under full-suite load.
The two failures recorded on 2026-11-13 are the two that also fail when run on their own:
`colorSemanticsGuard`, and the symbolic-link test in `gatewayMediaRoute`. In this full run the
symbolic-link test was among the 2 skipped, not among the 5 failed.

**What the evidence shows about the causes:**

- **`colorSemanticsGuard`** flags four amber colour classes in `GatewayConnectScreen.tsx`. That
  file and the test are identical in the fork and in upstream Hermes3D's `main` (commit
  `beb7629`, from which the fork branches). So this failure does not come from the fork's
  changes.
- **`gatewayMediaRoute`** fails because Windows did not allow the test to create a symbolic link
  in this environment. The route and its test are also identical to upstream.
- **The four load-related failures** pass on their own, and their cause was not established.
  `useRuntimeConnection` uses `GatewayClient.ts`, which the fork changed, so they are not
  attributed to upstream code.

**Mutation checks during development.** Each safety rule was deliberately broken to confirm that
a test fails. They are part of the development process and are not rerun here.

**Live-model tests** (`-m ollama`) show that the real model calls its tools and that injected
text never reaches it. They do not measure correctness.

## 2. Claims Review Agent benchmark

Measured on 2026-11-11 over 16 synthetic benchmark claims with `qwen3:8b` (Q4_K_M, temperature
0, seed 42), on one RTX 5060 Ti 16 GB. The method and full figures are in the claims
assistant's [evaluation](../ai-insurance-claims-assistant-prototype/docs/evaluation.md) and
[results](../ai-insurance-claims-assistant-prototype/evaluation/results/latest/summary.md). These
results files are published. They record the SHA-256 hashes of the data they were measured on,
and the published claims, policies, benchmark and query files match those hashes. The results
include per-claim metrics and the clause IDs retrieved and cited. The model-written report text,
the transcripts and the audit logs of the run are not published.

The review pipeline is unchanged since this measurement: later changes only escape the
displayed report text.

| Measured | Result |
|---|---|
| The model **alone** finding missing or invalid fields (ablation) | Precision 0.21, recall 0.72: it flagged many fields that were present or not required |
| The deterministic validator on the same task | 1.00 / 1.00, by construction: it is scored against the rules it implements |
| Model citations that referred to clauses actually retrieved | 70 of 73. The 3 invented ones were removed by the guardrails |
| Report citations in the hand-labelled "most relevant" set | 26 of 70 (37%): the model often cites supporting clauses rather than the key one |
| Structured drafts valid at the first attempt | 16 of 16 |
| Latency per model-assisted review | Mean 16.0 s, maximum 20.5 s |
| Consistency, 3 runs per claim at temperature 0.6 | Jaccard similarity of retrieved clauses 0.69, of cited clauses 0.65 |

**What this shows:** the hybrid design matters. The model is unreliable at deciding what is
missing, so code decides it, and the model investigates, summarises and suggests.

**What it does not show:** real-world accuracy or business value. The data is small, synthetic
and written by the same author as the system.

## 3. Risk & Compliance Agent benchmark

The method is in the lab's [evaluation guide](../insurance-multi-agent-operations-lab/docs/evaluation.md).

- **Reference assessments.** For each proposed change, a reference records the controls that
  should be found, the effect on each control, and the severities allowed by the fictional risk
  policy (RMP-POLICY 5.1).
- **The references are drafts.** They were written from the fictional policy corpus and reviewed
  by the author, not by insurance or compliance professionals. **The benchmark is not blind:**
  earlier agent runs had been seen.
- **Scoring.** A deterministic scorer compares each assessment with its reference. A model is
  never used as a judge.
- **Published cases.** This repository includes the four development proposals. A sealed set of
  held-out cases is kept private, so that it remains a fair test of future changes.
- **The run records are not published.** The baseline figures below come from the experiment's
  private run records: frozen inputs, transcripts, per-run scores and reports. Those records,
  and the held-out cases, are not in this repository. **Readers therefore cannot verify the
  historical results below from the underlying records.** With the published development
  cases, the experiment can be run again. Model outputs vary between runs, so a new run gives
  new results; it does not reproduce these ones.

### Baseline (2026-11-13, development cases)

The agent version is prompt `2026-11-12.m3.2`, before the changes below.

| Condition | Result |
|---|---|
| Risk assessment only, 5 runs for each of 4 proposals | 20 of 20 completed; **19 of 20 materially wrong** (missed or inapplicable controls, or severities below the policy minimum) |
| Production checks on those 19 | **All passed** every evidence check, so only a human reviewer could catch them |
| Whole workflow, 3 runs for each of 2 proposals | One proposal reached human review 3 of 3 times. The other failed closed 3 of 3 times, on the confidentiality and quotation checks |
| Repeatability | Not reliable across sessions, even at temperature 0 with a fixed seed |

Held-out runs were collected under seal and have not been scored.

### After the baseline

The Risk Agent was then changed (prompt `2026-11-15.m7.4`):

- the model states the effect on each control, and code derives the minimum severity from the
  policy (the model's own rating is kept for audit);
- each finding covers one change;
- finding keys stay stable across repairs;
- removal repairs are explicit;
- draft lists are never silently truncated.

**These changes have not been re-evaluated on the benchmark.** They were checked only with single
development runs. The most recent one completed with one wrong control mapping and one
over-rated severity. No claim is made that accuracy improved.

### Known failure cases (live runs)

- Real but inapplicable controls, cited with valid evidence.
- Key-control weaknesses rated too low; and, after the severity change, one rated too high.
- Non-key controls described as key.
- Spurious findings on harmless "decoy" changes.
- Labelled fallbacks when the model could not produce a valid draft.

This is why every assessment goes to a human Risk Officer. When a control mapping is materially
wrong, the recommended decision is "return for revision": conditions attached to an acceptance
do not correct the stored assessment.
