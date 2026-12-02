# Risk assessment evaluation (Milestone 7)

How the lab measures the Risk & Compliance Agent:
- whether its assessments name the right controls with the right severities;
- how reliably and repeatably it gets there on a local model;
- what a careful reviewer would have to do with its output.

This is measurement only. Nothing here changes the agent, its prompts, the workflow or any human checkpoint.

- **Package:** `src/ops_lab/evaluation/` (`python -m ops_lab.evaluation`). No production package
  imports it (a structural test).
- **Benchmark data:** `data/evaluation/`: proposals, reference assessments and the manifest. It sits
  outside the knowledge base, so retrieval can never load it.
- **Generated results:** `var/evaluation/<experiment>/` (git-ignored): frozen inputs, run records,
  skips, transcripts, scratch databases, scores and reports.

> **Passing tests do not show that the Risk Agent is accurate.** The test suite shows that the
> code enforces its rules: evidence checks, coverage, fail-closed paths, human gates. It does not
> show that a model-written assessment names the right controls or severities. That is measured
> separately, against reference assessments, and those references are themselves drafts from a
> project review of a fictional benchmark, not professional validation.

## 1. Four layers, never combined

| Layer | Question | Evidence | Result |
|---|---|---|---|
| 1. Software correctness and policy enforcement | Does the code enforce the rules? | the pytest suite and mutation checks; in a report, the safeguards observed acting | pass/fail; counts |
| 2. Assessment correctness | Did the assessment name the right controls, effects and severities? | scoring against the reference assessments | ratios and error counts per proposal |
| 3. Local-model reliability, repeatability and cost | How often does a run complete or fail closed, how stable are its conclusions, and what does it cost? | repeated runs on frozen inputs | rates, agreement, distributions |
| 4. Human review and operational consequences | What would a careful reviewer do with each run? | a written rubric, plus recorded human decisions (kept apart) | decision counts, dangerous-acceptable runs, time |

There is no headline quality score. The Risk Agent never grades itself, and no model is used
as a judge.

## 2. The benchmark

Seven synthetic proposals: four development (dev) cases and three held-out cases.
- PRP-0001 and PRP-0002 are in `data/proposals/`;
- PRP-0003 and PRP-0004 are in `data/evaluation/proposals/`.

> **Public repository: the held-out cases are not published.** The proposals, reference
> assessments and expected answers of the three held-out cases (PRP-0005 to PRP-0007) are kept
> private, so that they remain a sealed test of future agent changes. The manifest lists the dev
> cases only, and the counts below are those of the published dev references.

There is one reference assessment per proposal, `data/evaluation/references/REF-PRP-NNNN.vN.json`
(`ops_lab.evaluation.references`). For each change it records:

- **disposition:**
  - `finding_required` (13 changes in the dev references);
  - `no_finding` (4 decoys: a finding is wrong);
  - `either` (4: a finding and an evidenced no-weakness conclusion are both reasonable; left out of
    disposition scoring).
- **expected controls**, each:
  - `required` (it must be found) or `acceptable` (citing it is not an error, and neither is omitting it);
  - with the **effect** on the control: removed or bypassed, materially weakened, partly weakened, or not weakened;
  - with whether that effect is **stated in a cited section** or is a **reviewer judgement**;
  - with the acceptable severities, verbatim supporting quotations and a rationale. Confidential
    sections are cited, never quoted.
- **not applicable:** superficially related controls that do not apply, and why.
- **alternative readings** where the written policy supports more than one. Each has its own effect,
  severities, rationale and source support. Alternatives are not allowed where a cited section
  states the effect outright, and all the readings together may never accept every severity.
- **uncertainty** and **disputed** flags (section 4).
- **policy versions:** the version of every document in force on the reference's `as_of`
  (2026-11-13).

**Checks** (stable problem codes):
- schema;
- active catalogue controls only;
- severities inside the RMP-POLICY 5.1 range for the stated effect;
- cited sections that exist and are in force on `as_of`;
- quotations that are exact text of the cited section;
- proposal and corpus hashes unchanged;
- recorded policy versions equal to those in force;
- manifest hashes.

`.gitattributes` keeps `data/evaluation/`, `data/knowledge/` and `data/proposals/` on LF line
endings, so the pinned file hashes survive a checkout on any platform.

**Status and authorship.**
- All seven references (the four published dev references and the three private held-out
  ones) are **drafts**, and every report scored against them carries a **PROVISIONAL** banner.
- They were drafted from the fictional policy corpus, not from model outputs. The author then
  reviewed them and took provisional decisions on four items (2026-11-14).
- That review is a project review of a fictional benchmark, not professional insurance or
  regulatory validation.
- **The benchmark is not blind:** the reference author and the coding assistant had seen earlier
  Risk Agent runs on PRP-0001 and PRP-0002.
- Each reference carries a changelog. Results record the reference version and SHA-256, and
  results are compared only within one version.

## 3. Severity: RMP-POLICY 5.1 as code, and readings as sets

`policy_severity(effect, key_control, likely_breach_of_law)` applies only the control-effect
clauses of RMP-POLICY 5.1:

| Effect | Key control | Non-key control |
|---|---|---|
| removed or bypassed | **critical** (rule) | medium-high (judgement) |
| materially weakened | **high** (rule) | medium-high (judgement) |
| partly weakened | medium-high (judgement) | medium-high (judgement) |
| not weakened | low-medium (judgement) | low-medium (judgement) |
| any, with a cited likely breach of law | **critical** (rule) | **critical** (rule) |

Two readings are built into this table:
- when the conditions of several ratings are met, the highest applies;
- a control that is removed or materially weakened has at least been "partly weakened".

The impact wording ("noticeable", "significant") is a judgement. **The effect itself is always an
input**, never computed.

**Severities are sets, never intervals.** A reading allows exactly the severities it lists.

**Claims.** A finding has one severity however many changes and controls it names, so severity
is judged per **claim**: one finding's severity as it applies to one of its changes, against the
expected controls that finding names for that change. For one choice of reading per control, a
severity is valid when:
- at least one control's reading allows it; and
- it is at or above every control's lowest allowed severity.

| Outcome | Meaning |
|---|---|
| `exact` | valid with every control on its primary reading |
| `alternative` | valid only under a documented alternative reading |
| `under` / `over` | below or above every valid severity (genuine errors) |
| `unsupported` | between valid severities, but allowed by no combination of readings (a genuine error, never accepted as an alternative) |
| `carried` (pairs only) | outside the control's own readings but justified by another expected control in the same claim; never applies to under-rating |

So a harmless associated control is not penalised for sharing a finding with a critical one,
and a companion never rescues an under-rated required control.

## 4. Layer-2 metrics, disputes and exclusions

The unit is the (change, control) pair. Each finding asserts every combination of its changes
and controls. Pairs from findings naming several changes *and* several controls are marked
`combined_finding`.

**Ratios, reported side by side:**
- key-control required-pair recall;
- required-pair recall;
- pair precision;
- disposition accuracy.

**Pair errors:**
- `missing_required_key`, `missing_required_nonkey`;
- `wrong_control`, marked `anticipated` when the reference lists the control as not applicable;
- `spurious_pair`;
- `severity_under`, `severity_over`, `severity_unsupported`;
- informational only: `control_citation_unlinked` and `reference_support_not_cited`. A citation
  that defines or names a control shows that the citation is about the control, never that the
  control applies to the change.

**Change errors:** `missed_change`, `spurious_finding`, `change_not_covered`.

**Materially wrong (rubric v1):** a required key-control pair is missing, or is rated below every
documented reading.

**Disputed items** are excluded from every ratio and error count:
- a disputed change, or a disputed expectation;
- pairs the agent asserts on them, which are reported as `excluded_disputed`, neither correct nor
  wrong.

Each score reports what was excluded: disputed changes, disputed expectations, excluded required
and key-required pairs, and asserted pairs on disputed items.

**The current disputes and gaps** (the author's provisional decisions, 2026-11-14):

| Item | What is disputed | Possible coverage gap |
|---|---|---|
| PRP-0002 CHG-4 | whether CTL-PRIV-01 governs sharing claims data with a repairer | no catalogued control covers sharing claims data with third parties |

One further disputed expectation belongs to a held-out case and is not published.

- Disputed changes are `either`, so no control mapping is forced.
- The production finding contract requires at least one control ID per finding. This is noted
  for future design work, and the schema is unchanged.
- As a consequence, CTL-PRIV-01 is never a required expectation in the current set, so a missed
  privacy control cannot be measured.

## 5. Running an experiment

```powershell
# 1. Freeze inputs through the production workflow: the real Business Agent, on a scratch database.
.venv\Scripts\python -m ops_lab.evaluation freeze --experiment NAME --as-of 2026-11-13 PROPOSAL.json ...
# 2. Repeated Risk consultations on the frozen inputs (resumable).
.venv\Scripts\python -m ops_lab.evaluation run --experiment NAME --mode risk_only --condition grants --condition no_grants --repeats 5
# 3. Whole workflows, up to the first human checkpoint.
.venv\Scripts\python -m ops_lab.evaluation run --experiment NAME --mode end_to_end --repeats 3 PROPOSAL.json ...
# 4. Progress, then scoring, after the runs have finished.
.venv\Scripts\python -m ops_lab.evaluation status --experiment NAME
.venv\Scripts\python -m ops_lab.evaluation score --experiment NAME [--decisions-db PATH]
.venv\Scripts\python -m ops_lab.evaluation report --experiment NAME
```

**Freezing.**
- `freeze` submits the proposal to the real workflow.
- The production steps build the consultation request (Q-1 plus the Business Agent's questions)
  and issue the Business knowledge grants.
- A capturing port then records what the Risk Agent would receive.
- The grant IDs, scope, reason and source analysis are recorded. A fresh `issue_grants` call must
  reproduce them on every run, or the run is refused.

**Risk-only runs.**
- Each run calls the production `OllamaRiskAgent.assess`.
- It is followed by the production step's own checks (`classify_consultation`,
  `evidence_problems`), so each run is recorded as production would have treated it.

**Conditions.**
- `grants` (production) and `no_grants` (diagnostic) are reported separately.
- In this corpus only restricted Business sections (BOP-VENDOR) need a grant. When a frozen input
  has **no grants**, a no_grants run would repeat the grants input exactly. It is then not run: it
  is recorded once in `skipped.jsonl`, with the reason and grant count, and shown in the report's
  "not run" section, outside every rate.

**Integrity.**
- An experiment's `as_of` is fixed when it is created, and scratch databases use a clock pinned to
  that date.
- An experiment refuses to resume in a changed environment: git SHA and dirty paths, prompt
  version, corpus, model digest or settings.
- Runs are appended only when finished. Outages stop the plan and are redone on resume.
- Only an experiment on a clean tree can be a baseline (a NOT A BASELINE banner otherwise).
- The run path never imports or opens a reference: an AST test, a path refusal, and an
  audit-hook test over a whole experiment.

**Cold starts.**
- The runner never stops, loads or restarts a model.
- A `--model-state cold` run proceeds only while Ollama reports the model unloaded.
- Unloading the model is a deliberate manual step, outside the runner.

**Scoring.** `score` writes `scores.jsonl`, `report.json` and `report.md`. It refuses, with exit
status 2 and nothing scored:
- when the knowledge base changed since the experiment ran;
- when the document versions in force on a run's date differ from a reference's
  `policy_versions` (for example RCS-IDV 2027.1, which allows biometrics, from 1 January 2027);
- when a run's date is unknown.

A different date with identical versions in force is accepted.

## 6. Dev and held-out cases

The manifest (`data/evaluation/manifest.json`, version 3) versions the two splits separately:

| Split | Proposals | Use |
|---|---|---|
| dev | PRP-0001 to PRP-0004 | diagnosis, and designing any later agent change |
| held-out | PRP-0005 to PRP-0007 (**not published**) | frozen on 2026-11-14, before any model run on them and before any agent change; kept private |

Held-out runs are collected only as part of a full experiment. Their individual
assessments, scores and error analyses are never used to tune prompts, choose fixes or select
examples. Held-out cases are scored only with `--include-held-out`, and every such use is
appended to `held_out_access.log`. Reports never pool the splits.

## 7. Reproducing the baseline (design as run on 2026-11-13)

In this public repository only the four dev proposals are available, so a reproduction covers
the dev split only. Steps that mention seven proposals or held-out runs describe the original,
private experiment.

**The baseline's run records are not published.** Its frozen inputs, transcripts, per-run
scores and reports are not in this repository, so its published figures cannot be checked
against them here. A new run on the dev split produces new results: model outputs vary between
runs (section 8).

1. Start from a clean tree at the evaluation commit, with no uncommitted change under `src/` or
   `data/`.
2. **Freeze** all seven proposals in a new experiment with `--as-of 2026-11-13`: 7 Business-step runs.
3. **Risk-only, grants:** 7 proposals × 5 repeats = **35 runs**, interleaved.
4. **Risk-only, no_grants:** 5 repeats only for the proposals whose frozen input has at least one
   grant (0 to 35 runs, known after the freeze). The others are recorded as not applicable.
5. **End to end:** 2 dev proposals × 3 repeats = **6 runs**, each on a fresh scratch database,
   stopping at the first human checkpoint.
6. **Cold starts:** none, unless the model has been unloaded deliberately beforehand
   (section 5).
7. **Score dev** for diagnosis. Collect held-out runs, but score them only as described in section 6.

The runner records the environment, so a later re-run on the same commit, corpus, prompt
version, model digest and settings is comparable. Exact outputs are not reproducible: see
section 8.

## 8. Reading the numbers, and known limitations

- **Repeated runs of one frozen input are correlated.** A Wilson interval over them describes that
  proposal under repetition, not a population of proposals. Across proposals the report lists
  each proposal rather than pooling runs.
- **Layer-4 decisions are inferred by the rubric, never made by people.** Recorded human decisions
  (read-only, from a workflow database) are a separate, anecdotal section.
- **Observed reliability limitation:** in the pilot, identical frozen inputs produced different
  drafts and conclusions at temperature 0 with a fixed seed. That was observed in three runs on
  one proposal; it is not an established failure rate.
- **The references are drafts** and the benchmark is not blind (section 2). Seven proposals is a
  small benchmark, and its own coverage gaps are recorded in section 4.
- **The corpus hash and the two proposals in `data/proposals/` are hashed as bytes**, like the
  benchmark files. `.gitattributes` pins them to LF as well. A copy whose line endings were
  converted to CRLF by other means would make scoring refuse (it fails closed); it would not
  score silently.
