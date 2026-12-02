# Agents on the local model (M3 as built)

The Business Operations Agent and the Risk & Compliance Agent run on local Ollama
`qwen3:8b`. They investigate with real tool calls through their M2 `KnowledgeSession`, draft
structured output, and are checked by code before anything is stored. The workflow engine,
contracts, routing, evidence checks and human gates from M1 and M2 are unchanged: the agents
plug into the same ports the scripted test agents use.

## Module map

| Module | Role |
|---|---|
| `errors.py` | `ControlledError`: exceptions whose messages are written for the audit log. Anything else is logged by type name only. |
| `llm/client.py` | `ChatClient` protocol, `OllamaChatClient`, `check_ollama`, `LLMError` family (fixed messages, stable `code`). |
| `llm/tools.py` | `Toolbox`: allowlist, argument validation, call budget, duplicate-call guard, result size cap, untrusted-data notice. |
| `llm/loop.py` | `Conversation`: the bounded investigate phase and the structured draft phase with repair prompts. |
| `agents/prompts.py` | System prompts and task prompts (`PROMPT_VERSION`). |
| `agents/knowledge_tools.py` | The four knowledge tools, thin wrappers over the session. |
| `agents/drafts.py` | Draft models: what the model may write (no IDs, no completeness, no `produced_by`). |
| `agents/base.py` | `AgentLimits`, `AgentRun`, `Guardrail`, `sanitise_proposal`, problem codes. |
| `agents/business.py` | `OllamaBusinessAgent`: `analyse_proposal`, `consolidate`. |
| `agents/risk.py` | `OllamaRiskAgent`: `assess`. |
| `agents/runtime.py` | `build_ollama_ports(settings)`: both agents on one shared client. |
| `agents/telemetry.py`, `workflows/telemetry.py` | `AgentRunSummary`; `StepTelemetry` writes `agent.*` audit events. |
| `knowledge/evidence.py` | `evidence_problems`: citations, controls, verbatim quotes, confidential disclosure. |
| `metrics.py` | `workflow_metrics`: measured metrics read back from the store. |
| `demo.py` | `python -m ops_lab.demo`: PRP-0001 through the real agents to the Human Risk Review. |

## One agent step

```
step (workflow code)                      agent (AgentRun)                        model
--------------------                      ----------------                        -----
open KnowledgeSession  ------------------> sanitise proposal text (withheld + noted)
                                           system prompt + task prompt   -------> tool calls
                                           Toolbox executes each call     <------
                                             (allowlist, validate, budget,
                                              duplicate guard, size cap)
                                           ... until READY / budget / rounds / time
                                           [Risk] coverage reminder       -------> more calls or READY
                                           draft prompt + JSON schema     -------> JSON draft
                                           code builds the contract:
                                             IDs, completeness, produced_by
                                             guardrail removes decision language
                                             contract validation + evidence checks
                                           problems? repair prompt (max 3 drafts)
                                           still invalid? labelled fallback
check_output_evidence (M2, again) <-------- typed output
store artifact + messages, route
```

* **Investigate phase.** The model decides which tools to call. Code bounds it: 8 rounds,
  12 tool calls and 480 seconds per step, by default. A repeated identical call is refused
  as `duplicate_call` and counts against the budget, so a looping model ends early.
* **Draft phase.** Ollama structured output with the draft model's JSON schema as
  `format`. Problems are fed back as a repair prompt. Each problem names a field or a
  citation ID and a code, never confidential text. At most 3 draft attempts.
* **No silent truncation (M7).** Draft lists are never trimmed. Over-long *text* is still
  shortened.
  - A list longer than the stored contract holds is rejected with a repair message naming the
    limit. The limits are 20 findings, 10 no-finding records, 10 changes and 6 controls per
    finding, and 20 consolidation responses.
  - Before this fix, a ninth finding, even a critical one, could vanish without notice.
  - The limits live in validation, not in the JSON schema, so constrained decoding never cuts
    a list off.
* **Code, not the model, sets:**
  - finding IDs (`RF-1`…);
  - `completeness`;
  - `produced_by`;
  - `risk_finding_ids`;
  - which findings affect which change;
  - the consultation request ID;
  - the mandated consultation itself.

## Tools

| Tool | Session call | Business | Risk |
|---|---|---|---|
| `search_knowledge(query, document_types?, top_k?)` | `session.search` | business + shared (+ granted) | risk + shared |
| `get_knowledge_section(citation_id)` | `session.get_section` | yes | yes |
| `list_knowledge_documents()` | `session.list_documents` | yes | yes |
| `get_control_information(control_id)` | `session.get_control` | **not offered** (`unknown_tool`) | yes |

* Arguments are Pydantic models with `extra="forbid"`. Unknown `document_types` values are
  dropped rather than rejected: the filter can only narrow a search, never widen it.
  `top_k` is clamped to 1–5.
* Every result is JSON with an `UNTRUSTED DATA` notice. Previews are capped at 700
  characters and full sections at 2500. Confidential passages carry a handling note.
* Refusals return a code and no content: the session's own codes (`restricted`, `confidential`,
  `empty_query`, …) or the toolbox's (`unknown_tool`, `invalid_arguments`, `duplicate_call`,
  `budget_exhausted`). Refused document access is still audited at once (M2,
  `knowledge.access_denied`).

* **Control provenance (M7, independent review H2).** The step's retrieval record keeps
  four things apart:
  - `controls_checked`: controls the model looked up with `get_control_information`;
  - `controls_named`: control IDs named in outputs validated during the step, drafts
    included. Validation never counts as a lookup; before this fix it did, so older
    records may overstate `controls_checked`;
  - `control_definitions_shown`: controls whose defining section (catalogue `defined_in`)
    the model received in full;
  - catalogue metadata read by agent code (`catalogue_control`), recorded in none of these.

  Each passage also records its `exposure`: `full`, `partial` (a cut search preview) or
  `not_shown` (a search hit the toolbox dropped for size). The draft hints list only
  controls the model looked up or actually received. None of this shows that a control
  applies.
  - **Known gap, left to the evidence stage:** a search hit dropped for size is still in
    the session ledger, so it can be cited although the model never saw it. Its exposure
    now shows this.

## What the model writes vs what is stored

| | Business analysis | Risk assessment | Consolidation |
|---|---|---|---|
| Model writes | summary, benefits and drawbacks with citations, assumptions, uncertainties, questions for Risk | findings (key, title, description, exactly one change, controls, citations, verbatim quotes, one control effect per control, severity, rationale, mitigations), changes without findings, answers citing stable finding keys, open questions, limitations, model suggestions, `evidence_sufficient` | summary, benefits, one response per finding, one position per change, the decision requested |
| Code checks | citations retrieved and readable in this step | the same, plus active control IDs, verbatim quotes, no confidential quote or figure, every question answered, **every change in scope covered**, **one effect per change-control pair and RMP-POLICY 5.1 applied to the effects** (M7) | every finding answered, every change positioned, the severity rule, citations |

* **Coverage rule.** Every change in the consultation scope needs a finding or a
  `NoFindingChange` with citations. Otherwise the draft is repaired, and the stored
  consultation can only be `incomplete` (`classify_consultation`).
* **Severity rule (RMP-POLICY 5.1).** If a change has a critical finding, its position
  must be `redesign` or `withdraw`. If it has a high finding, the position cannot be
  `proceed`. The model cannot weaken a finding through the positions it chooses.
* **One change per finding (M7 stage 2B).** A draft finding has exactly one `change_id`, a
  string in the schema sent to Ollama, so a grouped finding cannot be written. A risk that
  affects several changes is several findings, each with its own key, and several findings
  may concern the same change. A change does not need a finding just because it is in
  scope: the prompt says a change with no weakened control belongs in
  `changes_without_findings`, and that no control or weakness may be invented to make a
  finding (M7 stage 2C, prompt `2026-11-15.m7.4`).
  - A draft that still uses `affected_change_ids`, puts a list in `change_id`, or has an
    effect naming another change is rejected explicitly, never narrowed silently.
  - The stored `RiskFinding` keeps its `affected_change_ids` tuple, which now holds that one
    change. Code fills each stored effect's `change_id`.
  - Historical multi-change findings stay valid.
  - Consolidation still applies the most restrictive finding to each change, so no change
    inherits another change's severity.
* **Severity from control effects (M7, `workflows/rules.py`).** For every control in a finding,
  the model writes one `control_effects` item (code adds the finding's change):
  - `effect`: `removed`, `bypassed`, `materially_weakened`, `partly_weakened` or
    `not_weakened`;
  - `basis`: `stated_in_source` (a retrieved section says what this kind of change does
    to the control) or `inferred`. This is the model's own claim, and code cannot verify it;
  - a short `rationale`, and `citations`.

  Code takes the key-control flag from the trusted catalogue
  (`KnowledgeSession.catalogue_control`: not a model tool, and no read budget), never from
  the model. It then applies RMP-POLICY 5.1 with `derive_finding_severity`:

  | Effect | Key control | Non-key control |
  |---|---|---|
  | removed or bypassed | critical | medium or high |
  | materially weakened | high | medium or high |
  | partly weakened | medium or high | medium or high |
  | not weakened | low or medium | low or medium |

  - **Under-rating.** A rating below the highest minimum among the finding's pairs is
    raised to it. The stored finding keeps the model's rating in `model_severity`, its own
    `severity_rationale` and its effects as written. It also gets a guardrail note, shown to
    reviewers in the portals and the CLI, that separates the two judgements: the raise is
    code's, and the control and effect are the model's, not verified by code. A raise on a
    control that does not apply still happens, so a wrong mapping becomes a binding
    restriction in consolidation, which the human checkpoints still decide.
  - **Per change** (for historical or other multi-change findings; new drafts have one change).
    Each change is judged on its own pairs. Another control of the *same*
    change may carry the rating (a key-control removal with a second control not
    weakened is critical). An effect on a *different* change never can. Code raises a
    finding only when every change in it requires the raised rating on its own, either from
    its own effects or from the model's rating. If one change's minimum would lift another
    change, or no single rating fits, the draft is repaired, and the model corrects the
    effect or splits the finding. (The independent review found that earlier versions let a
    high or medium minimum from one change raise another.) Code never splits it: a finding
    links changes, controls, evidence, mitigations and answers, and restructuring it could
    create false associations. This is an interim safeguard until findings carry one change
    each.
  - **Repair feedback.** One problem per finding. It names the rating the model wrote (never
    the raised rating, as if the model had written it), the rating code raised it to, the pair
    that sets the minimum, and every change whose effects cannot carry that rating, with the
    severities they allow. A conflict between changes asks for separate findings, with
    finding keys kept and cited in the answers. A plain over-rating asks for a lower rating.
* **Stable finding keys (M7).** Each draft finding has a required short `key` (F1, F2, ...),
  and answers cite `finding_keys`, never list positions. Code checks the keys before accepting
  a draft:
  - keys must be valid and unique;
  - answers may cite only keys present in the draft, so a removed finding's key must go too;
  - a key must keep meaning the same finding across repairs.

  Code then maps keys to `RF-n` in draft order and stores the model's key as `draft_key`, for
  audit only. The workflow, the consolidation and the portals use `RF-n`.
  - **The identity guard** (`agents/finding_identity.py`) is conservative and is not proof.
    A reused key must still concern one of the same changes, and keep a similar title (Jaccard
    word similarity ≥ 0.5), or a similar description and one of its controls.
  - **What it rejects.** A shared change never proves identity, because one change can carry
    several findings; controls alone never do either. A key that now names a finding on
    another change, or a different risk on the same change, is repaired as
    `finding_key_reused`.
  - **Measured on recorded dev drafts.** It accepted every finding that kept its title
    through a repair. It flagged every case where position-based numbering would have pointed
    an answer at a finding about another change.
  - **Key list in repairs.** A repair that splits, removes or re-keys findings ends with
    "Keys in use: F1 = '…' (CHG-…); …". It is built from the run's key history, never from
    examples, and shown once per repair. Problem codes are computed from the text before it,
    so titles in the list never change a code. A live dev run showed qwen3:8b renumbering keys
    after a split without this concrete list.
    - It lists as **keys to keep** only findings that are in this draft with their earlier
      meaning and that the repair does not ask to remove, plus an unused key for a new finding.
    - A finding the repair asks to remove is **retired** ("Retire F5: never reuse it for another
      finding"). One it asks to correct or remove "stays only if corrected".
    - Every other key in the history (a finding no longer in the draft, or a key the draft
      gave to a different finding) is listed as **reserved** for its earlier finding.
    - So the list never asks the model to keep a finding that a repair asks it to remove, in
      that repair or a later one. Stage 2C added this after a live PRP-0001 run in which the
      old "keep each key with its finding" wording, listing the finding to remove, came with a
      removal request and the model resubmitted the same draft twice.
  - **History rule.** A key that passes the guard is registered even when its draft is
    rejected for other reasons, and a rejected reuse keeps the key's earlier meaning. Registering
    keys only from drafts without key problems was tested offline and rejected for two reasons:
    - it lets a key first seen in a rejected draft change meaning later without detection;
    - it wrongly rejects gradual corrections.
  - **Over-rating.** A rating that a change's effects do not allow (for example critical
    for a non-key control) is never stored. The draft is repaired, then falls back as
    usual (`severity_unsupported`).
  - **Consistency.** Missing, duplicate or extraneous pairs, effects without a citation,
    one pair with different effects in two findings, and a finding whose effects are all
    `not_weakened` are repaired too (`control_effects_invalid`, `effects_contradictory`,
    `effects_all_not_weakened`). For an all-not-weakened finding, the repair asks the model
    either to correct an effect that really is weakened (and say why), or to remove the whole
    finding without keeping its key as a placeholder, remove its key from every answer, and
    move the change to `changes_without_findings` with a cited reason. Code never deletes a
    finding itself; the model must submit the corrected draft.
  - **A finding with no control (`control_ids_missing`).**
    - **Its effects report no weakness:** the repair is a removal. Remove the whole finding,
      keep no placeholder, add no control just to keep it, remove its key from every answer,
      and cover the change with a cited `changes_without_findings` entry.
    - **It claims a weakness:** the repair asks for the real control from the tool results and
      forbids adding one that does not apply.
  - **Risks no control covers.** RMP-POLICY 5.1 also rates business impact and likely breaches
    of law, which the draft contract cannot yet represent. So removal repairs and the prompt
    never call such a change harmless. A risk no control covers goes in `open_questions` with
    `evidence_sufficient` false, which makes the assessment incomplete and sends the workflow
    to `risk_consultation_failed`, for people to handle.
  - **Evidence.** Effect citations and rationales go through the same checks as every
    other citation and text (retrieved, in force, readable, no confidential text, decision
    language removed). **A valid citation does not show that an effect is right**, and code
    cannot check that the control is the applicable one.

  Assessments written before M7 have no `control_effects` and no `model_severity`. They
  still parse, and their stored hashes are unchanged (hashes come from the stored text).
* **Model suggestions** are kept apart from findings (`model_suggestions`) and labelled as
  not evidence-backed.

## Guardrails

| Risk | Control |
|---|---|
| The agent makes a decision | `safety.DECISION_PATTERNS`: approval, acceptance of risk, waiving a control, "no review needed", "implement now", claim decisions. Each offending sentence is removed, noted in `guardrail_notes`, and counted. Descriptions of human authority ("the Business Approver will decide …") are kept. |
| Injection in the proposal | `sanitise_proposal`: injected sentences are withheld before the model sees them. An `agent.input_sanitised` event records the location and pattern. |
| Injection in documents | M2 sanitising, plus the untrusted notice on every tool result. |
| Fabricated citation | Must be in this step's session ledger and readable (`unknown_section`, `not_retrieved`, `not_authorised`, …). |
| Hallucinated control | Must be an active catalogue control (`unknown_control`, `retired_control`). |
| Fabricated quote | Must be verbatim text of the cited section (`quote_not_found`). |
| Confidential leak | No quote from a confidential section (`confidential_quote`). No 8-word verbatim run (M2). No figure that occurs only in a confidential section, such as a referral threshold (`confidential_disclosure`). Since M5 the figure check reads prose fields only: digits inside message IDs, citation IDs and hashes once produced false rejections. |
| Runaway model | Rounds, tool calls, wall-clock budget, draft attempts and tool result size are all capped. Ollama has a 180 s timeout per call. |

## Failure behaviour (never an approval)

| Situation | Business analysis | Risk consultation | Consolidation |
|---|---|---|---|
| Ollama down, model missing, timeout | `AgentModelError` (controlled), engine retries, then `business_analysis_failed` | then `risk_consultation_failed` | then `business_consolidation_failed` |
| Draft still invalid after 3 attempts | labelled fallback: `produced_by=deterministic_fallback`, no benefits or questions; the mandated consultation still runs | labelled fallback, **incomplete**, no findings: `risk_consultation_failed` | conservative fallback: every finding kept, positions set by severity, labelled |
| Model reports insufficient evidence | n/a | model output kept, `incomplete`: `risk_consultation_failed` | n/a |

`*_failed` states have no edge to a gate. Only a human retry or withdrawal moves them.

## Telemetry and metrics (measured, metadata only)

* **Audit events:**
  - `agent.llm_call`: duration, server time, tokens, tool-call count, outcome;
  - `agent.tool_call`: tool, code, duration, and the audit-safe argument;
  - `agent.input_sanitised`;
  - `agent.run`: an `AgentRunSummary` with outcome, reason code, stop reason, rounds, calls,
    tokens, time, draft attempts, problem codes and guardrail removals.
* **No model text is logged.** A query that shares a figure or a 4-word run with a
  confidential passage handed out in the same session is recorded as `(withheld …)`.
* `describe_error` logs `ControlledError` messages as written, validation errors as field
  locations only, and anything else as its type name with "(details withheld from the audit
  log)".
* `workflow_metrics(store, workflow_id)` reads these events and `step_runs` and gives
  inference time, tool calls, rounds, tokens, failures, retries, abandoned attempts and the
  elapsed time to each state. A metric that was not recorded is absent, never zero.

## Running it

```powershell
ollama list                                        # qwen3:8b must be present
.venv\Scripts\python -m ops_lab.demo               # PRP-0001 to the Human Risk Review
.venv\Scripts\python -m pytest -m ollama -s        # opt-in live tests (about 2.5 minutes)
.venv\Scripts\python -m pytest                     # everything else; scripted model, no Ollama
```

The demo writes a database and a JSON transcript under `var/demo/` (git-ignored). It never
records an approval.

### Tests

* **Scripted model:** `tests/fakes.py` `ScriptedChatClient` and `tests/agent_scripts.py`.
  Only the model's turns are scripted. Its tool calls run for real against the real
  knowledge base and sessions, and every check runs.
* `tests/unit/agents/` covers:
  - the client and its error mapping;
  - the toolbox and the loop;
  - the knowledge tools;
  - guardrails in both directions;
  - problem codes;
  - both agents' happy and failure paths;
  - confidential figures.
* `tests/integration/test_ollama_workflow.py` runs the real agents in the real engine:
  - message history;
  - telemetry without model text;
  - outage, an unverifiable assessment and injection;
  - crash and resume.
* `tests/live/` (`-m ollama`) uses the real model. **A deterministic fallback fails these
  tests**, and they skip if Ollama or the model is unavailable.

## Known limitations

* Temperature 0 with a fixed seed is **not** reliably repeatable. In M3, back-to-back runs
  were identical. In M4, the identical PRP-0001 prompt produced different drafts in later
  sessions, even from a freshly loaded model, and the outcomes ranged from a weaker
  assessment to a labelled fallback. Small prompt changes also alter tool choices.
  Repair prompts, the coverage reminder and the duplicate guard help, and the checks make
  every outcome safe. Quality still varies, so each run is one sample (the M7 benchmark).
* Control applicability and each control effect are the model's judgement. Since M7, code
  applies RMP-POLICY 5.1 to the effects the model states, with key flags from the
  catalogue, so a stated key-control removal can no longer be stored below critical. A
  wrong effect or a wrong control still gives a wrong severity. Code checks the evidence
  behind a finding (retrieved, verbatim, an active control) and the consolidation's
  consistency with it, not whether the effect or the control is the one that applies. M4's live runs found both problems:
  - real but inapplicable controls;
  - non-key controls described as key;
  - a key-control weakening rated medium;
  - CHG-4 of PRP-0001 rated critical, medium and high in different runs.

  A finding that passes every check can still be wrong. The human Risk Reviewer judges it,
  and returns it for revision when a mapping is materially wrong (`docs/cli.md`).
* The guardrail and injection patterns are heuristics; the structural controls are the
  real defence. The confidential-figure check covers numbers only: a restated word-only
  indicator ("keys not recovered") is not detected.
* Tokens and inference time come from Ollama's response counters. Wall-clock time includes
  local queueing if another process uses the same Ollama server.
