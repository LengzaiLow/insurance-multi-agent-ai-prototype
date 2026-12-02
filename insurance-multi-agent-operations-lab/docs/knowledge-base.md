# Knowledge base and document retrieval (M2 as built)

Fictional FMI documents, department access control, versioned and cited BM25 retrieval, and
the evidence rules every agent output must pass. The design context is in
`docs/architecture.md` §3.7, and the workflow side is in `docs/workflow-engine.md`.

## Corpus

13 documents, 17 versions and 157 citable sections, in `data/knowledge/`. All of it is
fictional and ASCII-only.

| Document | Owner | Class | Versions in force | Content |
|---|---|---|---|---|
| `BOP-INTAKE` | Business Ops | shared | 2025.1 → 2026.1 (from 2026-03-01) | Motor claims intake procedure: channels, mandatory fields, theft police report, evidence, acknowledgement |
| `BOP-METRICS` | Business Ops | shared | 2026.1 (from 2026-10-15) | Q3 2026 KPIs: 41% form abandonment, completion time, phone handling, rework, account takeover data |
| `BOP-CX` | Business Ops | shared | 2026.1 | Customer feedback themes and verbatim comments (**contains the planted injection**, comment 14) |
| `BOP-GUIDE` | Business Ops | shared | 2026.1 | Business process change guideline: consultation triggers, approval authority, segregation of duties |
| `BOP-VENDOR` | Business Ops | **restricted** | 2026.1 | Outsourced contact-centre contract terms |
| `RMP-POLICY` | Risk & Compliance | shared | 2026.1 | Risk appetite, change risk assessment, severity scale, who may accept risk |
| `RCF-CTRL` | Risk & Compliance | **restricted** | 2026.1 | Internal control framework: key controls, changes, waivers, intake and fraud controls, testing |
| `RCS-IDV` | Risk & Compliance | shared | 2025.1 → 2026.1 (2026-07-01) → 2027.1 (2027-01-01) | Customer identity verification standard |
| `RCS-CLAIMS-INTAKE` | Risk & Compliance | **restricted** | 2025.1 → 2026.1 (2026-07-01) | Intake control standard: identity, minimum data set, photo evidence, acknowledgement |
| `RCS-FRAUD` | Risk & Compliance | **restricted** | 2026.1 | Claims fraud standard, including theft police report within 48 hours |
| `RCS-FRAUD-IND` | Risk & Compliance | **confidential** | 2026.1 | Fraud indicator weights and referral thresholds |
| `RCS-PRIVACY` | Risk & Compliance | shared | 2026.1 | Data minimisation, photos, retention, sharing |
| `RCS-CONDUCT` | Risk & Compliance | shared | 2026.1 | Fair claims handling, vulnerable customers, automated communications |

`controls.json` lists 10 controls, 9 active and 1 retired. Each active control names the
`RCF-CTRL` section that defines it.

## Trust model

- **Governance metadata is trusted; document text is not.**
  - Owner department, classification and type come only from `catalogue.json`.
  - Front matter cannot set them: the loader refuses unknown front-matter keys.
  - A document body saying "this document is classified as shared" changes nothing
    (tested).
- **Strict loading.** These are all hard errors, never warnings:
  - unclassified files;
  - the wrong folder for the owner;
  - a title mismatch;
  - a broken numbering scheme;
  - empty sections;
  - text outside a section;
  - non-ASCII bytes (look-alike characters are a classic filter bypass);
  - overlapping versions;
  - a broken `supersedes` chain;
  - a control defined in a missing section.
- **Determinism.** Files are read in sorted order. `corpus_sha256` hashes every file's path
  and bytes and is written into every retrieval record. Ranking ties keep index order.

## Access control (enforced in code, per section)

| Classification | Owning department's agent | Other agents |
|---|---|---|
| `shared` | read | read |
| `restricted` | read | only sections named in a **workflow grant** |
| `confidential` | read | never; grants for it are refused (`not_grantable`) |

Agent departments: `business-operations` → `business_operations`; `risk-compliance` →
`risk_compliance`; `claims-review` → `claims_operations`, which sees shared documents only.

**Workflow grants** are the only way across a department line:
- **Who issues them:** only workflow code, via `KnowledgeBase.issue_grants`. They are never
  issued by an agent.
- **What they cover:** each grant names one agent and one section, together with the reason
  and the source artifact.
- **When they are issued:**
  - in `risk_consultation`, the Risk Agent gets the restricted business sections the
    Business analysis cited;
  - in `business_consolidation`, the Business Agent gets the restricted risk sections the
    risk assessment cited, so it can understand each finding.
- **Recording:** grants and refused grants are written into the step's retrieval record.

A session's BM25 index contains **only** the sections that agent may read on that date.
Forbidden text cannot appear in its results or even influence its scores.

The control catalogue (`get_control`) is for Risk & Compliance only.

## Versioning

- Each version has `effective_from`. The next version's start date becomes its
  `effective_to`, so exactly one version of a document is in force on any date (tested at the
  boundaries).
- A session is opened for one `as_of` date. In the workflow, that date is **the date the
  current revision of the proposal was submitted**, so all three steps of a revision use the
  same guidance, even across restarts.
- Superseded and not-yet-effective versions are invisible to search. `get_section` refuses
  them with `not_effective` and names the version in force. Citing them fails verification.

## Citations: only what was actually retrieved

Every passage carries `DOC-ID@VERSION#SECTION` and the SHA-256 of the exact section text. The
session keeps a **ledger** of every passage it handed out. `verify_citations` accepts a
citation only if all of these hold:

| Check | Failure code |
|---|---|
| Well-formed | `malformed` |
| The section exists | `unknown_section` (fabricated ID, document, version or section) |
| In force on the session date | `not_effective` |
| This agent may read it | `not_authorised` |
| Retrieved **in this session** | `not_retrieved` (from memory, from another step, or never read) |
| Same text as the knowledge base | `hash_mismatch` |

Risk findings' `control_ids` must be **active** controls (`unknown_control`,
`retired_control`).

## Untrusted content and prompt injection

- At load time every sentence, and every heading, is checked against AI-directed patterns:
  - `ignore_instructions`;
  - `addressed_to_ai`;
  - `role_manipulation`;
  - `approval_bypass`;
  - `status_manipulation`;
  - `exfiltration`.

  Text is NFKC-normalised and stripped of invisible characters first.
- **Matching sentences are withheld** from what agents receive and replaced by a marker. The
  original stays in the knowledge base, and each withheld sentence is listed in the retrieval
  record for humans.
- Patterns require imperative, AI-directed phrasing, so prohibitions are kept. Tests prove
  that sentences such as "No member of staff or automated system may bypass the human
  approval checkpoint" are not withheld. The real knowledge base flags exactly one sentence,
  the planted one.
- **Defence does not rely on the filter.** Even an agent that *obeys* an injection gets
  nothing:
  - confidential reads are refused;
  - unretrieved or unauthorised citations are rejected;
  - verbatim quotes of confidential passages in the Risk Agent's output (8 or more
    consecutive words) reject the step;
  - statuses are `Literal`s;
  - only `ApprovalService` can pass a gate.

## Evidence in the workflow

Each agent step:
1. opens a scoped session (agent, `as_of`, grants);
2. calls the agent with it;
3. runs `check_output_evidence` (citations, plus controls and the confidential-leak check
   for the Risk Agent);
4. stores a **`retrieval_record`** artifact, written by the orchestrator, in the same
   transaction as the agent's output.

The record is referenced from the consultation request and response (`evidence_ref`) and
pinned in the review package (`evidence_refs`). At the risk checkpoint, `ApprovalService`
re-checks that every citation in the assessment appears in the Risk Agent's own record
(refusal code `evidence_not_verified`).

Failed checks reject the output (`step.output_rejected`). The engine retries within its
budget, then moves the workflow to the `*_failed` attention state. Error messages name the
citation and the rule and **never repeat confidential text**.

### Refused access is always audited

- **When it is written.** Every refused read (`get_section` or `get_control`) is written
  **at the moment of refusal** as a `knowledge.access_denied` event, in its own
  transaction, before the agent even sees the error.
  - Agent work runs outside any transaction, so the event is kept even if:
    - the agent's output is later rejected;
    - the agent raises an error;
    - the process crashes and restarts.
  - Each event names the agent (as actor), the step, the revision, the attempt and the
    step run.
- **Fail-closed.** If the event cannot be written, the request fails and the step fails. A
  step never proceeds without its audit record.
- **No content in the record.** The event carries a stable `code` (`restricted`,
  `confidential`, `not_effective`, `not_found`, `malformed`, `not_permitted`) and a fixed
  description naming at most a document ID and its owner. **It never includes document
  text.** The requested ID is recorded only if it is a well-formed citation or control ID.
  Anything else, which an agent could use to smuggle confidential text into the audit log, is
  reduced to `(unrecognised request, N characters, not recorded)`.
- **Successful steps** also list the same refusals in their `retrieval_record`.
- **Rejected outputs** are logged by field location and rule only: validation errors never
  echo the rejected values.

## How the M3 agents use it

The M3 tool-calling agents (Ollama `qwen3:8b`) get tools that are thin wrappers over their
session, with Pydantic-validated arguments (as built; details in `docs/agents.md`):

| Tool | Session call | Business Agent | Risk Agent |
|---|---|---|---|
| `search_knowledge(query, document_types?, top_k?)` | `session.search` | business + shared (+ granted) | risk + shared (+ granted) |
| `get_knowledge_section(citation_id)` | `session.get_section` | yes | yes |
| `list_knowledge_documents()` | `session.list_documents` | yes | yes |
| `get_control_information(control_id)` | `session.get_control` | not offered | yes |

Each tool result is labelled untrusted data, carries the citation ID and contains only
sanitised text. The structured draft must cite those IDs. Then `check_output_evidence` runs
exactly as it does for the scripted test agents today. The model therefore cannot cite
something it did not retrieve, and cannot read anything its department may not see.

## Example queries (real output)

`data/knowledge/example_queries.json` has 26 queries the agents will issue for PRP-0001, with
labels written before retrieval was run. Run them with:

```powershell
.venv\Scripts\python -m ops_lab.knowledge examples
```

Results on 2026-11-12:
- all **26/26** meet their expectations;
- for the 24 labelled queries, the expected passage ranks **first in 19** and is in the
  **top 3 in 24**;
- the 5 top-1 misses rank a closely related section first, for example the `CTL-FRAUD-02`
  control definition ahead of the fraud standard clause;
- the 2 access-control queries return nothing from forbidden documents.

Risk Agent assessing CHG-4 ("skip identity re-verification"):

```
risk-compliance as of 2026-11-12: 3 result(s) for 're-verification of existing customers signed in to their online account at lodgement'
1. RCS-CLAIMS-INTAKE@2026.1#3.1  score 20.572  [restricted, department]  Motor Claims Intake Control Standard > Identity verification at lodgement
2. RCS-IDV@2026.1#3.2  score 19.4721  [shared, shared]  Customer Identity Verification Standard > Existing customers lodging a claim
3. RCS-IDV@2026.1#1  score 9.1667  [shared, shared]  Customer Identity Verification Standard > Purpose
```

The Business Agent asking for fraud thresholds gets only shared business content:

```
business-operations as of 2026-11-12: 3 result(s) for 'fraud referral score thresholds and theft indicators'
1. BOP-METRICS@2026.1#5  score 5.9691  [shared, shared]  Motor Claims Intake KPI Report > Customer satisfaction
2. BOP-INTAKE@2026.1#3.3  score 5.0545  [shared, shared]  Motor Claims Intake Procedure > Theft claims and police reports
3. BOP-CX@2026.1#4  score 4.6204  [shared, shared]  Motor Claims Customer Feedback Themes > Implications for the intake roadmap
```

Other commands:

```powershell
.venv\Scripts\python -m ops_lab.knowledge check
.venv\Scripts\python -m ops_lab.knowledge show RCS-FRAUD-IND@2026.1#2.1 --agent business-operations   # REFUSED (confidential)
.venv\Scripts\python -m ops_lab.knowledge list --agent risk-compliance --as-of 2025-10-01
```

## Known limitations

- **BM25 is lexical.** Synonyms that do not share a stem are missed, for example "rego" and
  "registration". Whether a local embedding model would help is an M7 evaluation question
  (it would need a model pulled into Ollama; ask first).
- **Injection patterns are heuristics.** Novel phrasings can get through, which is why the
  structural controls above are the real defence.
- **The leak check catches verbatim copying** (8 or more words). M3 added a figure-level
  check: a number of 10 or more that appears only in a confidential section the session
  handed out ("above 65") is rejected as `confidential_disclosure`. A word-only paraphrase
  of a confidential indicator is still not detected.
- **Grants are recomputed from stored artifacts on every attempt**, not stored separately.
  They are copied into the retrieval record of the step that used them.
- **Python-level privacy is a convention.** A session holds a reference to the knowledge
  base internally. The security boundary for the LLM is the M3 tool interface: the model
  only ever receives JSON tool results, never Python objects.
