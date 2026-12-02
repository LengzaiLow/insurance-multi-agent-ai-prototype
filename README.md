# Insurance Multi-Agent AI Prototype

Three AI agents run on a local language model and prepare insurance work for people to decide.

- A **Claims Review Agent** drafts preliminary claim reviews.
- A **Business Operations Agent** and a **Risk & Compliance Agent** assess business change
  proposals together, inside a code-controlled workflow with two human approval checkpoints.

> **Independent portfolio project, fictional data.**
>
> - This is an independent educational and portfolio project using fictional insurance data. It
>   is not affiliated with, endorsed by, or based on confidential material from any insurer,
>   employer or other organisation.
> - Every customer, claim, policy, staff member, control and figure is synthetic. "FMI" is a
>   fictional insurer.
> - The prototype makes no real insurance decisions and is not production software.

[Problem](#the-problem) · [Agents](#the-three-agents) · [Architecture](#architecture) ·
[Demonstration](#demonstration) · [Features](#main-technical-features) ·
[Results](#verified-results) · [Quick start](#quick-start) ·
[Responsible AI](#responsible-ai-and-limitations) · [Documentation](#documentation)

## The problem

Insurance staff spend much of their time *preparing* decisions:

- checking that a claim is complete;
- finding the policy wording that applies;
- checking whether a proposed process change weakens an internal control.

This project explores whether tool-using AI agents on a small, locally hosted model can do that
preparation well enough to help, while every decision stays with an accountable person. It also
measures honestly where they fall short.

## The three agents

The project has two **separate** workflows, which share one local model (Ollama, `qwen3:8b`).

| Agent | Workflow | What it prepares | Who decides |
|---|---|---|---|
| **Claims Review Agent** | Independent | A preliminary review of one fictional motor claim: missing or invalid information (found by deterministic rules), cited policy wording, and follow-up questions | A claims officer |
| **Business Operations Agent** | Collaborative | An analysis of a business change proposal, questions for the Risk department, then a recommendation that carries every risk finding forward | A Risk Officer, then a Business Approver |
| **Risk & Compliance Agent** | Collaborative | A mandatory assessment of the proposal: for each change, the internal controls affected, with cited evidence and a severity | (as above) |

The agents never call each other and cannot approve anything. In the collaborative workflow,
code routes typed messages between the two agents and stops at the human checkpoints.

## Architecture

```mermaid
flowchart LR
    subgraph claims["Claims Review: independent"]
        officer(["Claims officer"]) --> capp["Claims app / CLI"]
        capp --> cagent["Claims Review Agent"]
        cagent --> ctools["Read-only tools: claim record,<br/>completeness rules, policy search"]
        cagent --> creport["Report fixed to<br/>Human Review Required"]
        creport --> officer
    end

    subgraph proposals["Business change proposals: collaborative"]
        bm(["Business Manager"]) --> portals["Business and Risk portals / CLI"]
        portals --> engine["Workflow engine"]
        engine --> bagent["Business Operations Agent"]
        engine -->|"mandatory consultation"| ragent["Risk & Compliance Agent"]
        bagent --> kb["Fictional knowledge base<br/>access-controlled search"]
        ragent --> kb
        engine --> gate1{{"Risk Officer review"}}
        gate1 --> gate2{{"Business Approver decision"}}
        engine --> store[("SQLite with a<br/>hash-chained audit log")]
    end

    llm["Ollama, qwen3:8b<br/>on the local machine"]
    cagent --> llm
    bagent --> llm
    ragent --> llm

    h3d["Optional 3D operations view<br/>(Hermes3D fork), read-only"]
    h3d -.->|"reads"| store
    h3d -.->|"forwards claims chat"| cagent
```

The full design is in [docs/architecture.md](docs/architecture.md): every component, the
workflow state machine and where each rule is enforced.

## Demonstration

- **Video walkthrough:** <https://youtu.be/Ndlqt6PFoUc>
- **Screenshots of the claims review app.** They show the interface as it was before a later
  visual refresh; the behaviour shown is unchanged.

| A claim with a planted prompt injection, withheld from the model | Safety flags and the tool calls the model chose |
|---|---|
| ![Claim view showing a withheld prompt injection](ai-insurance-claims-assistant-prototype/docs/images/01_claim_view.png) | ![Safety flags and the agent's tool-call trace](ai-insurance-claims-assistant-prototype/docs/images/05_safety_flags.png) |

## Main technical features

- **Genuine local tool calling.** Agents choose their own read-only tools, inside bounded
  loops: rounds, call budgets, a duplicate-call guard and time limits. They draft structured
  JSON, with repair prompts and labelled fallbacks.
- **Deterministic where possible.** Code computes missing fields, dates, retrieved sources,
  finding IDs, coverage of every proposed change, and the minimum severity required by the
  fictional risk policy. The model never decides these.
- **Evidence validation.** A citation must have been retrieved by that agent, in that step,
  from a section it may read and that is in force. Quotes must be verbatim. Control IDs must
  exist. Confidential text and figures must not leave the Risk department.
- **Human approval enforced in code and in the database.** A decision needs a human from the
  staff directory with the right role and a written rationale. Segregation of duties applies,
  and the SHA-256 of the exact package reviewed must match. The database repeats the key rules
  as triggers.
- **A persistent, resumable workflow engine.** It is an explicit SQLite state machine that
  survives restarts, with immutable records and a tamper-evident, hash-chained audit log.
- **Access-controlled retrieval.** A versioned, fictional knowledge base with
  department-level classification and cited BM25 search.
- **Untrusted input stays data.** Prompt injections in claims, proposals and documents are
  withheld from the model and shown to the reviewer. Decision language is removed from drafts.
  Displayed text is escaped.
- **Three interfaces on one application layer:** CLIs, four local Streamlit apps, and a
  read-only HTTP gateway that lets a 3D office show the agents' recorded activity.
- **A measured evaluation.** A claims benchmark, a Risk Agent benchmark with a deterministic
  scorer, and reports that never mix software checks with judgement quality.

## Verified results

Software tests and AI accuracy are reported separately. **Passing tests do not show that the
AI is accurate.** Details are in [docs/evaluation.md](docs/evaluation.md).

**Automated tests.** These use scripted model turns, so they verify the software's rules, not
the model's judgement. Results are from a fresh clone of this repository on Windows 11 with
Python 3.15.0, on 2026-11-27.

| Suite | Result |
|---|---|
| Claims assistant | 397 passed (2 live-model tests deselected by default) |
| Claims adapter | 111 passed, including 74 HTTP security regression tests |
| Operations lab | 1,195 passed (5 live-model tests deselected by default) |
| Hermes3D fork at the pinned public commit: the 6 test files of this project's integration | 55 passed; TypeScript typecheck clean. This is not the whole Hermes3D suite: see [evaluation](docs/evaluation.md#1-software-checks) |

**Claims Review Agent** (16 synthetic claims, 2026-11-11):
- 16 of 16 structured drafts were valid at the first attempt.
- 70 of 73 model citations referred to clauses actually retrieved; the guardrails removed the
  other 3.
- The model **alone** was poor at spotting missing information (precision 0.21, recall 0.72),
  which is why deterministic rules do that job.

**Risk & Compliance Agent** (baseline, 4 development proposals, draft reference answers):
- **19 of 20 assessments were materially wrong**, through missed or inapplicable controls or
  under-rated severities.
- **Every one of them passed all of the production evidence checks.**
- Later changes to the agent were checked only with single runs, which still showed errors,
  and have **not** been re-evaluated on the benchmark.

This is why a human Risk Officer reviews every assessment.

## Quick start

You need Git, **Python 3.11+**, and [Ollama](https://ollama.com/download) with `qwen3:8b`
(about 5.2 GB). The project was tested only on **Windows 11 with Python 3.15.0**: see
[tested environments](docs/installation.md#tested-environments). Each project has its own
virtual environment. On macOS or Linux, use `.venv/bin/` instead (untested).

```powershell
git clone https://github.com/LengzaiLow/insurance-multi-agent-ai-prototype.git
cd insurance-multi-agent-ai-prototype
ollama pull qwen3:8b

# Claims Review Agent: install, test, open the app on http://localhost:8501
cd ai-insurance-claims-assistant-prototype
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
.venv\Scripts\streamlit run app\streamlit_app.py
cd ..

# Business Operations and Risk & Compliance agents: install, test, open the two portals
cd insurance-multi-agent-operations-lab
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
.venv\Scripts\python -m ops_lab.portals both   # http://localhost:8510 and :8511
```

The tests need neither Ollama nor network access. [docs/installation.md](docs/installation.md)
covers the rest:

- the claims adapter;
- configuration;
- a step-by-step synthetic demonstration with simulated staff identities;
- the optional 3D office (Hermes3D, pinned to a public commit);
- troubleshooting.

## Responsible AI and limitations

- **People decide.** No agent can approve, pay, reject, waive a control or change workflow
  state. Statuses are fixed to "Human Review Required" or "Pending Human Decision".
- **The model can be wrong in convincing ways.** It can cite real evidence for the wrong
  control or severity, as the baseline shows. Guardrails catch fabricated citations, quotes and
  decision language, not wrong judgement.
- **Small, synthetic, self-authored data.** Benchmark references are drafts reviewed by the
  author, not by insurance or compliance professionals. Results do not transfer to real claims,
  policies or controls.
- **Not reliably repeatable.** Outputs vary between sessions, even at temperature 0 with a
  fixed seed.
- **Not production software.** Identity is simulated: a staff selector, not a login. There is
  no authentication, and the services must stay on localhost.

More: [docs/limitations.md](docs/limitations.md) and
[docs/security-and-governance.md](docs/security-and-governance.md).

## Development methodology

This project was developed using an AI-assisted software engineering workflow with Claude Code, which generated substantial portions of the implementation, automated tests, documentation and synthetic datasets.

My responsibilities included defining the project requirements, directing architectural and design decisions, establishing safety constraints, coordinating implementation, reviewing and testing outputs, evaluating agent reliability, and managing the release process.

Independent AI-assisted code reviews and security audits were conducted throughout development to identify weaknesses and improve system reliability.

The project explores not only the use of agentic AI in insurance workflows, but also the responsible use of AI-assisted software engineering.

## Documentation

This repository is a curated snapshot of the project. Its development history is not published.

| Topic | Where |
|---|---|
| Architecture, workflows, components | [docs/architecture.md](docs/architecture.md) |
| Installation, demonstration, tests, troubleshooting | [docs/installation.md](docs/installation.md) |
| Evaluation method and results | [docs/evaluation.md](docs/evaluation.md) |
| Human oversight, security and governance | [docs/security-and-governance.md](docs/security-and-governance.md) |
| Limitations and tested environments | [docs/limitations.md](docs/limitations.md) |
| Data and asset provenance | [docs/data-and-assets.md](docs/data-and-assets.md) |
| Declared and exact tested dependency versions | [docs/tested-dependencies.md](docs/tested-dependencies.md) |
| Licensing and copyright | [LICENSE.md](LICENSE.md) |
| Each project in depth | [claims assistant](ai-insurance-claims-assistant-prototype/README.md) · [claims adapter](hermes3d-claims-adapter/README.md) · [operations lab](insurance-multi-agent-operations-lab/README.md) and [its docs](insurance-multi-agent-operations-lab/docs/) |

```
ai-insurance-claims-assistant-prototype/   Claims Review Agent: app, CLI, rules, retrieval, guardrails, evaluation
hermes3d-claims-adapter/                   Connects the Claims Review Agent to the 3D office; read-only report viewer
insurance-multi-agent-operations-lab/      Business and Risk agents, workflow engine, approvals, portals, gateway, evaluation
docs/                                      Repository-level documentation (this page's details)
```

## Licence and attribution

The repository has **mixed licensing**, set out in [LICENSE.md](LICENSE.md). A public
repository is not, by itself, permission to reuse its contents.

| Part | Terms |
|---|---|
| `insurance-multi-agent-operations-lab/` | **MIT licence** ([its LICENSE](insurance-multi-agent-operations-lab/LICENSE)) |
| `ai-insurance-claims-assistant-prototype/`, `hermes3d-claims-adapter/` and the repository-level documentation | **No licence granted.** Copyright (c) 2026 Low Keng Hong, all rights reserved |
| Hermes3D (optional, not included) | Copyright (c) 2026 Luke The Dev, MIT licence; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) |

Dependencies are installed from PyPI under their own licences, and the `qwen3:8b` model is
downloaded separately through Ollama.
