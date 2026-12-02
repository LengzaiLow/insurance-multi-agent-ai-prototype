# Insurance Multi-Agent Operations Lab

A locally hosted multi-agent insurance operations prototype featuring cross-department AI
collaboration, document retrieval, workflow orchestration, and human-in-the-loop approvals.

> **Part of the [Insurance Multi-Agent AI Prototype](../README.md).** This is an independent
> educational and portfolio project using fictional insurance data. It is not affiliated with,
> endorsed by, or based on confidential material from any insurer, employer or other
> organisation.
>
> **Status (public snapshot, 2026-11-27):** Milestones 1 to 6 are complete; Milestone 7
> (evaluation) has its infrastructure, a draft benchmark and a baseline, and Risk Agent
> development is paused.
>
> - **M1, the workflow core:** typed agent messages, a persistent SQLite workflow engine that
>   resumes after restarts, and a Human Approval Service with mandatory Risk Officer and
>   Business Approver checkpoints.
> - **M2, the knowledge base:** a fictional, versioned knowledge base with
>   department-level access control, cited BM25 retrieval, and checks that agents only cite
>   passages they actually retrieved.
> - **M3, the agents:** a Business Operations Agent and a Risk & Compliance Agent on a local
>   Ollama model (`qwen3:8b`). They use real tool calls, and code-enforced guardrails check
>   their evidence.
> - **M4, the operational CLI:** `opslab` submits proposals, runs the agents, shows their
>   findings, evidence, messages and metrics, and records the simulated human decisions,
>   each tied to the SHA-256 of the package reviewed.
> - **M5, the department portals:** a Business Operations portal (:8510) and a Risk &
>   Compliance portal (:8511) for the fictional staff, with a reviewer checklist that
>   separates evidence verification from the correctness of the AI's risk judgement.
> - **M6, the AI Operations Centre:** a read-only gateway (:7780) that makes Hermes3D show
>   all three agents (Business Operations, Risk & Compliance and Claims Review) with their
>   real recorded status, hand-offs, outcomes and human checkpoints. It never runs a model to
>   display anything, and nothing in it can approve, reject or start workflow work. Claims
>   Review chat is forwarded to the Claims Adapter and can start a claims review there.
> - **M7, evaluation (in progress, paused):** a benchmark with draft reference assessments, a
>   deterministic scorer and reports. In the baseline, **19 of 20 Risk Agent assessments were
>   materially wrong** although all passed the production checks. Later Risk Agent changes have
>   not been re-evaluated. See [docs/evaluation.md](docs/evaluation.md) and
>   [docs/roadmap.md](docs/roadmap.md).

## Purpose

This lab explores how several specialised AI agents could support the departments of a
(fictional) insurer while humans keep every decision:

- **Cross-department collaboration.** Agents for different departments exchange findings and
  hand work to one another, instead of each working in isolation.
- **Document retrieval.** Agents ground their work in retrieved policy wording, procedures and
  case documents, with citations a human can check.
- **Workflow orchestration.** Multi-step processes are coordinated explicitly, with visible
  state, rather than left to free-form chat.
- **Human-in-the-loop approvals.** Agents prepare and recommend; people approve, reject or
  amend. No agent approves, rejects or pays a claim, or makes a coverage or liability decision.

## Principles

- **Local first.** Inference uses locally hosted models (Ollama). There are no cloud LLM APIs
  or API keys, and services listen on localhost by default.
- **Fictional data only.** Every customer, claim, policy and insurer is synthetic. The lab does
  not represent any real insurer's products, terms or processes.
- **Deterministic where possible.** Facts code can determine (completeness, dates, IDs, totals)
  are computed by code, not delegated to a model.
- **Untrusted input stays data.** Documents and claim text never change instructions, tool
  access or control flow.
- **Auditable.** Agent actions, tool calls, hand-offs and human decisions are recorded.

## Architecture

The overview diagram is in the [repository README](../README.md#architecture) and [docs/architecture.md](../docs/architecture.md), and the
full design in [docs/architecture.md](docs/architecture.md). In short:

- **Department portals and the `opslab` CLI** are where people submit proposals, read the
  agents' output with its evidence, and record decisions. They use one application layer
  (`ops_lab.app`), never the database directly.
- **The workflow engine** runs the `process_change_proposal` state machine: Business analysis,
  a mandatory Risk consultation, Business consolidation, then the human Risk Review and Business
  Decision checkpoints, which only the Approval Service can pass.
- **The agents** (Business Operations, Risk & Compliance) call read-only knowledge tools
  through an access-controlled session, on local Ollama `qwen3:8b`; code checks every output.
- **SQLite** is the system of record: workflows, typed messages, artifacts with hashes,
  approvals and a hash-chained audit log.
- **The operations gateway** reads that store (read-only) and serves Hermes3D, which shows the
  three agents. An analytics agent and dashboard were part of the original concept and are
  **not implemented**.

### Related projects

- **AI Insurance Claims Assistant (v1)** (`../ai-insurance-claims-assistant-prototype/`):
  single-agent preliminary claim review, which provides the Claims Review Agent. It runs as its
  own workflow and does not take part in proposals.
- **hermes3d-claims-adapter** (`../hermes3d-claims-adapter/`): connects that assistant to the
  Hermes3D virtual office; the gateway forwards Claims Review chat to it.

## Documentation

- [docs/architecture.md](docs/architecture.md): design, trust boundaries, and the LangGraph
  evaluation.
- [docs/workflow-engine.md](docs/workflow-engine.md): what Milestone 1 implemented: states,
  messages, approval rules, the database backstop, and restart/resume.
- [docs/knowledge-base.md](docs/knowledge-base.md): what Milestone 2 implemented: the
  fictional corpus, access control, versioning, citation verification, prompt-injection
  handling and example queries. Try it with `python -m ops_lab.knowledge examples`.
- [docs/agents.md](docs/agents.md): what Milestone 3 implemented: the local-model agents,
  their tools, guardrails, failure behaviour and telemetry.
- [docs/cli.md](docs/cli.md): what Milestone 4 implemented: the `opslab` commands, the
  shared application layer, and a PowerShell user guide.
- [docs/portals.md](docs/portals.md): what Milestone 5 implemented: the two Streamlit
  portals, their access rules and reliability design, and how to launch them.
- [docs/gateway.md](docs/gateway.md): what Milestone 6 implemented: the Hermes3D AI
  Operations Centre gateway, its protocol, security, startup guide and limitations.
- [docs/evaluation.md](docs/evaluation.md): what Milestone 7 implemented: the Risk Agent
  benchmark, the deterministic scorer and the reports.
- [docs/roadmap.md](docs/roadmap.md): milestones and their status.

## Development

Windows PowerShell commands:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```

The tests use scripted stand-in agents and need neither Ollama nor network access.

Operate the lab (the agents need [Ollama](https://ollama.com) with `qwen3:8b` pulled):

```powershell
.venv\Scripts\opslab llm-status
.venv\Scripts\opslab submit data\proposals\PRP-0002.json --as STF-006
.venv\Scripts\opslab run
.venv\Scripts\opslab findings WF-0001
.venv\Scripts\opslab review WF-0001 --as STF-003
```

Identities are fictional and simulated (`opslab staff`). See [docs/cli.md](docs/cli.md).

Or use the web portals (Business Operations on http://localhost:8510, Risk & Compliance on
http://localhost:8511, both on the same database):

```powershell
.venv\Scripts\python -m ops_lab.portals both
```

Watch all three agents in Hermes3D, the AI Operations Centre (read-only). Start the gateway,
then connect Hermes3D (the public fork's branch
[`feature/ops-lab-multi-agent`](https://github.com/LengzaiLow/Hermes3D/tree/feature/ops-lab-multi-agent);
`npm.cmd run dev`, http://localhost:3000) with Backend `Custom backend` and Upstream URL
`http://127.0.0.1:7780`:

```powershell
.venv\Scripts\python -m ops_lab.gateway
```

The Claims Review agent also needs the separate Claims Adapter. See
[docs/gateway.md](docs/gateway.md) for the full startup guide.

## Licence

MIT. See [LICENSE](LICENSE). The MIT licence covers this folder only; the rest of the repository
has its own terms ([../LICENSE.md](../LICENSE.md)).
