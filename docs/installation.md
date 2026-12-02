# Installation, demonstration and tests

## Tested environments

Only the following environment was used to verify this repository. Anything else may work but
has not been tested.

| Component | Tested with | Declared requirement |
|---|---|---|
| Operating system | Windows 11 Pro (build 26200) with Windows PowerShell 5.1 | The Python code is cross-platform; the `.ps1` launch scripts are Windows-only. **macOS and Linux are untested** |
| Python | **3.15.0** | `requires-python = ">=3.11"` (claims assistant and lab; the adapter runs on the claims assistant's environment). **3.11 to 3.14 are untested** |
| Python packages | The exact versions in [tested-dependencies.md](tested-dependencies.md) | Version ranges in each `pyproject.toml` |
| Ollama | 0.40.16 (2026-11-11 evaluation) and 0.40.18 (2026-11-27 checks), model `qwen3:8b` (Q4_K_M) | Any Ollama version with tool calling and structured outputs should work, but only these were used |
| GPU | NVIDIA RTX 5060 Ti 16 GB | None strictly required; on a CPU, model runs will be much slower |
| Node.js (optional 3D office only) | 24.21.0 with npm 11.19.0 | Hermes3D's `package.json` declares none; its Next.js 16.1.7 requires Node.js 20.9 or later |
| Git | Git for Windows | Any. `.gitattributes` keeps every text file on LF line endings whatever `core.autocrlf` is set to |

## 1. Prerequisites

- Git, and Python 3.11 or later (`python --version`).
- [Ollama](https://ollama.com/download), then `ollama pull qwen3:8b` (about 5.2 GB, one-off).
  Without Ollama, the tests, the claims assistant's rules-only mode, the knowledge-base CLI and
  the portals still work. Agent steps then fail safely and wait in a failed state for a person to
  retry them.
- Optional: Node.js 20.9 or later, with npm, for the 3D office (tested with 24.21.0).

## 2. Install

Clone the repository. Each project has its own virtual environment. Run these from the
repository root, in PowerShell. On macOS or Linux, use `python3` and `.venv/bin/...` (untested).

```powershell
git clone https://github.com/LengzaiLow/insurance-multi-agent-ai-prototype.git
cd insurance-multi-agent-ai-prototype

# Claims assistant (the Claims Review Agent)
cd ai-insurance-claims-assistant-prototype
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
cd ..

# Claims adapter: installs the claims assistant from the sibling folder, in editable mode
cd hermes3d-claims-adapter
python -m venv .venv
.venv\Scripts\python -m pip install -e ..\ai-insurance-claims-assistant-prototype
.venv\Scripts\python -m pip install -r requirements-dev.txt
cd ..

# Operations lab (the Business Operations and Risk & Compliance agents)
cd insurance-multi-agent-operations-lab
python -m venv .venv
.venv\Scripts\python -m pip install -e ".[dev]"
cd ..
```

## 3. Configuration (optional)

There are no secrets, API keys or credentials anywhere in the project. The defaults work.

- **Claims assistant:** copy `ai-insurance-claims-assistant-prototype/.env.example` to `.env`
  to change the model, host, temperature, context size or tool-call budget (`CLAIMS_*`
  variables).
- **Operations lab:** set `OPSLAB_*` environment variables, for example `OPSLAB_OLLAMA_MODEL` or
  `OPSLAB_DB_PATH`. The full list is in
  [`src/ops_lab/config.py`](../insurance-multi-agent-operations-lab/src/ops_lab/config.py), and
  the gateway's settings are in its [startup guide](../insurance-multi-agent-operations-lab/docs/gateway.md#8-starting-it-powershell).
- **Database:** the lab creates its SQLite database at
  `insurance-multi-agent-operations-lab/var/opslab.db` on first use. There is no separate
  initialisation step. Use `--db var\scratch.db` for experiments.
- **Git-ignored runtime folders:** `var/`, `audit_logs/` and `report_snapshots/`. Delete their
  files freely.

## 4. Demonstration with synthetic data

All the data used below ships with the repository:

- in the claims assistant: 16 synthetic claims and three fictional policy wordings (two
  products, three versions);
- in the lab: two sample proposals, a seven-person fictional staff directory, and a fictional
  knowledge base (13 documents in 17 versions).

### A. Claims Review (independent)

```powershell
cd ai-insurance-claims-assistant-prototype
.venv\Scripts\claims-assistant llm-status                           # is Ollama ready? never downloads anything
.venv\Scripts\claims-assistant review CLM-1004 --mode deterministic # rules only, no model
.venv\Scripts\claims-assistant trace CLM-1007                       # the tool calls the model chooses
.venv\Scripts\streamlit run app\streamlit_app.py                    # http://localhost:8501
```

CLM-1007 contains a planted prompt injection. The app shows it withheld from the model and
flagged for the officer.

### B. Business change proposal (collaborative, with human checkpoints)

Identities are simulated: you choose whom you are "acting as" from the fictional staff
directory. This demonstrates the authorisation rules; it is not authentication.

```powershell
cd insurance-multi-agent-operations-lab
Set-Alias opslab "$PWD\.venv\Scripts\opslab.exe"
opslab staff                                                    # who is who
opslab submit data\proposals\PRP-0002.json --as STF-006         # a Business Manager submits
opslab run                                                      # analysis, Risk consultation, consolidation
opslab findings WF-0001                                         # what the agents wrote, with verified citations
opslab review WF-0001 --as STF-003                              # the Risk Officer's package and its SHA-256
```

Then decide, as the Risk Officer and then the Business Approver, with `opslab decide`, or use
the web portals:

```powershell
.venv\Scripts\python -m ops_lab.portals both     # Business http://localhost:8510, Risk http://localhost:8511
```

The full walkthrough, including how to choose between accepting and returning an assessment,
is in the lab's [CLI guide](../insurance-multi-agent-operations-lab/docs/cli.md#user-guide-windows-powershell).

Try acting as the wrong person. The submitter cannot approve their own proposal, and a stale
package hash is refused.

One run takes about one to three minutes on the tested machine. It can end in a labelled
fallback or a failed state. That is the designed behaviour, not a crash.

### C. The 3D AI Operations Centre (optional)

The 3D office runs from a public fork of [Hermes3D](https://github.com/iamlukethedev/Hermes3D).
Upstream Hermes3D lacks the changes this project needs. For a reproducible setup, use the
verified commit
[`d6a8481`](https://github.com/LengzaiLow/Hermes3D/commit/d6a84817e9cb82872c9ab803ed39c7aa1af4c727),
the head of the fork's `feature/ops-lab-multi-agent` branch. It includes the Claims adapter
fixes from `feature/claims-agent-integration` (`c8ad946`).

```powershell
# Outside this repository:
git clone https://github.com/LengzaiLow/Hermes3D.git
cd Hermes3D
git checkout d6a84817e9cb82872c9ab803ed39c7aa1af4c727
npm.cmd ci
```

Start each service in its own terminal:

```powershell
# 1. The portals (they write the workflow database)
cd insurance-multi-agent-operations-lab
powershell -ExecutionPolicy Bypass -File scripts\run-portals.ps1

# 2. The read-only gateway, http://127.0.0.1:7780
cd insurance-multi-agent-operations-lab
powershell -ExecutionPolicy Bypass -File scripts\run-gateway.ps1

# 3 and 4 (optional): the Claims Review agent's adapter (:7770) and report viewer (:8502)
cd hermes3d-claims-adapter
powershell -ExecutionPolicy Bypass -File .\start-adapter.ps1
powershell -ExecutionPolicy Bypass -File .\start-viewer.ps1

# 5. Hermes3D, http://localhost:3000 (in your Hermes3D clone)
npm.cmd run dev
```

In Hermes3D, choose **Backend:** `Custom backend` and **Upstream URL:** `http://127.0.0.1:7780`,
leave the token empty, and connect. Three agents appear.

- Send `status` or `WF-0001` to a workflow agent, or `Review CLM-1004` to Claims Review (that
  one runs the model).
- The office only displays recorded events. Typing "approve" there changes nothing.

Notes:

- If Hermes3D runs on a port other than 3000, add its origin to
  `OPSLAB_GATEWAY_ALLOWED_ORIGINS` (for example `http://localhost:3100`) before starting the
  gateway.
- The gateway also runs without the Claims adapter: use `--claims-adapter off`, or `-NoClaims`
  with the script.
- Hermes3D keeps its own settings under `~/.hermes` by default. Set `HERMES_STATE_DIR` to keep
  them elsewhere.

**How this was verified (2026-11-27).** The fork was freshly cloned from GitHub at the commit
above and installed with `npm ci`.

- **The six test files of this project's integration** passed (55 tests), and `tsc --noEmit` was
  clean. These are not the whole Hermes3D test suite. The full suite at the same commit is
  reported in [evaluation.md](evaluation.md#1-software-checks).
- **Hermes3D's own server-side proxy** (`/api/runtime/custom`) was exercised over HTTP, against
  the gateway and the hardened claims adapter, both running from a fresh clone of this
  repository. Directly to the adapter: `/health`, `/state` (one agent), `/registry`,
  `/activity`, and chat. Through the gateway: `/health`, `/state` (three agents), `/registry`,
  `status` chat for all three agents, `/ops/agents` and `/ops/workflows`. A chat "approve" left
  the workflow unchanged. The office page loaded (HTTP 200).
- **Not part of this check:** model inference and browser interaction.

## 5. Tests

The default suites use scripted stand-in models, so they need neither Ollama nor network access.

```powershell
cd ai-insurance-claims-assistant-prototype;  .venv\Scripts\python -m pytest;  cd ..
cd hermes3d-claims-adapter;                   .venv\Scripts\python -m pytest;  cd ..
cd insurance-multi-agent-operations-lab;      .venv\Scripts\python -m pytest;  cd ..
```

**Expected results** (fresh clone, tested environment):

| Suite | Result |
|---|---|
| Claims assistant | 397 passed, 2 deselected |
| Claims adapter | 111 passed |
| Operations lab | 1,195 passed, 5 deselected |

The suites also run from an extracted source archive with no Git metadata, such as a ZIP
download. There, the lab skips its four tests that ask Git about tracked files, attributes and
ignore rules, and runs 1,191. It skips them too when the folder sits inside an unrelated Git
repository.

**Live-model tests are opt-in** (`-m ollama`), need a running Ollama with `qwen3:8b`, and take
minutes. They check that the model really calls its tools and that injected text never reaches
it. They do not check that its judgements are right.

**Linting** uses ruff. The lab has a configuration (`[tool.ruff]`) and passes it. The claims
assistant and the adapter have no ruff configuration; under ruff's defaults they report
style-only findings (import order and similar), with no errors.

## 6. Troubleshooting

| Symptom | Likely cause |
|---|---|
| `llm-status` says the model is missing | Run `ollama pull qwen3:8b`; check that Ollama is running on `http://localhost:11434` |
| A `.ps1` script will not start | The execution policy: run it as shown, with `powershell -ExecutionPolicy Bypass -File ...` |
| A port is already in use | Another copy is running. The portals accept `--business-port`/`--risk-port`, the gateway `--port`, and Streamlit `--server.port` |
| The adapter says `claims_assistant` is not installed | Install the claims assistant into the adapter's `.venv` in editable mode (section 2) |
| A workflow sits in `risk_consultation_failed` | The model timed out or could not produce a valid draft. Retry it as the AI operator (`opslab retry WF-0001 --as STF-005 --reason "..." --run`) |
| Hermes3D shows no agents | The gateway is not running, the Upstream URL is wrong, or the Hermes3D checkout is upstream's rather than the fork commit above |
| `ImportError: DLL load failed ... The filename or extension is too long`, for example for `pyarrow` (used by Streamlit), and portal pages showing "Unexpected error (ImportError)" | The folder is so deeply nested that Windows cannot load a library from the virtual environment. Clone into a shorter path, such as `C:\src\`, and recreate the `.venv`. During verification, a `.venv` path of 204 characters failed this way and one of 165 characters worked |
