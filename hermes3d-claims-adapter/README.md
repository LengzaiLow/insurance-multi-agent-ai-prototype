# hermes3d-claims-adapter

> **Part of the [Insurance Multi-Agent AI Prototype](../README.md).**

Puts the **AI Insurance Claims Assistant** into the **Hermes3D** virtual office as a single
agent, **Claims Review Agent**. You ask it in Hermes3D chat to `Review CLM-1004`. It runs the
real review pipeline on a local Ollama model, replies with a short summary, and links to the
full report in a read-only viewer.

> **Decision support only.** Every report's status is *Human Review Required*. Nothing here
> approves, rejects, determines liability for, or pays a claim. All claims, people and policy
> wording are fictional sample data. Inference is local (Ollama); no cloud LLM is used.

This folder contains **no claims logic**. Validation, policy retrieval, the tool-calling
agent, guardrails, report building and the audit log all come from the claims assistant's
`ReviewService`, which is installed as a dependency. The adapter only:

- translates between Hermes3D and `ReviewService`;
- summarises the finished report for chat;
- saves the exact report so it can be reopened.

## Architecture

```
 Browser: Hermes3D office + chat (http://localhost:3000)
   | "Custom backend" runtime profile
   v
 Hermes3D server: POST /api/runtime/custom (same-origin proxy)
   | GET /health, /state, /registry; POST /v1/chat/completions
   v
 adapter.py (http://127.0.0.1:7770, Python standard library)
   | ReviewService(settings).review(claim_id, mode="llm")
   v
 Claims assistant (installed package claims_assistant)
   | validation -> policy retrieval -> tool-calling agent -> guardrails -> report -> audit log
   v
 Ollama (http://localhost:11434), model qwen3:8b

 adapter.py also saves report_snapshots/<report-id>.json (the exact report JSON)
   -> report_viewer.py (http://localhost:8502/?report=<report-id>), read-only
```

| Component | Role |
|---|---|
| `adapter.py` | Implements the Hermes3D Custom Runtime contract (`/health`, `/state`, `/registry`, `/v1/chat/completions`, plus `/activity` for diagnostics). Exposes one agent, extracts a claim ID from the last user message, runs `ReviewService`, saves the report snapshot and returns a compact summary with an **Open Full Report** link. |
| `report_viewer.py` | Streamlit app that opens a saved report by ID. It refuses to show a snapshot unless its SHA-256 matches the `report_sha256` the claims assistant wrote to its audit log. It never reruns a review or calls the LLM. |
| `start-adapter.ps1`, `start-viewer.ps1` | Windows PowerShell launchers. |
| `tests/` | pytest suite (111 tests): summary content, link safety, snapshot integrity, HTTP contract, HTTP security (`test_http_security.py`) and viewer behaviour. Uses rules-only reviews or a stand-in review service, so no LLM is needed. |

### Chat reply format

The summary is built **deterministically** from `ClaimReviewReport` fields. There is no extra LLM
call and no model-written prose. It contains:
- claim ID and status;
- missing and invalid field counts, and up to three rule-based findings;
- the clause IDs cited, or retrieved if none were cited;
- safety flags;
- the human action required;
- tool calls and duration;
- an **Open Full Report** link.

Links are built only from a trusted, localhost-only registry (`DEPARTMENT_APPS` in
`adapter.py`) plus a validated report ID, so model output can never choose a URL.
The registry is designed so future agents can point to their own departmental application,
for example business, risk or analytics portals.

### Live activity

The adapter wraps the real Ollama client used by `ReviewService` to observe each LLM round
and the tools the model requested. Nothing is simulated. These events go to the console and to
`GET /activity`. Hermes3D shows the agent as working while the review runs. The current
Hermes3D Custom Runtime does not stream or consume runtime events, so per-tool progress does
not appear inside the chat.

## Requirements

- Windows with PowerShell 5.1+ (the launchers are `.ps1`; the Python code is cross-platform).
- Python 3.11+.
- [Ollama](https://ollama.com) running locally with the model pulled: `ollama pull qwen3:8b`.
- The **AI Insurance Claims Assistant** (the sibling folder
  `ai-insurance-claims-assistant-prototype`), which provides the `claims_assistant` package and the sample data.
- Hermes3D with the Custom Runtime fixes from branch **`feature/claims-agent-integration`** of
  the Hermes3D fork (included in the pinned commit below). Upstream Hermes3D fails the first chat with
  `Custom runtime does not implement sessions.patch`.
  That branch adds:
  - `sessions.patch` support for custom runtimes;
  - an initial session sync that sends only supported settings;
  - consistent session keys;
  - Markdown links in assistant messages that open in a new tab.
- Node.js 20.9 or later for Hermes3D (its Next.js 16.1.7 requires it; tested with 24.21.0 and npm 11.19.0).

## Setup

In the portfolio repository the claims assistant is already the sibling folder
`../ai-insurance-claims-assistant-prototype`. Hermes3D is a separate, public repository. Clone
the fork outside this repository (any folder works), at the verified commit
`d6a84817e9cb82872c9ab803ed39c7aa1af4c727`:

```powershell
git clone https://github.com/LengzaiLow/Hermes3D.git
cd Hermes3D
git checkout d6a84817e9cb82872c9ab803ed39c7aa1af4c727
```

That commit is the head of the fork's `feature/ops-lab-multi-agent` branch. It builds on
`feature/claims-agent-integration` and also carries the operations lab's live office feed (see
[../docs/installation.md](../docs/installation.md#c-the-3d-ai-operations-centre-optional)).

Create the adapter's virtual environment and install the claims assistant into it in
**editable** mode. Editable mode is required: the claims assistant locates its sample claims,
policy wording and `audit_logs/` relative to its own clone.

```powershell
cd hermes3d-claims-adapter
python -m venv .venv
.venv\Scripts\python -m pip install -e ..\ai-insurance-claims-assistant-prototype
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python -m pytest
```

Install Hermes3D's dependencies once, in your Hermes3D clone. `npm ci` installs exactly what its
`package-lock.json` records, and leaves that file unchanged:

```powershell
cd <path-to-your-Hermes3D-clone>
npm.cmd ci
```

## Running

Use four terminals. Ollama usually runs as a tray app already.

```powershell
# 1. Adapter: http://127.0.0.1:7770
cd hermes3d-claims-adapter
powershell -ExecutionPolicy Bypass -File .\start-adapter.ps1

# 2. Report viewer: http://localhost:8502
cd hermes3d-claims-adapter
powershell -ExecutionPolicy Bypass -File .\start-viewer.ps1

# 3. Hermes3D: http://localhost:3000
cd <path-to-your-Hermes3D-clone>
npm.cmd run dev

# 4. Optional: the claims assistant's own Streamlit app
cd ai-insurance-claims-assistant-prototype
.venv\Scripts\streamlit run app/streamlit_app.py
```

Both launchers accept `-Python <path-to-python.exe>`, or the environment variable
`CLAIMS_ADAPTER_PYTHON`, to use a different interpreter. Extra arguments go to the adapter,
for example `.\start-adapter.ps1 --port 7771`.

### Connect Hermes3D

1. Open `http://localhost:3000`.
2. On the connection screen, set:
   - **Backend:** `Custom backend`
   - **Upstream URL:** `http://127.0.0.1:7770`
   - **Token:** leave empty. The Custom Runtime proxy does not send tokens, and the adapter
     listens on localhost only.
3. Click **Connect**. One agent, **Claims Review Agent**, appears in the office.
4. In its chat, send `Review CLM-1004`. After roughly 15-35 seconds a short summary appears.
5. **Open Full Report** opens the exact report in a new tab.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `CLAIMS_REPORT_VIEWER_URL` | `http://localhost:8502` | Base URL for report links. Must be http(s) on `localhost` or `127.0.0.1`. |
| `CLAIMS_REPORT_SNAPSHOT_DIR` | `./report_snapshots` | Where report snapshots are saved and read. |
| `CLAIMS_ADAPTER_PYTHON` | `./.venv/Scripts/python.exe` | Interpreter used by the launchers. |
| `CLAIMS_OLLAMA_MODEL`, `CLAIMS_OLLAMA_HOST`, ... | see the claims assistant | Read by the claims assistant's `Settings`. |

## Security notes

- The adapter and viewer bind to `127.0.0.1` only. There is no authentication, by design, for a
  single-user local setup. Do not expose these ports to a network.
- **The adapter serves server-to-server callers only:** Hermes3D's server-side proxy and the
  operations lab gateway. Before any work, it checks every request:
  - **Host:** it must be `127.0.0.1:<port>` or `localhost:<port>`; otherwise `421`. This protects
    against DNS rebinding.
  - **Browser requests:** any `Origin` header, or a `Sec-Fetch-Site` other than `none`, gets
    `403`. No browser page needs the adapter. Opening a status URL by typing it in the address
    bar still works.
  - **Chat requests:** `POST /v1/chat/completions` must be `application/json` (else `415`), with
    a valid `Content-Length` of at most 1 MB (else `400` or `413`), and a JSON object with a
    `messages` list (else `400`). Other methods get `405`, and unknown paths `404`.
- **A rejected request starts no review, calls no model and writes no report or audit record.**
  `tests/test_http_security.py` checks each rule with a stand-in review service.
- **Unexpected errors** are answered with a generic message (`500`, or a chat reply with a
  reference ID). The details go to the adapter's console log only. `/activity` events name an
  error's type, never its text.
- Claim and policy text is untrusted. It is handled by the claims assistant's guardrails, and
  any report text placed in the chat summary is Markdown-escaped.
- `report_snapshots/` contains generated reports and is git-ignored.

## Limitations

- **Hermes3D Custom Runtime:** no streaming. Chat history is kept in browser memory only, and
  the Hermes3D proxy stops waiting after about 300 s.
- **One review at a time:** the adapter runs reviews sequentially, because one local model serves them all.
- **Viewer:** shows the report read-only. Recording an officer acknowledgement still happens in the
  claims assistant's own app.

## Licence and attribution

- **This folder:** Copyright (c) 2026 Low Keng Hong. All rights reserved; no licence is granted
  ([COPYRIGHT.md](COPYRIGHT.md), [../LICENSE.md](../LICENSE.md)).
- **Hermes3D:** Copyright (c) 2026 Luke The Dev, MIT licence
  (<https://github.com/iamlukethedev/Hermes3D>; [../THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).
  This adapter talks to Hermes3D over HTTP and contains no Hermes3D code.
