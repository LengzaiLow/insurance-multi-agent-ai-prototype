# Human oversight, security and governance

This is a local, single-user prototype. The controls below demonstrate how decision support can
be governed. **They are not a production security model.**

## Human oversight

| Control | Where it is enforced |
|---|---|
| No agent has a tool that approves, pays, rejects, waives a control or changes workflow state | Tool allowlists in each agent; tests assert the allowlists |
| Statuses cannot claim a decision | `Literal["Human Review Required"]` (claims), `Literal["Pending Human Risk Review"]` and `Literal["Pending Human Decision"]` (proposals) |
| Decision language is removed from drafts, and every removal is shown | Guardrails in both projects |
| The Risk consultation is mandatory | The workflow definition, not the model |
| Risk findings cannot be dropped or reworded by the Business Agent | Findings flow by ID; code checks completeness |
| A failed or incomplete Risk consultation never reaches a checkpoint | The workflow's state machine; only a human retry or withdrawal moves it |
| A decision requires: a human principal from the staff directory; the checkpoint's role; the open checkpoint, with no second decision; segregation of duties (not the submitter, and not the same person at both checkpoints); a written rationale; and the SHA-256 of the exact package reviewed | The Approval Service, repeated as SQLite triggers |
| The Business Approver can decide only after an independent Risk acceptance | The Approval Service and a database trigger |

## Auditability

- Every typed message, artifact and decision is stored with a SHA-256 hash.
- The event log is **hash-chained**. `opslab verify` checks the chain, the triggers, the hashes
  and a replay of each workflow's states. The chain is tamper-*evident*, not tamper-proof:
  someone with write access to the file could rebuild it.
- Model telemetry records durations, tokens, tool calls and outcomes, but **no model text**.
- Claims reviews write an audit record with the model settings, every tool call, guardrail counts
  and the report's SHA-256. The report viewer refuses a snapshot whose hash does not match.

## Untrusted input

Claims, proposals and knowledge documents are treated as data:

- sentences addressed to an AI system are withheld before the model sees them, and flagged for
  the reviewer;
- every tool result carries an "untrusted data" notice;
- model output is never executed;
- tool arguments are validated (`extra="forbid"`), scoped and budgeted;
- the apps escape displayed text so that it cannot form links, HTML or Streamlit directives.

The injection and decision-language filters are heuristics. The structural controls (tool
allowlists, typed contracts and human gates) are the real defence.

## Confidentiality and access control (fictional)

- The knowledge base classifies material as shared, restricted or confidential. Only the trusted
  catalogue sets the classification, never a document. Each department's own documents are
  readable by that department.
- Restricted material crosses departments only through workflow grants issued by code.
- Confidential material never leaves the Risk department. Code rejects verbatim quotes, long
  verbatim runs, and figures that occur only in confidential text.
- The 3D gateway publishes only IDs, counts, codes, states and fixed summaries. It never
  publishes finding text, quotes, prompts or confidential text.

## Deployment boundaries

- **Every service binds to `127.0.0.1`.** The two HTTP services built here also check every
  request before doing any work:
  - **The gateway** rejects a `Host` header other than its own loopback name (DNS-rebinding
    protection) and browser origins outside its allowlist. It accepts chat only from server-side
    callers, as `application/json`, and caps request sizes.
  - **The claims adapter** applies the same `Host` rule. It refuses every request that comes from
    a browser (an `Origin` header, or `Sec-Fetch-Site` other than `none`), because only
    Hermes3D's server-side proxy and the gateway call it. Chat must be `application/json` with a
    well-formed body and a `messages` list, within 1 MB.
  - **Rejected requests do nothing.** A rejected request never starts a review, calls the model or
    writes a report; regression tests check this.
  - **Errors are generic.** Unexpected errors reach the client as a generic message, and the
    exception details stay in the local console log.
- **There is no authentication.** "Acting as" a staff member is a selector that demonstrates the
  authorisation rules. Anyone who can reach the local ports can act as anyone. **Do not expose
  these services to a network.**
- **No cloud or paid AI service is used,** and there are no API keys. Streamlit usage statistics
  are disabled.
- **Not addressed:** encryption at rest, retention and deletion policies, backup, monitoring,
  multi-user concurrency, and regulatory compliance.

## Data governance

All data is fictional. See [data-and-assets.md](data-and-assets.md). Tests enforce reserved
email domains and the absence of real insurer names in the claims data.

## Dependencies

- Python dependencies are declared with version ranges and installed from PyPI. They are not
  pinned with hashes. The exact versions of the tested environments are listed in
  [tested-dependencies.md](tested-dependencies.md), for reference only.
- On 2026-11-27, `pip-audit` reported no known vulnerabilities in the installed environments
  of the three projects.
- The optional Hermes3D fork has its own npm dependencies, which this repository does not
  audit.
