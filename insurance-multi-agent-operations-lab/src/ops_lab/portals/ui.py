"""Shared building blocks for the FMI department portals (M5), on top of ``ops_lab.app``.

Rules every portal page follows:

* **Read through ``ops_lab.app.queries``; act through ``ops_lab.app.actions`` and
  ``ops_lab.app.runner``.** No portal code opens SQLite, changes a workflow state or writes an
  approval. A structural test enforces it.
* **Opening or refreshing a page never changes anything.** Each script run opens the store,
  reads, and closes it. Changes happen only in button callbacks.
* **Every action runs at most once per click.** A callback carries a nonce created when the
  button was drawn; a nonce that was already used is ignored. Decisions also carry the package
  hash *that was on screen*, so a package that changed in the meantime is refused as stale by
  the Approval Service.
* **Agents never run inside a page.** Streamlit stops and reruns scripts by raising
  ``BaseException``s, which would tear a step down. The portal starts the existing runner as a
  background process (``ops_lab.app.runner.start_background_run``) and shows its progress from
  the events it commits.
* **Untrusted text is escaped.** Proposal text and model output are displayed through ``esc``,
  so they cannot inject Markdown (for example an external image the browser would fetch) or
  Streamlit directives.
"""

from __future__ import annotations

import re
import uuid
from collections.abc import Callable, Iterable, MutableMapping
from contextlib import contextmanager
from datetime import datetime
from typing import Any

import streamlit as st

from ops_lab.app import IDENTITY_NOTICE, AppError, LabApp, acting_as, queries, runner
from ops_lab.app.access import AccessRefusedError, label_citation, read_section
from ops_lab.app.explain import explain, explain_state
from ops_lab.app.identity import ActingAs
from ops_lab.config import Settings
from ops_lab.contracts import SEVERITY_ORDER
from ops_lab.errors import ControlledError
from ops_lab.knowledge import KnowledgeBase
from ops_lab.llm import OllamaStatus, check_ollama
from ops_lab.portals import theme
from ops_lab.workflows import IntegrityViolation, Refusal

ORG = "FMI"
ORG_LONG = "FMI (a fictional insurer)"
VERIFICATION_NOTE = (
    "**Verified** means the agent retrieved that passage in this step and any quote is word for word. "
    "It does **not** mean the finding is right: whether each control applies and each severity is "
    "correct is the human reviewer's judgement."
)

# ---------------------------------------------------------------------- text safety

_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")
# The ampersand too (final audit, N1): an unescaped "&colon;" or "&commat;" decodes into a colon or at sign
# after defuse_autolinks has run, and Streamlit then links it (checked in the browser).
_MARKDOWN_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~:$=&])")


def clean(value: object) -> str:
    """Untrusted text without control characters (tab and newline kept)."""
    return _CONTROL.sub("", str(value))


WORD_JOINER = "⁠"  # invisible and unbreakable: splits a pattern without changing what a reader sees
# Every "www.", whatever precedes it: Streamlit links "_www.example" too, and \b does not separate "_" from "w".
_WWW = re.compile(r"(?i)(www)\.")


def defuse_autolinks(text: str) -> str:
    """Break the patterns Streamlit turns into links or icons *after* resolving backslash escapes (checked in
    the browser, Streamlit 1.67): URL schemes and ``:material/...:`` icon codes (a colon), email addresses (an
    at sign) and ``www.`` names, also after an underscore. A word joiner follows each colon and at sign and
    splits ``www.``. Character references such as ``&colon;`` are stopped by escaping the ampersand (esc)."""
    return _WWW.sub(rf"\1{WORD_JOINER}.", text).replace(":", ":" + WORD_JOINER).replace("@", "@" + WORD_JOINER)


def esc(value: object) -> str:
    """Untrusted text made inert for ``st.markdown``: every Markdown and directive character escaped, and the
    URL, email and icon patterns Streamlit still acts on after unescaping defused."""
    text = _MARKDOWN_SPECIAL.sub(r"\\\1", defuse_autolinks(clean(value)))
    return text.replace("\n", "  \n")


def code(value: object) -> str:
    """Untrusted text for inside a Markdown code span (`...`): nothing in a code span is interpreted except the
    backtick that would end it, so backticks and line breaks are removed instead of backslash-escaping (which would
    show the backslashes)."""
    return re.sub(r"\s+", " ", clean(value).replace("`", "")).strip()


# ---------------------------------------------------------------------- resources


@st.cache_resource(show_spinner=False)
def _knowledge(path: str) -> KnowledgeBase:
    return KnowledgeBase.from_directory(path)  # immutable, shared by every session


def settings() -> Settings:
    return Settings.from_env()


def open_lab() -> LabApp:
    """A fresh LabApp for this script run (SQLite connections are not shared between sessions)."""
    s = settings()
    return LabApp.open(s, knowledge=_knowledge(str(s.knowledge_dir)))


@contextmanager
def lab():
    app = open_lab()
    try:
        yield app
    finally:
        app.close()


@st.cache_data(ttl=15, show_spinner=False)
def _cached_model_status(host: str, model: str, _settings: Settings) -> OllamaStatus:
    return check_ollama(_settings)


def model_status(app: LabApp) -> OllamaStatus:
    """The local model's status, re-checked at most every 15 seconds."""
    return _cached_model_status(app.settings.ollama_host, app.settings.ollama_model, app.settings)


def launch_runner(app: LabApp, workflow_ids: Iterable[str]) -> runner.BackgroundRun:
    """Start the existing runner in the background (tests replace this with an in-process run)."""
    return runner.start_background_run(app, workflow_ids)


# ---------------------------------------------------------------------- one action per click


class ActionGuard:
    """Remembers which button renders have been acted on, so a double click cannot act twice."""

    def __init__(self, state: MutableMapping[str, Any]) -> None:
        self.state = state

    def first_use(self, nonce: str) -> bool:
        used = self.state.setdefault("_used_nonces", [])
        if nonce in used:
            return False
        used.append(nonce)
        del used[:-200]
        return True


def flash(kind: str, text: str, details: Iterable[str] = ()) -> None:
    st.session_state.setdefault("_flash", []).append((kind, text, tuple(details)))


def show_flash() -> None:
    for kind, text, details in st.session_state.pop("_flash", []):
        box = {"success": st.success, "error": st.error, "warning": st.warning}.get(kind, st.info)
        box(text + ("\n\n" + "\n\n".join(details) if details else ""))


def _perform(nonce: str, label: str, fn: Callable[[], str | None]) -> None:
    if not ActionGuard(st.session_state).first_use(nonce):
        flash("info", f"{label}: already processed. It was not repeated.")
        return
    try:
        message = fn()
        if message:
            flash("success", message)
    except Refusal as refusal:
        e = explain(refusal.code)
        flash("error", f"Refused ({refusal.code}): {esc(refusal.message)}",
              (f"**Rule:** {e.rule}", f"**Why:** {e.why}", f"**What to do:** {e.next_step}",
               "This refusal was recorded in the audit log."))
    except AccessRefusedError as exc:
        flash("error", f"Refused ({exc.code}): {esc(exc.message)}")
    except IntegrityViolation as exc:
        flash("error", f"Integrity failure on {exc.workflow_id}: nothing was changed.",
              tuple(esc(p) for p in exc.problems[:10]))
    except AppError as exc:
        flash("error", esc(exc.message), (esc(exc.hint),) if exc.hint else ())
    except ControlledError as exc:
        flash("error", esc(str(exc)))
    except Exception as exc:  # noqa: BLE001 - never show arbitrary exception text (it could hold model output)
        flash("error", f"Unexpected error ({type(exc).__name__}). Details are withheld; nothing else was changed.")


def action_button(label: str, key: str, fn: Callable[[], str | None], *, disabled: bool = False,
                  help: str | None = None, primary: bool = False) -> None:  # noqa: A002 - Streamlit's name
    st.button(label, key=key, on_click=_perform, args=(uuid.uuid4().hex, label, fn), disabled=disabled, help=help,
              type="primary" if primary else "secondary")


def form_submit(label: str, fn: Callable[[], str | None], *, disabled: bool = False, primary: bool = True) -> None:
    st.form_submit_button(label, on_click=_perform, args=(uuid.uuid4().hex, label, fn), disabled=disabled,
                          type="primary" if primary else "secondary")


# ---------------------------------------------------------------------- page frame and identity


AGENT_LABELS = {"business": ":material/work: Business Operations Agent",
                "risk": ":material/shield: Risk & Compliance Agent"}


def page_frame(portal: str, subtitle: str, *, theme_key: str = "business") -> None:
    st.set_page_config(page_title=f"{ORG} {portal}", page_icon=":material/policy:", layout="wide")
    theme.apply(theme_key)
    with st.container(key=f"hero-{theme_key}"):
        left, right = st.columns([3, 2], vertical_alignment="center")
        with left:
            st.caption(f"{ORG} · AI Operations Platform")
            st.markdown(f"## {portal}")
            st.caption(f"{subtitle} · {ORG_LONG}, local prototype. All people, documents and data are fictional.")
        with right:
            st.markdown(f":primary-badge[{AGENT_LABELS[theme_key]}] :gray-badge[:material/lock: Local model, no cloud] "
                        ":gray-badge[:material/how_to_reg: People make every decision]")


def sidebar_brand(portal: str) -> None:
    st.sidebar.markdown(f"**{ORG}** · AI Operations Platform")
    st.sidebar.caption(portal)


# The CLI's notice names its --as flag; in a portal the person is chosen with the "Acting as" selector.
PORTAL_IDENTITY_NOTICE = IDENTITY_NOTICE.replace("--as selects", "*Acting as* selects")


def identity_sidebar(app: LabApp, *, roles: Iterable[str], key: str = "acting_as") -> ActingAs:
    """The 'acting as' selector, limited to people whose roles use this portal (the services still decide)."""
    wanted = set(roles)
    members = [m for m in app.staff.members() if wanted & set(m.roles)]
    labels = {m.staff_id: f"{m.staff_id} {m.name} ({', '.join(m.roles)})" + ("" if m.active else " INACTIVE")
              for m in members}
    st.sidebar.divider()
    staff_id = st.sidebar.selectbox("Acting as", list(labels), format_func=labels.__getitem__, key=key)
    st.sidebar.caption(f":material/badge: {PORTAL_IDENTITY_NOTICE}")
    return acting_as(app.staff, staff_id)


def sidebar_status(app: LabApp) -> None:
    status = model_status(app)
    activity = runner.runner_activity(app)
    st.sidebar.divider()
    if status.ready:
        st.sidebar.markdown(":green-badge[Model ready]")
        st.sidebar.caption(f"{esc(status.model)} on local Ollama")
    else:
        st.sidebar.markdown(":red-badge[Model not ready]")
        st.sidebar.caption(esc(status.problem or "The local model cannot be reached."))
    if activity.active:
        st.sidebar.markdown(":blue-badge[Runner working]")
    try:
        shown = app.settings.db_path.relative_to(app.settings.db_path.parents[1])
    except ValueError:  # pragma: no cover - very short paths
        shown = app.settings.db_path
    st.sidebar.caption(f"Database: {esc(shown)}")


# ---------------------------------------------------------------------- badges and explanations


STATE_COLOURS = {"automated": "blue", "human gate": "orange", "needs attention": "red", "closed": "gray"}
# Who the workflow is waiting for, in words: an AI agent, a person, attention, or nobody.
STAGES = {"automated": "AI agent", "human gate": "Human gate", "needs attention": "Needs attention",
          "closed": "Closed"}
STAGE_ICONS = {"automated": ":material/smart_toy:", "human gate": ":material/person:",
               "needs attention": ":material/error:", "closed": ":material/check_circle:"}
# Light tints with dark text (at least 7:1) for the workflow tables.
STAGE_CELLS = {"AI agent": "background-color:#E8EFFF;color:#1E3A8A",
               "Human gate": "background-color:#FEF0C7;color:#7A2E0E",
               "Needs attention": "background-color:#FEE4E2;color:#912018",
               "Closed": "background-color:#F2F4F7;color:#344054"}


def state_badge(app: LabApp, state: str) -> str:
    category = queries.state_category(app.definition, state)
    colour = "green" if state == "approved_for_planning" else STATE_COLOURS.get(category, "gray")
    return f":{colour}-badge[{state}]"


def stage_badge(app: LabApp, state: str) -> str:
    category = queries.state_category(app.definition, state)
    colour = STATE_COLOURS.get(category, "gray")
    return f":{colour}-badge[{STAGE_ICONS.get(category, '')} {STAGES.get(category, category)}]"


def provenance_badge(provenance: queries.Provenance, *, completeness: str | None = None) -> str:
    if provenance.is_fallback:
        reason = f" ({provenance.run.reason_code})" if provenance.run and provenance.run.reason_code else ""
        return f":red-badge[Deterministic fallback{reason}: NOT written by the model]"
    if completeness == "incomplete" or (provenance.run and provenance.run.outcome == "model_incomplete"):
        return ":orange-badge[Incomplete assessment: model output, not packaged for approval]"
    if provenance.produced_by == "model":
        if provenance.run and provenance.run.model:
            return f":green-badge[Ollama model output ({esc(provenance.run.model)})]"
        return ":green-badge[Model output (no agent-run record)]"
    return ":gray-badge[Recorded by the system]"


def show_state(app: LabApp, workflow) -> None:
    st.markdown(f"{stage_badge(app, workflow.state)} {state_badge(app, workflow.state)} revision "
                f"{workflow.revision} · submitted by {esc(workflow.submitted_by)}")
    st.caption(explain_state(workflow.state))


def state_timeline(app: LabApp, workflow_id: str, revision: int) -> None:
    """The states this revision has actually passed through, from the recorded ``state.changed`` events.

    Nothing is inferred or predicted: a state appears only once the workflow engine recorded entering it.
    """
    visited = [(e.data.get("to"), e.occurred_at) for e in app.store.list_events(workflow_id)
               if e.event_type == "state.changed" and e.data.get("revision") == revision and e.data.get("to")]
    if not visited:
        st.caption("No state changes recorded for this revision yet.")
        return
    parts = []
    for number, (state, at) in enumerate(visited):
        current = number == len(visited) - 1
        category = queries.state_category(app.definition, state)
        colour = STATE_COLOURS.get(category, "gray") if current else "gray"
        if state == "approved_for_planning":
            colour = "green"
        parts.append(f":{colour}-badge[{state} · {at[11:16]}]")
    st.markdown(" :gray[:material/arrow_forward:] ".join(parts))
    st.caption("Recorded states of this revision (UTC), oldest first; the last one is the current state.")


def show_next_actions(app: LabApp, workflow) -> None:
    for action in queries.next_actions(app.definition, workflow):
        st.markdown(f"- **{esc(action.action)}**: {esc(action.who)}")


SEVERITY_COLOURS = {"critical": "red", "high": "orange", "medium": "yellow", "low": "gray"}


def severity_badge(severity: str) -> str:
    return f":{SEVERITY_COLOURS.get(severity, 'gray')}-badge[{severity.upper()}]"


# ---------------------------------------------------------------------- workflow selection and tables


def workflow_selector(app: LabApp, summaries: list[queries.WorkflowSummary], *, key: str = "workflow",
                      label: str = "Workflow") -> str | None:
    if not summaries:
        st.info("No workflows here yet.")
        return None
    labels = {s.workflow_id: f"{s.workflow_id} · {clean(s.title)[:60]} · {s.state}" for s in summaries}
    if st.session_state.get(key) in labels:  # chosen earlier, or by a deep link
        return st.selectbox(label, list(labels), format_func=labels.__getitem__, key=key)
    st.session_state.pop(key, None)  # a workflow that is no longer listed here
    return st.selectbox(label, list(labels), index=0, format_func=labels.__getitem__, key=key)


def revision_choice(container, workflow, *, key: str) -> int:
    """Which revision to show. With a single revision there is nothing to choose, so it is stated instead."""
    if workflow.revision == 1:
        container.markdown("**Revision** 1")
        return 1
    return container.selectbox("Revision", list(range(workflow.revision, 0, -1)), key=key)


WORKFLOW_PARAM = re.compile(r"^WF-[0-9]{4,6}$")


def apply_deep_link(pages: dict[str, str], workflow_keys: Iterable[str]) -> None:
    """Open the page and workflow named in the URL (``?page=review&workflow=WF-0001``), once per session.

    The gateway links here from Hermes3D. Only a known page slug and a well-formed workflow ID are
    accepted. A deep link only *selects* what to show; it never acts.
    """
    if st.session_state.get("_deep_link_applied"):
        return
    st.session_state["_deep_link_applied"] = True
    params = st.query_params
    page = pages.get(str(params.get("page", "")).strip().lower())
    if page:
        st.session_state["page"] = page
    workflow = str(params.get("workflow", "")).strip().upper()
    if WORKFLOW_PARAM.fullmatch(workflow):
        for key in workflow_keys:
            st.session_state[key] = workflow


def workflow_table(summaries: list[queries.WorkflowSummary], *, compact: bool = False) -> None:
    """Workflows with a coloured Stage cell. ``compact`` keeps the columns that fit a half-width card."""
    if not summaries:
        st.caption("None.")
        return
    import pandas as pd  # installed with Streamlit; used only to colour the Stage cells

    rows = []
    for s in summaries:
        row = {"Workflow": s.workflow_id, "Stage": STAGES.get(s.category, s.category), "Waiting for": s.waiting_for,
               "Title": clean(s.title)}
        if not compact:
            row |= {"State": s.state, "Rev": s.revision, "Submitter": s.submitted_by,
                    "Updated (UTC)": s.updated_at[:16].replace("T", " ")}
        rows.append(row)
    styled = pd.DataFrame(rows).style.map(lambda value: STAGE_CELLS.get(value, ""), subset=["Stage"])
    st.dataframe(styled, hide_index=True, width="stretch",
                 column_config={"Rev": st.column_config.NumberColumn(width="small")})


# ---------------------------------------------------------------------- runner controls and progress


def _start(app_factory: Callable[[], LabApp], workflow_ids: tuple[str, ...]) -> str:
    app = app_factory()
    try:
        status = model_status(app)
        if not status.ready:
            raise AppError(f"The local model is not ready ({status.problem}). No agent step was started.",
                           hint="start Ollama, then try again; no attempt was used up")
        holder = runner.runner_busy(app.settings.db_path)
        if holder:
            raise AppError(f"A runner is already working on this database ({holder}).",
                           hint="its progress appears below; wait for it to finish")
        started = launch_runner(app, workflow_ids)
        return (f"The runner started in the background (process {started.pid}). Progress below comes from the "
                "events it records; you can leave or reload this page.")
    finally:
        app.close()


def run_controls(app: LabApp, workflow_ids: tuple[str, ...], *, key: str, label: str = "Run the agents") -> None:
    """Start or resume agent work for these workflows through the shared runner (lock, recovery, model check)."""
    status = model_status(app)
    activity = runner.runner_activity(app)
    if activity.interrupted:
        st.warning(f"{len(activity.interrupted)} step attempt(s) were interrupted (their process stopped). Starting "
                   "the runner recovers them: each is recorded as abandoned, counts as one attempt, and the step "
                   "runs again from its stored inputs.")
    disabled, reason = False, None
    if not status.ready:
        disabled, reason = True, f"Local model not ready: {status.problem}"
    elif activity.active:
        disabled, reason = True, "A runner is already working on this database."
    elif not workflow_ids:
        disabled, reason = True, "No workflow is waiting for an agent."
    action_button(label, key, lambda: _start(open_lab, workflow_ids), disabled=disabled, help=reason, primary=True)
    if reason:
        st.caption(esc(reason))


PROGRESS_EVENTS = ("step.", "agent.run", "agent.tool_call", "knowledge.access_denied", "agent.input_sanitised",
                   "state.changed")


def _at(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def progress_view(app: LabApp, workflow_id: str, *, limit: int = 25) -> None:
    """What the runner has actually recorded for this workflow: no estimates, no invented progress."""
    lines = queries.audit_lines(app, workflow_id, types=PROGRESS_EVENTS)
    running = [r for r in app.store.list_step_runs(workflow_id) if r.status == "running"]
    activity = runner.runner_activity(app)
    for run in running:
        agent = queries.AGENT_NAMES.get(queries.STEP_AGENTS.get(run.state, ""), "agent")
        tools = sum(1 for e in app.store.list_events(workflow_id)
                    if e.event_type == "agent.tool_call" and e.data.get("run_id") == run.run_id)
        if activity.active:
            st.info(f"**{run.state}**: the {agent} has been working since {run.started_at[11:19]} UTC "
                    f"(attempt {run.attempt}); {tools} tool call(s) recorded so far.")
        else:
            st.warning(f"**{run.state}** attempt {run.attempt} was interrupted (no runner is active).")
    if not lines:
        st.caption("No agent activity recorded yet.")
        return
    st.dataframe([{"#": e.seq, "Time (UTC)": e.occurred_at[11:19], "Event": e.event_type, "By": e.actor,
                   "Detail": clean(e.summary)} for e in lines[-limit:]], hide_index=True, width="stretch")


def live_progress(app_factory: Callable[[], LabApp], workflow_id: str) -> None:
    """Progress that refreshes itself every few seconds while a runner is active (and only then)."""
    app = app_factory()
    try:
        active = runner.runner_activity(app).active
    finally:
        app.close()

    def body() -> None:
        inner = app_factory()
        try:
            progress_view(inner, workflow_id)
        finally:
            inner.close()

    if active:
        st.fragment(body, run_every=3)()
    else:
        body()


# ---------------------------------------------------------------------- refusals and errors


def show_refusal(code: str, message: str) -> None:
    e = explain(code)
    st.error(f"Refused ({code}): {esc(message)}\n\n**Rule:** {e.rule}\n\n**Why:** {e.why}\n\n"
             f"**What to do:** {e.next_step}")


@contextmanager
def guarded_page():
    """Render a page; show controlled errors as messages and anything else by type only."""
    try:
        yield
    except AppError as exc:
        st.error(esc(exc.message) + (f"\n\n{esc(exc.hint)}" if exc.hint else ""))
    except ControlledError as exc:
        st.error(esc(str(exc)))
    except Exception as exc:  # noqa: BLE001 - never show arbitrary exception text
        st.error(f"Unexpected error ({type(exc).__name__}). Details are withheld because they could contain model "
                 "or document text. Run 'opslab verify' to check the records.")


# ---------------------------------------------------------------------- citations and source text


def citation_line(app: LabApp, output: queries.AgentOutput | None, citation_id: str) -> str:
    label = label_citation(app.knowledge, citation_id)
    status = output.citation_status(citation_id) if output else "not in this step's record"
    mark = ":green[verified]" if status == "verified" else f":red[{status}]"
    title = esc(label.title) if label.title else "*title withheld (confidential)*"
    return f"`{code(citation_id)}` · {label.classification or 'unknown'} · {title} · {mark}"


def source_viewer(app: LabApp, citation_ids: Iterable[str], *, viewer: ActingAs | None, workflow_id: str | None,
                  context_department: str, key: str) -> None:
    """Read cited sections, subject to the department access rules (never confidential across departments)."""
    ids = list(dict.fromkeys(citation_ids))
    if not ids:
        return
    choice = st.selectbox("Read a cited source section", ["(choose a citation)", *ids], key=key)
    if choice == "(choose a citation)":
        return
    try:
        section = read_section(app.knowledge, app.store, choice, viewer=viewer, workflow_id=workflow_id,
                               context_department=context_department)
    except AccessRefusedError as exc:
        st.warning(f"Not shown ({exc.code}): {esc(exc.message)}")
        return
    except AppError as exc:
        st.warning(esc(exc.message))
        return
    st.markdown(f"**{esc(section.document_title)}** > {esc(section.part_title)} > {esc(section.section_title)}")
    st.caption(f"{section.classification} · owner {section.owner_department} · shown on the basis: "
               f"{section.access_basis} · in force from {section.effective_from} · SHA-256 {section.sha256[:16]}...")
    if section.withheld_sentences:
        st.caption(f"{section.withheld_sentences} sentence(s) withheld by the injection filter.")
    st.markdown(f"> {esc(section.text)}")


# ---------------------------------------------------------------------- agent outputs


def render_analysis(app: LabApp, view: queries.FindingsView) -> list[str]:
    output = view.analysis
    if output is None:
        st.info("The Business analysis has not been produced yet.")
        return []
    a = output.content
    st.markdown(provenance_badge(output.provenance) + f" `{output.artifact.artifact_id}`")
    st.markdown(esc(a.summary))
    cited: list[str] = []
    for title, items in (("Operational benefits", a.intended_benefits), ("Drawbacks", a.drawbacks)):
        if items:
            st.markdown(f"**{title}**")
            for item in items:
                st.markdown(f"- {esc(item.statement)}")
                for cid in item.citations:
                    st.markdown(f"    - {citation_line(app, output, cid)}")
                    cited.append(cid)
    for title, items in (("Assumptions", a.assumptions), ("Uncertainties", a.uncertainties),
                         ("Guardrail notes (written by code, not the model)", a.guardrail_notes)):
        if items:
            st.markdown(f"**{title}**")
            for item in items:
                st.markdown(f"- {esc(item)}")
    return cited


def rating_set_by(finding) -> str:
    """Who set a stored severity, for summaries (audit L4): the model, or code raising the model's rating."""
    raised = getattr(finding, "model_severity", None)
    return f"code (raised from {clean(raised)})" if raised else "model"


def findings_rows(view: queries.FindingsView) -> list[dict]:
    assessment = view.assessment.content if view.assessment else None
    if assessment is None:
        return []
    summaries = {c.change_id: c.summary for c in view.proposal.proposed_changes} if view.proposal else {}
    rows = []
    for f in sorted(assessment.findings, key=lambda f: -SEVERITY_ORDER[f.severity]):
        for change in f.affected_change_ids:
            rows.append({"Change": change, "Change summary": clean(summaries.get(change, ""))[:80],
                         "Finding": f.finding_id, "Severity": f.severity, "Rating set by": rating_set_by(f),
                         "Controls": ", ".join(f.control_ids), "Title": clean(f.title)})
    for n in assessment.no_finding_changes:
        rows.append({"Change": n.change_id, "Change summary": clean(summaries.get(n.change_id, ""))[:80],
                     "Finding": "-", "Severity": "none", "Rating set by": "-", "Controls": "-",
                     "Title": "No material weakness (cited)"})
    return sorted(rows, key=lambda r: (r["Change"], r["Finding"]))


EFFECT_NOTE = ("The model's own classification of what the change does to each control. Code checks that each "
               "effect is cited and applies the control-effect clauses of RMP-POLICY 5.1 to it (not its impact "
               "clauses); it does **not** verify that the classification, or the control, is right. Live runs have "
               "produced over-classified effects and false critical ratings.")


def severity_source(finding) -> str:
    """Who set the stored severity: the model's own rating, or code raising it from the model's effects."""
    raised = getattr(finding, "model_severity", None)
    if raised:
        return (f":orange-badge[:material/rule: Severity raised by code from {esc(raised)} (RMP-POLICY 5.1), "
                "based on the model's effect classification]")
    return ":gray-badge[:material/smart_toy: Severity: the model's rating]"


SEVERITY_CELLS = {"critical": "background-color:#FEE4E2;color:#912018;font-weight:600",
                  "high": "background-color:#FFEAD5;color:#93370D;font-weight:600",
                  "medium": "background-color:#FEF7C3;color:#713B12",
                  "low": "background-color:#F2F4F7;color:#344054",
                  "none": "color:#475467"}


def severity_table(rows: list[dict]) -> None:
    """Findings by change, with the severity cell tinted (critical red, high orange, medium amber, low neutral)."""
    import pandas as pd  # installed with Streamlit; used only for the cell tints

    frame = pd.DataFrame(rows)
    st.dataframe(frame.style.map(lambda value: SEVERITY_CELLS.get(value, ""), subset=["Severity"]),
                 hide_index=True, width="stretch", column_config={"Title": st.column_config.TextColumn(width="large")})


def render_finding(app: LabApp, output: queries.AgentOutput, finding) -> list[str]:
    st.markdown(f"{severity_badge(finding.severity)} **{esc(finding.finding_id)} · {esc(finding.title)}**")
    st.markdown(f":blue-badge[:material/smart_toy: Model-generated finding] {severity_source(finding)}")
    st.caption(f"Changes {', '.join(finding.affected_change_ids)} · controls {', '.join(finding.control_ids)}")
    st.markdown(esc(finding.description))
    effects = getattr(finding, "control_effects", ())
    if effects:
        st.markdown("**Control effects as classified by the model** (not verified by code)")
        st.dataframe([{"Change": e.change_id, "Control": e.control_id, "Effect (model)": e.effect,
                       "Basis (model's claim)": e.basis.replace("_", " "), "Rationale (model)": clean(e.rationale),
                       "Citations": ", ".join(e.citations)} for e in effects], hide_index=True, width="stretch")
        st.caption(EFFECT_NOTE)
    st.markdown(f"*Why this severity (the model's judgement):* {esc(finding.severity_rationale)}")
    if finding.evidence:
        st.markdown("**Evidence quotes** (checked word for word against the cited section)")
        for quote in finding.evidence:
            st.markdown(f"> {esc(quote.quote)}\n>\n> `{code(quote.citation_id)}`")
    st.markdown("**Citations**")
    for cid in finding.citations:
        st.markdown(f"- {citation_line(app, output, cid)}")
    if finding.suggested_mitigations:
        st.markdown("**Suggested mitigations** (the model's suggestions)")
        for m in finding.suggested_mitigations:
            st.markdown(f"- {esc(m)}")
    # Every section the finding relies on, its control effects' citations included (audit L3).
    return list(dict.fromkeys([*finding.citations, *(cid for e in effects for cid in e.citations)]))


def render_consultation(app: LabApp, view: queries.FindingsView, *, detail: bool = True) -> list[str]:
    """The Risk consultation as recorded: questions, outcome, findings. Returns the citations shown."""
    if view.request is None:
        st.info("The Risk consultation has not been requested yet.")
        return []
    st.markdown("**Questions sent to Risk** (Q-1 is always added by the workflow)")
    for q in view.request.questions:
        st.markdown(f"- **{esc(q.question_id)}**{' (mandated)' if q.mandated else ''}: {esc(q.question)}")
    if view.response is None:
        st.info("Waiting for the Risk & Compliance Agent.")
        return []
    r = view.response
    colour = {"completed": "green", "incomplete": "orange", "failed": "red"}.get(r.outcome, "gray")
    retries = f" · {view.earlier_consultations} earlier attempt(s) in this revision" if view.earlier_consultations else ""
    st.markdown(f"Consultation outcome :{colour}-badge[{r.outcome.upper()}]{retries}")
    if r.reason:
        st.caption(f"Reason: {esc(r.reason)}")
    if r.outcome != "completed":
        st.warning("An incomplete or failed consultation can never be packaged for approval. The workflow waits in "
                   "risk_consultation_failed until a Risk Reviewer or AI Operator retries it, or it is withdrawn.")
    output = view.assessment
    if output is None:
        return []
    a = output.content
    st.markdown(provenance_badge(output.provenance, completeness=a.completeness)
                + f" completeness **{a.completeness}** `{output.artifact.artifact_id}`")
    st.caption(VERIFICATION_NOTE)
    rows = findings_rows(view)
    if rows:
        severity_table(rows)
    cited: list[str] = []
    if detail:
        for f in sorted(a.findings, key=lambda f: -SEVERITY_ORDER[f.severity]):
            raised = f" (raised by code from {esc(f.model_severity)})" if getattr(f, "model_severity", None) else ""
            with st.expander(f"{esc(f.finding_id)} · {f.severity.upper()}{raised} · {esc(clean(f.title)[:90])}"):
                cited += render_finding(app, output, f)
        if a.no_finding_changes:
            st.markdown("**Changes concluded to have no material weakness**")
            for n in a.no_finding_changes:
                st.markdown(f"- **{esc(n.change_id)}**: {esc(n.rationale)}")
                for cid in n.citations:
                    st.markdown(f"    - {citation_line(app, output, cid)}")
                    cited.append(cid)
        if a.question_responses:
            st.markdown("**Answers to the questions**")
            for qr in a.question_responses:
                refs = f" (findings {', '.join(qr.finding_ids)})" if qr.finding_ids else ""
                st.markdown(f"- **{esc(qr.question_id)}**{refs}: {esc(qr.answer)}")
        uncertain = (("Open questions", a.open_questions), ("Limitations", a.limitations),
                     ("Model suggestions (NOT evidence-backed findings)", a.model_suggestions))
        if any(items for _, items in uncertain):
            with theme.panel("judge", f"uncertain-{output.artifact.artifact_id}"):
                st.markdown(":orange-badge[:material/help: The model's uncertainty: for the reviewer to weigh]")
                for title, items in uncertain:
                    if items:
                        st.markdown(f"**{title}**")
                        for item in items:
                            st.markdown(f"- {esc(item)}")
        if a.guardrail_notes:
            with theme.panel("code", f"guard-{output.artifact.artifact_id}"):
                st.markdown("**Guardrail notes (written by code, not the model)**")
                for item in a.guardrail_notes:
                    st.markdown(f"- {esc(item)}")
    else:
        for f in a.findings:
            cited += list(f.citations)
    return cited


def influence_rows(view: queries.FindingsView) -> list[dict]:
    """How each Risk finding shaped the Business Agent's position on each change."""
    if view.recommendation is None or view.assessment is None:
        return []
    findings = {f.finding_id: f for f in view.assessment.content.findings}
    summaries = {c.change_id: c.summary for c in view.proposal.proposed_changes} if view.proposal else {}
    rows = []
    for c in view.recommendation.content.change_recommendations:
        linked = [findings[i] for i in c.finding_ids if i in findings]
        worst = max((f.severity for f in linked), key=SEVERITY_ORDER.__getitem__, default=None)
        rule = {"critical": "must be redesign or withdraw", "high": "cannot be proceed"}.get(worst or "", "-")
        rows.append({"Change": c.change_id, "Change summary": clean(summaries.get(c.change_id, ""))[:70],
                     "Risk findings": ", ".join(f"{f.finding_id} ({f.severity})" for f in linked) or "none",
                     "Severity rule (code-enforced)": rule, "Business position": c.position,
                     "Rationale": clean(c.rationale)})
    return rows


def render_recommendation(app: LabApp, view: queries.FindingsView) -> list[str]:
    output = view.recommendation
    if output is None:
        st.info("The consolidated recommendation has not been produced yet.")
        return []
    r = output.content
    st.markdown(provenance_badge(output.provenance) + f" `{output.artifact.artifact_id}`")
    st.markdown(esc(r.summary))
    rows = influence_rows(view)
    if rows:
        st.markdown("**How the Risk findings shaped each change**")
        st.dataframe(rows, hide_index=True, width="stretch")
    if r.mitigation_proposals:
        st.markdown("**Response to each Risk finding** (findings are referenced by ID, never reworded)")
        for m in r.mitigation_proposals:
            st.markdown(f"- **{esc(m.finding_id)}**: {esc(m.response)}")
    cited: list[str] = []
    if r.benefits:
        st.markdown("**Benefits**")
        for b in r.benefits:
            st.markdown(f"- {esc(b.statement)}")
            for cid in b.citations:
                st.markdown(f"    - {citation_line(app, output, cid)}")
                cited.append(cid)
    st.markdown(f"**Decision requested from the human Business Approver:** {esc(r.decision_requested)}")
    return cited
