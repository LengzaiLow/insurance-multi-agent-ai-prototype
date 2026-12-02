"""FMI Business Operations Portal (port 8510): submit proposals, follow them, and make the business decision.

Every value shown is read back from the workflow store. Actions go through ``ops_lab.app``:
``actions`` (WorkflowService / ApprovalService) and ``runner`` (the shared, locked runner).
Source documents are shown in the Business Operations context, so confidential Risk text is
never displayed here, whoever is acting.
"""

from __future__ import annotations

from typing import Any

import streamlit as st

from ops_lab.app import AppError, InputError, LabApp, acting_as, actions, queries
from ops_lab.app.identity import ActingAs
from ops_lab.app.proposals import sample_proposals
from ops_lab.contracts import ProcessChangeProposal
from ops_lab.portals import theme, ui

CONTEXT = "business_operations"
ROLES = ("business_manager", "business_approver", "ai_operator")
PAGES = ("Dashboard", "Submit a proposal", "Workflow details", "Decisions and actions")
DEEP_LINK_PAGES = {
    "dashboard": "Dashboard",
    "submit": "Submit a proposal",
    "details": "Workflow details",
    "decisions": "Decisions and actions",
}
DEEP_LINK_WORKFLOW_KEYS = ("workflow",)
BUSINESS_RETRY_STATES = ("business_analysis_failed", "business_consolidation_failed")


# ---------------------------------------------------------------------- proposal form helpers


def proposal_fields(proposal: ProcessChangeProposal | None) -> dict[str, str]:
    if proposal is None:
        return {"title": "", "problem": "", "changes": "", "benefits": ""}
    changes = "\n".join(c.summary + (f" -- {c.detail}" if c.detail else "") for c in proposal.proposed_changes)
    return {"title": proposal.title, "problem": proposal.problem_statement, "changes": changes,
            "benefits": "\n".join(proposal.expected_benefits)}


def proposal_data(title: str, problem: str, changes: str, benefits: str) -> dict[str, Any]:
    """Form text -> proposal data. One change per line, with an optional detail after ' -- '."""
    lines = [line.strip() for line in (changes or "").splitlines() if line.strip()]
    if not lines:
        raise InputError("enter at least one proposed change (one per line)")
    proposed = []
    for number, line in enumerate(lines, start=1):
        summary, _, detail = line.partition(" -- ")
        proposed.append({"change_id": f"CHG-{number}", "summary": summary.strip(), "detail": detail.strip() or None})
    return {
        "title": (title or "").strip(), "process_area": "motor_claims_intake",
        "problem_statement": (problem or "").strip(), "proposed_changes": proposed,
        "expected_benefits": [b.strip() for b in (benefits or "").splitlines() if b.strip()],
    }


def proposal_form(prefix: str, defaults: dict[str, str]) -> None:
    st.text_input("Title", value=defaults["title"], key=f"{prefix}_title", max_chars=300)
    st.text_area("Problem statement (with evidence)", value=defaults["problem"], key=f"{prefix}_problem",
                 height=120, max_chars=6000)
    st.text_area("Proposed changes: one per line; an optional detail may follow ' -- '", value=defaults["changes"],
                 key=f"{prefix}_changes", height=170)
    st.text_area("Expected benefits: one per line", value=defaults["benefits"], key=f"{prefix}_benefits", height=80)


def _form_values(prefix: str) -> dict[str, Any]:
    s = st.session_state
    return proposal_data(s.get(f"{prefix}_title", ""), s.get(f"{prefix}_problem", ""),
                         s.get(f"{prefix}_changes", ""), s.get(f"{prefix}_benefits", ""))


# ---------------------------------------------------------------------- callbacks (each runs once per click)


def _actor(staff_id: str, app: LabApp) -> ActingAs:
    return acting_as(app.staff, staff_id)


def _submit(prefix: str, staff_id: str) -> str:
    with ui.lab() as app:
        result = actions.submit_data(app, _form_values(prefix), _actor(staff_id, app))
    st.session_state["last_submitted"] = result.workflow.workflow_id
    st.session_state["workflow"] = result.workflow.workflow_id
    notes = "".join(f" Safety filter: {note}; the agents will not see that text." for note in result.withheld)
    return (f"Submitted {result.workflow.workflow_id} (revision 1): '{ui.esc(result.proposal.title)}'. The Business "
            f"Operations Agent analyses it when the runner runs.{ui.esc(notes)}")


def _resubmit(workflow_id: str, prefix: str, staff_id: str) -> str:
    with ui.lab() as app:
        result = actions.resubmit_data(app, workflow_id, _form_values(prefix), _actor(staff_id, app))
    return f"Resubmitted {workflow_id} as revision {result.workflow.revision}. Run the agents to analyse it."


def _withdraw(workflow_id: str, staff_id: str) -> str:
    reason = st.session_state.get(f"withdraw_reason_{workflow_id}", "")
    with ui.lab() as app:
        record = actions.withdraw(app, workflow_id, _actor(staff_id, app), reason)
    return f"{workflow_id} is now {record.state}. Its records are kept and cannot change."


def _retry(workflow_id: str, staff_id: str) -> str:
    reason = st.session_state.get(f"retry_reason_{workflow_id}", "")
    with ui.lab() as app:
        record = actions.retry(app, workflow_id, _actor(staff_id, app), reason)
    return f"Retry recorded: {workflow_id} is back in {record.state}. Run the agents to continue."


def decision_key(field: str, wid: str, sha: str) -> str:
    """A decision-form widget key scoped to the package hash: nothing entered for one package carries over to
    a different package."""
    return f"bd_{field}_{wid}_{sha[:12]}"


def _business_decide(workflow_id: str, sha: str, staff_id: str) -> str:
    s = st.session_state
    if not s.get(decision_key("confirm", workflow_id, sha)):
        raise AppError("Tick the confirmation that you reviewed this package first. Nothing was recorded.")
    with ui.lab() as app:
        request = actions.prepare_decision(
            app, workflow_id, actor=_actor(staff_id, app), checkpoint="business_decision",
            decision=s.get(decision_key("decision", workflow_id, sha), ""),
            rationale=s.get(decision_key("rationale", workflow_id, sha), ""),
            package=sha)  # the hash of the package that was on screen, not whatever is current now
        result = actions.decide(app, request)
    return (f"Recorded {result.approval.approval_id}: business decision '{request.decision}'. {workflow_id} is now "
            f"{result.workflow.state}.")


# ---------------------------------------------------------------------- pages


WORKFLOW_STEPS = (
    ":blue-badge[:material/smart_toy: AI agent] The **Business Operations Agent** analyses the proposal, citing "
    "the procedures it retrieved.",
    ":blue-badge[:material/smart_toy: AI agent] The **Risk & Compliance Agent** is consulted. Code makes this step "
    "mandatory; the agent cannot skip it.",
    ":blue-badge[:material/smart_toy: AI agent] The Business Operations Agent consolidates the Risk findings, "
    "referencing each by ID without rewording it.",
    ":orange-badge[:material/person: Human gate] A **Risk Reviewer** checks the assessment and decides.",
    ":orange-badge[:material/person: Human gate] A **Business Approver**, never the same person, makes the "
    "business decision.",
)


def dashboard(app: LabApp, me: ActingAs) -> None:
    summaries = queries.list_workflows(app)
    counts = {c: sum(1 for s in summaries if s.category == c) for c in ("automated", "human gate", "needs attention",
                                                                         "closed")}
    theme.section("Overview", "Live counts read from the workflow store. Nothing on this page is estimated.")
    cols = st.columns(5)
    cols[0].metric("With the agents", counts["automated"], border=True)
    cols[1].metric("Awaiting Risk review", sum(s.state == "awaiting_risk_review" for s in summaries), border=True)
    cols[2].metric("Awaiting business decision", sum(s.state == "awaiting_business_decision" for s in summaries),
                   border=True)
    cols[3].metric("Needs attention", counts["needs attention"], border=True)
    cols[4].metric("Closed", counts["closed"], border=True)

    left, right = st.columns([3, 2], gap="medium")
    with left, theme.card("your-work"):
        theme.section("Your work")
        mine = [s for s in summaries if s.submitted_by == me.staff_id]
        st.markdown(f"**Proposals you submitted** ({len(mine)})")
        ui.workflow_table(mine, compact=True)
        if me.member and me.member.has_role("business_approver"):
            waiting = [s for s in summaries if s.state == "awaiting_business_decision"
                       and not queries.advisory_eligibility(app, app.store.require_workflow(s.workflow_id),
                                                            "business_decision", me)]
            st.markdown(f"**Waiting for your business decision** ({len(waiting)})")
            ui.workflow_table(waiting, compact=True)
    with right, theme.card("agent-work"):
        theme.section("Agent work")
        pending = tuple(s.workflow_id for s in summaries if s.category == "automated")
        st.caption(f"{len(pending)} workflow(s) waiting for an agent. The runner works through them one step at a "
                   "time with the local model; progress appears on each workflow's page.")
        ui.run_controls(app, pending, key="run_all", label="Run all pending agent work")
        st.markdown(":blue-badge[:material/smart_toy: AI agent] :orange-badge[:material/person: Human gate] "
                    ":red-badge[:material/error: Needs attention] :gray-badge[:material/check_circle: Closed]")
        st.caption("Each workflow's stage says who it is waiting for. Agents never decide: every decision is made "
                   "by a person at a human gate.")

    with theme.card("all-workflows"):
        theme.section("All workflows")
        ui.workflow_table(summaries)


def submit_page(app: LabApp, me: ActingAs) -> None:
    templates = sample_proposals()
    options = [*templates, "Blank proposal"]
    allowed = bool(me.member and me.member.active and me.member.has_role("business_manager"))
    left, right = st.columns([3, 2], gap="medium")
    with left, theme.card("submit"):
        theme.section("Submit a process-improvement proposal")
        choice = st.selectbox("Start from", options, key="template",
                              format_func=lambda o: o if o == "Blank proposal" else f"{o}: {templates[o].title}")
        st.caption(f"You submit as {ui.esc(me.describe())}. The process area is motor claims intake.")
        if not allowed:
            st.info("Only an active Business Manager can submit a proposal. Choose a Business Manager under "
                    "'Acting as' (for example STF-001 or STF-006).")
        prefix = f"new_{choice}"
        with st.form(f"submit_form_{choice}", border=False):
            proposal_form(prefix, proposal_fields(templates.get(choice)))
            ui.form_submit("Submit proposal", lambda: _submit(prefix, me.staff_id), disabled=not allowed)
        last = st.session_state.get("last_submitted")
        if last and app.store.get_workflow(last) is not None:
            workflow = app.store.require_workflow(last)
            st.success(f"Your latest submission: {last} ({workflow.state}).")
            if workflow.state in app.definition.automated_states:
                ui.run_controls(app, (last,), key=f"run_new_{last}", label=f"Start the AI analysis of {last}")
    with right, theme.card("next-steps"):
        theme.section("What happens after you submit")
        for number, step in enumerate(WORKFLOW_STEPS, start=1):
            st.markdown(f"{number}. {step}")
        st.caption("A failed or incomplete agent step stops the workflow until a person retries or withdraws it. "
                   "There is no path around the two human gates.")


def details_page(app: LabApp, me: ActingAs) -> None:
    with theme.card("details-head"):
        wid = ui.workflow_selector(app, queries.list_workflows(app))
        if wid is None:
            return
        workflow = app.store.require_workflow(wid)
        summary = queries.summarise(app, workflow)
        st.markdown(f"### {ui.esc(summary.title)}")
        ui.show_state(app, workflow)
        pick, timeline = st.columns([1, 4], gap="medium", vertical_alignment="center")
        revision = ui.revision_choice(pick, workflow, key=f"rev_{wid}")
        with timeline:
            ui.state_timeline(app, wid, revision)
    view = queries.findings_view(app, wid, revision)
    with theme.card("details-body"):
        _details_tabs(app, me, wid, workflow, revision, view)


def _details_tabs(app: LabApp, me: ActingAs, wid: str, workflow, revision: int, view) -> None:
    tabs = st.tabs(["Progress", "Business analysis", "Risk consultation", "Recommendation", "Sources", "Messages"])
    with tabs[0]:
        st.markdown("**Next**")
        ui.show_next_actions(app, workflow)
        if workflow.state in app.definition.automated_states:
            ui.run_controls(app, (wid,), key=f"run_{wid}")
        ui.live_progress(ui.open_lab, wid)
    with tabs[1]:
        cited = ui.render_analysis(app, view)
    with tabs[2]:
        st.caption("The Risk & Compliance Agent's results as returned to Business. Findings are referenced by ID and "
                   "never reworded by the Business Agent.")
        cited_risk = ui.render_consultation(app, view)
    with tabs[3]:
        cited_rec = ui.render_recommendation(app, view)
    with tabs[4]:
        st.caption("Source text is shown under the Business Operations access rules: shared documents, Business "
                   "documents, and restricted Risk sections that this workflow's outputs cite (for its participants). "
                   "Confidential Risk documents are never shown in this portal.")
        ui.source_viewer(app, [*cited, *cited_risk, *cited_rec], viewer=me, workflow_id=wid,
                         context_department=CONTEXT, key=f"src_{wid}_{revision}")
    with tabs[5]:
        for m in queries.message_lines(app, wid):
            st.markdown(f"`#{m.seq}` rev {m.revision} **{m.message_type}** · {m.sender} -> {m.recipient}")
            for line in m.details:
                st.caption(ui.esc(line))


def decisions_page(app: LabApp, me: ActingAs) -> None:
    with theme.card("decisions-head"):
        wid = ui.workflow_selector(app, queries.list_workflows(app))
        if wid is None:
            return
        workflow = app.store.require_workflow(wid)
        st.markdown(f"### {ui.esc(queries.summarise(app, workflow).title)}")
        ui.show_state(app, workflow)
    state = workflow.state
    if state == "awaiting_business_decision":
        business_decision(app, me, wid)
    elif state == "returned_for_revision":
        resubmit_panel(app, me, workflow)
    elif state in BUSINESS_RETRY_STATES:
        retry_panel(app, me, workflow)
    elif state == "risk_consultation_failed":
        st.info("The Risk consultation failed or was incomplete. A Risk Reviewer or AI Operator can retry it in the "
                "Risk & Compliance Portal. There is no path from here to an approval.")
    elif state == "awaiting_risk_review":
        st.info("Waiting for the human Risk review in the Risk & Compliance Portal.")
    elif state in app.definition.automated_states:
        ui.run_controls(app, (wid,), key=f"run_dec_{wid}")
    if state in {t.source for t in app.definition.transitions if t.action == "withdraw"}:
        withdraw_panel(me, workflow)


def business_decision(app: LabApp, me: ActingAs, wid: str) -> None:
    view = queries.checkpoint_view(app, wid, me)
    if view is None:
        st.warning("No business decision package is open for this workflow.")
        return
    sha = view.checkpoint.package_sha256
    dp = view.decision_package
    st.markdown("**Package awaiting your decision**")
    st.code(sha, language=None)
    st.caption("Your decision is recorded against this exact SHA-256. If the package changes before you submit, the "
               "Approval Service refuses the decision as stale and you review the new package.")
    if dp is not None:
        st.markdown(f"**Risk decision carried by this package:** `{dp.risk_decision}` by {ui.esc(dp.risk_reviewer_id)}")
        for condition in dp.risk_conditions:
            st.markdown(f"- Condition: {ui.esc(condition)}")
        if view.risk_approval is not None:
            st.caption(f"Risk rationale: {ui.esc(view.risk_approval.rationale)}")
    with st.expander("Risk findings in this package", expanded=False):
        ui.render_consultation(app, view.findings, detail=False)
    with st.expander("Consolidated recommendation in this package", expanded=True):
        ui.render_recommendation(app, view.findings)
    if view.viewer_problems:
        st.warning("Advisory check: you cannot decide this checkpoint: " + "; ".join(view.viewer_problems)
                   + ". The Approval Service makes the final check.")
    with theme.panel("human", f"bd-{wid}"):
        st.markdown(":primary-badge[:material/gavel: Human decision] **Your business decision**")
        with st.form(f"business_decision_{wid}_{sha[:12]}", border=False):
            st.radio("Decision", ["approve", "reject", "return_for_revision"], key=decision_key("decision", wid, sha),
                     horizontal=True)
            st.text_area("Rationale (recorded)", key=decision_key("rationale", wid, sha), max_chars=1500)
            st.checkbox(f"I reviewed package {sha[:12]}... including the Risk decision and its conditions",
                        key=decision_key("confirm", wid, sha))
            # Final audit, N4: like the Risk portal, an ineligible person (by the same rules the Approval Service
            # applies: role, active, segregation of duties) gets a disabled button and the reason. The service
            # still checks every request that reaches it.
            if view.viewer_problems:
                st.warning(f"**{ui.esc(me.staff_id)} cannot record this decision:** "
                           + "; ".join(ui.esc(p) for p in view.viewer_problems) + ". Choose an eligible Business "
                           "Approver under *Acting as* to decide. The Approval Service would refuse the decision "
                           "anyway.", icon=":material/block:")
            ui.form_submit("Record business decision", lambda: _business_decide(wid, sha, me.staff_id),
                           disabled=bool(view.viewer_problems))


def resubmit_panel(app: LabApp, me: ActingAs, workflow) -> None:
    wid = workflow.workflow_id
    approvals = [a for a in app.store.list_approvals(wid, revision=workflow.revision)
                 if a.decision == "return_for_revision"]
    if approvals:
        st.warning(f"Returned at {approvals[-1].checkpoint} by {ui.esc(approvals[-1].decider_id)}: "
                   f"{ui.esc(approvals[-1].rationale)}")
    current = app.store.list_artifacts(wid, revision=workflow.revision, kind="proposal")[-1].content
    st.markdown("**Revise and resubmit** (only the original submitter may)")
    prefix = f"revise_{wid}_{workflow.revision}"
    with st.form(f"resubmit_form_{wid}_{workflow.revision}"):
        proposal_form(prefix, proposal_fields(current))
        ui.form_submit(f"Resubmit as revision {workflow.revision + 1}", lambda: _resubmit(wid, prefix, me.staff_id),
                       disabled=me.staff_id != workflow.submitted_by)
    if me.staff_id != workflow.submitted_by:
        st.caption(f"Only the submitter ({ui.esc(workflow.submitted_by)}) can resubmit.")


def retry_panel(app: LabApp, me: ActingAs, workflow) -> None:
    wid = workflow.workflow_id
    errors = [r.error for r in app.store.list_step_runs(wid) if r.error and r.state == workflow.state.replace(
        "_failed", "")]
    if errors:
        st.warning(f"Last error (audit-safe): {ui.esc(errors[-1])}")
    st.text_input("Reason for the retry (recorded)", key=f"retry_reason_{wid}")
    allowed = bool(me.member and me.member.has_role("ai_operator"))
    ui.action_button("Retry the failed step", f"retry_{wid}", lambda: _retry(wid, me.staff_id), disabled=not allowed,
                     help=None if allowed else "Only an AI Operator can retry a failed Business step.")


def withdraw_panel(me: ActingAs, workflow) -> None:
    wid = workflow.workflow_id
    with st.expander("Withdraw this proposal (submitter only)"):
        st.text_input("Reason (recorded)", key=f"withdraw_reason_{wid}")
        ui.action_button("Withdraw", f"withdraw_{wid}", lambda: _withdraw(wid, me.staff_id),
                         disabled=me.staff_id != workflow.submitted_by)


# ---------------------------------------------------------------------- entry point


def main() -> None:
    ui.page_frame("Business Operations Portal", "Submit and follow process-change proposals", theme_key="business")
    ui.apply_deep_link(DEEP_LINK_PAGES, DEEP_LINK_WORKFLOW_KEYS)
    with ui.guarded_page(), ui.lab() as app:
        ui.sidebar_brand("Business Operations Portal")
        page = st.sidebar.radio("Navigate", PAGES, key="page")
        me = ui.identity_sidebar(app, roles=ROLES)
        ui.sidebar_status(app)
        ui.show_flash()
        {"Dashboard": dashboard, "Submit a proposal": submit_page, "Workflow details": details_page,
         "Decisions and actions": decisions_page}[page](app, me)
