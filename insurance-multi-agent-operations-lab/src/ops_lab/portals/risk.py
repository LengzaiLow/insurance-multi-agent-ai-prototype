"""FMI Risk & Compliance Portal (port 8511): review the Risk Agent's assessments and make the risk decision.

The portal separates two questions:

* **What code verified:** each citation was retrieved by the agent in that step; each quote is
  word for word; each control ID exists and is active; every change in scope is covered.
* **What the reviewer must judge:** whether each control *applies*, whether each severity is
  *right* under RMP-POLICY 5.1, whether a risk is missing, and whether the evidence actually
  supports the finding.

A reviewer checklist covers the second question. Materially wrong control mappings or severities
lead to a recommendation to return the proposal for revision. Accepting with conditions does not
correct the AI assessment, which stays on record unchanged.
"""

from __future__ import annotations

from collections import Counter

import streamlit as st

from ops_lab.app import AppError, LabApp, acting_as, actions, queries
from ops_lab.app.identity import ActingAs
from ops_lab.contracts import SEVERITY_ORDER
from ops_lab.portals import theme, ui

CONTEXT = "risk_compliance"
ROLES = ("risk_reviewer", "ai_operator")
WORKSPACE = "Review workspace"
PAGES = ("Review queue", WORKSPACE, "Failed and incomplete")
DEEP_LINK_PAGES = {
    "queue": "Review queue",
    "review": WORKSPACE,
    "assessment": WORKSPACE,  # the former Assessment page; older links keep working
    "workspace": WORKSPACE,
    "failed": "Failed and incomplete",
}
DEEP_LINK_WORKFLOW_KEYS = ("review_workflow", "failed_workflow")

NOT_CHECKED, CONFIRMED, PROBLEM = "Not checked yet", "Confirmed", "Problem found"
CHECKLIST = (
    ("controls", "Control applicability",
     "Each finding names the control the change actually affects, not just a real, active control (code checks "
     "only that the control exists and is active)."),
    ("severity", "Severity accuracy",
     "Each control effect the model classified (removed, bypassed, materially or partly weakened, not weakened) "
     "is right for the change, and each rating meets RMP-POLICY 5.1 including its impact clauses: critical for a "
     "key control removed or bypassed, or a likely breach of law; high for a key control materially weakened, or "
     "a significant financial, customer or regulatory impact; medium for a partly weakened control, or a "
     "noticeable impact. Code applies only the control-effect clauses, to the model's classifications."),
    ("missing", "Missing risks",
     "No material risk is missing: every change has a fitting finding or a justified, cited no-finding conclusion."),
    ("evidence", "Evidence relevance",
     "The cited passages and quotes actually support each finding (verified means retrieved and verbatim, "
     "not relevant)."),
    ("complete", "Completeness",
     "Every consultation question is answered, and the open questions and limitations are acceptable."),
)
MATERIAL = ("controls", "severity", "missing")
MIN_OVERRIDE_JUSTIFICATION = 20

RETURN_GUIDANCE = (
    "**Why return rather than accept with conditions?** The AI assessment is immutable and pinned by hash. "
    "Conditions are recorded *next to* it, so wrong control IDs or severities would stay in the record that the "
    "Business Approver, the audit trail and every later reader rely on, presented as an accepted assessment. "
    "Conditions are requirements on the *change*, not corrections to the *assessment*. Returning sends the "
    "proposal back: its resubmission gets a new consultation, a new assessment and a new package hash."
)


# ---------------------------------------------------------------------- checklist and decision


def checklist_key(wid: str, sha: str, item: str) -> str:
    return f"chk_{wid}_{sha[:12]}_{item}"


def decision_key(field: str, wid: str, sha: str) -> str:
    """A decision-form widget key scoped to the package hash, like the checklist keys: a decision, rationale,
    condition or confirmation entered for one package never carries over to a different package."""
    return f"rd_{field}_{wid}_{sha[:12]}"


def checklist_state(wid: str, sha: str) -> dict[str, str]:
    return {item: st.session_state.get(checklist_key(wid, sha, item), NOT_CHECKED) for item, _, _ in CHECKLIST}


def checklist_summary(values: dict[str, str]) -> str:
    names = {item: name for item, name, _ in CHECKLIST}
    return "; ".join(f"{names[item].lower()}: {value.lower()}" for item, value in values.items())


def _risk_decide(wid: str, sha: str, staff_id: str) -> str:
    s = st.session_state
    values = checklist_state(wid, sha)
    unchecked = [item for item, value in values.items() if value == NOT_CHECKED]
    if unchecked:
        raise AppError("Complete the reviewer checklist first. Nothing was recorded.")
    if not s.get(decision_key("confirm", wid, sha)):
        raise AppError("Tick the confirmation that you reviewed this package first. Nothing was recorded.")
    decision = s.get(decision_key("decision", wid, sha), "")
    material = [item for item in MATERIAL if values[item] == PROBLEM]
    override = bool(s.get(decision_key("override", wid, sha)))
    justification = (s.get(decision_key("override_reason", wid, sha), "") or "").strip()
    accepting_despite = bool(material) and decision != "return_for_revision"
    if accepting_despite and not override:
        raise AppError("Your checklist records a material problem (control applicability, severity or a missing "
                       "risk). The recommended decision is return_for_revision. To accept anyway, tick the override "
                       "and write your justification; both are recorded. Nothing was recorded.")
    if accepting_despite and len(justification) < MIN_OVERRIDE_JUSTIFICATION:
        raise AppError(f"An override needs a written justification of at least {MIN_OVERRIDE_JUSTIFICATION} "
                       "characters explaining why the problems you recorded do not require a revision. Nothing was "
                       "recorded.")
    own = (s.get(decision_key("rationale", wid, sha), "") or "").strip()
    if len(own) < actions.MIN_RATIONALE_CHARS:
        # Pass the reviewer's own text unchanged, so the Approval Service applies (and records) its
        # missing_rationale rule. The appended checklist must never make an empty rationale pass.
        rationale = own
    else:
        rationale = own + f"\n[Reviewer checklist] {checklist_summary(values)}"
        if accepting_despite:
            rationale += f"\n[Override: accepted despite material checklist problems] {justification}"
    conditions = [line.strip() for line in (s.get(decision_key("conditions", wid, sha), "") or "").splitlines() if line.strip()]
    with ui.lab() as app:
        request = actions.prepare_decision(
            app, wid, actor=acting_as(app.staff, staff_id), checkpoint="risk_review", decision=decision,
            rationale=rationale, package=sha, conditions=conditions)  # the hash that was on screen
        result = actions.decide(app, request)
    return f"Recorded {result.approval.approval_id}: risk review '{decision}'. {wid} is now {result.workflow.state}."


def _retry(wid: str, staff_id: str) -> str:
    reason = st.session_state.get(f"risk_retry_reason_{wid}", "")
    with ui.lab() as app:
        record = actions.retry(app, wid, acting_as(app.staff, staff_id), reason)
    return f"Retry recorded: {wid} is back in {record.state}. Run the consultation to continue."


# ---------------------------------------------------------------------- pages


def _open_in_workspace(wid: str) -> None:
    """Navigation only: show this workflow in the review workspace. Nothing is recorded."""
    st.session_state["page"] = WORKSPACE
    st.session_state["review_workflow"] = wid


def queue_page(app: LabApp, me: ActingAs) -> None:
    summaries = queries.list_workflows(app)
    awaiting = [s for s in summaries if s.state == "awaiting_risk_review"]
    failed = [s for s in summaries if s.state == "risk_consultation_failed"]
    working = [s for s in summaries if s.category == "automated"]
    theme.section("Overview", "Live counts read from the workflow store. Nothing on this page is estimated.")
    cols = st.columns(4)
    cols[0].metric("Awaiting Risk review", len(awaiting), border=True)
    cols[1].metric("Failed or incomplete consultations", len(failed), border=True)
    cols[2].metric("With the agents", len(working), border=True)
    cols[3].metric("All workflows", len(summaries), border=True)
    mine = [s for s in awaiting if not queries.advisory_eligibility(
        app, app.store.require_workflow(s.workflow_id), "risk_review", me)]
    left, right = st.columns([3, 2], gap="medium")
    with left, theme.card("my-reviews"):
        st.subheader(f"Waiting for your review ({len(mine)})")
        ui.workflow_table(mine, compact=True)
        if mine:
            st.button(f"Open {mine[0].workflow_id} in the review workspace", key="open_next_review",
                      icon=":material/arrow_forward:", on_click=_open_in_workspace, args=(mine[0].workflow_id,))
        if len(mine) < len(awaiting):
            st.caption(f"{len(awaiting) - len(mine)} other package(s) await review, but the advisory check says you "
                       "cannot decide them (role or segregation of duties).")
    with right, theme.card("attention"):
        st.subheader(f"Needs attention ({len(failed)})")
        st.caption("Failed or incomplete consultations never reach a reviewer as an approvable package.")
        ui.workflow_table(failed, compact=True)
        pending = tuple(s.workflow_id for s in working)
        ui.run_controls(app, pending, key="risk_run_all", label="Run all pending agent work")
    with theme.card("all-workflows"):
        st.subheader("All workflows")
        ui.workflow_table(summaries)


CODE_CHECKS = (
    "each citation was retrieved by the Risk Agent in this step",
    "each quote appears word for word in its cited section",
    "each control ID exists in the catalogue and is active",
    "every change in scope has a finding or a cited no-finding conclusion",
    # The confidentiality checks on what goes to Business (knowledge.evidence, safety.find_leaks,
    # KnowledgeSession.confidential_figures), stated exactly: they detect copying, not meaning.
    "what goes to Business has no evidence quote from a confidential section, no run of 8 or more words "
    "copied from a confidential section the agent read, and no number of 10 or more that appears only in "
    "confidential sections",
)
JUDGEMENTS = (
    "does each named control actually apply to the change?",
    "are the model's control effects right, and does each rating meet RMP-POLICY 5.1, including the impact "
    "clauses that code does not assess?",
    "is any material risk missing, or any finding spurious?",
    "does the evidence support the finding, not just exist?",
    "does any finding reveal confidential content in other words? Code does not detect paraphrases, short "
    "phrases or figures written in words",
)


def verification_panel() -> None:
    left, right = st.columns(2, gap="medium")
    with left, theme.panel("code", "verified"):
        st.markdown(":green-badge[:material/verified: Checked by code]")
        st.markdown("**Checked by code (evidence verification)**")
        st.markdown("\n".join(f"- {item}" for item in CODE_CHECKS))
    with right, theme.panel("judge", "to-judge"):
        st.markdown(":orange-badge[:material/rate_review: Needs human judgement]")
        st.markdown("**For you to judge (correctness)**")
        st.markdown("\n".join(f"- {item}" for item in JUDGEMENTS))
    st.caption("Passing the code checks does not make an assessment correct. Live runs have produced findings that "
               "passed every check while naming an inapplicable control or a wrong severity, including false "
               "critical ratings. Control effects and the controls named are the model's classification.")


def grouped_views(view: queries.FindingsView) -> None:
    assessment = view.assessment.content if view.assessment else None
    if assessment is None or not assessment.findings:
        return
    with st.expander("Findings grouped by severity and by control"):
        by_severity, by_control = st.tabs(["By severity", "By control"])
        with by_severity:
            for severity in sorted(SEVERITY_ORDER, key=SEVERITY_ORDER.__getitem__, reverse=True):
                found = [f for f in assessment.findings if f.severity == severity]
                if found:
                    st.markdown(f"{ui.severity_badge(severity)} " + ", ".join(
                        f"{f.finding_id} ({', '.join(f.affected_change_ids)}"
                        + (", raised by code" if getattr(f, "model_severity", None) else "") + ")" for f in found))
        with by_control:
            controls: dict[str, list[str]] = {}
            for f in assessment.findings:
                for control in f.control_ids:
                    controls.setdefault(control, []).append(
                        f"{f.finding_id} [{f.severity}] {', '.join(f.affected_change_ids)}")
            st.dataframe([{"Control": c, "Findings": "; ".join(v)} for c, v in sorted(controls.items())],
                         hide_index=True, width="stretch")


def _count(n: int, singular: str, plural: str | None = None) -> str:
    return f"{n} {singular if n == 1 else plural or singular + 's'}"


def assessment_overview(view: queries.FindingsView) -> None:
    """One line of counts taken from the recorded assessment. Counts describe it; they do not grade it."""
    assessment = view.assessment.content if view.assessment else None
    if assessment is None:
        return
    counts = Counter(f.severity for f in assessment.findings)
    badges = " ".join(f":{ui.SEVERITY_COLOURS.get(s, 'gray')}-badge[{counts[s]} {s.upper()}]"
                      for s in sorted(counts, key=SEVERITY_ORDER.__getitem__, reverse=True))
    raised = sum(1 for f in assessment.findings if getattr(f, "model_severity", None))
    uncertain = len(assessment.open_questions) + len(assessment.limitations)
    facts = [f"{_count(len(assessment.findings), 'finding')} {badges}".strip(),
             f"{_count(len(assessment.no_finding_changes), 'change')} with a cited no-finding conclusion"]
    if raised:
        facts.append(f"{_count(raised, 'severity rating')} raised by code from the model's effect classification")
    facts.append(f"{_count(uncertain, 'open question or limitation', 'open questions or limitations')} "
                 "for you to weigh")
    st.markdown("**At a glance:** " + " · ".join(facts))
    st.caption("Counts of what the Risk Agent recorded. They describe the assessment, not whether it is right.")


def proposed_changes(view: queries.FindingsView) -> None:
    """The proposal in the submitter's words, each change beside what the Risk Agent concluded about it."""
    proposal = view.proposal
    if proposal is None:
        st.info("No proposal is recorded for this revision.")
        return
    assessment = view.assessment.content if view.assessment else None
    findings = assessment.findings if assessment else ()
    cleared = {n.change_id for n in assessment.no_finding_changes} if assessment else set()
    st.caption("The proposal as submitted for this revision (the submitter's own text). Beside each change: what the "
               "Risk Agent concluded about it, which is model-generated and for you to judge.")
    st.markdown("**Problem statement**")
    st.markdown(ui.esc(proposal.problem_statement))
    st.markdown("**Proposed changes**")
    for change in proposal.proposed_changes:
        linked = sorted((f for f in findings if change.change_id in f.affected_change_ids),
                        key=lambda f: -SEVERITY_ORDER[f.severity])
        if linked:
            verdict = " ".join(f"{ui.severity_badge(f.severity)} {ui.esc(f.finding_id)}"
                               + (" (raised by code)" if getattr(f, "model_severity", None) else "") for f in linked)
        elif change.change_id in cleared:
            verdict = ":gray-badge[No material weakness: the model's cited conclusion]"
        else:
            verdict = ":gray-badge[No finding or no-finding conclusion recorded]"
        with st.container(border=True):
            st.markdown(f"**{ui.esc(change.change_id)} · {ui.esc(change.summary)}**  \n{verdict}")
            if change.detail:
                st.markdown(ui.esc(change.detail))
    if proposal.expected_benefits:
        st.markdown("**Expected benefits** (as stated by the submitter)")
        for benefit in proposal.expected_benefits:
            st.markdown(f"- {ui.esc(benefit)}")


def _workspace_workflows(app: LabApp) -> list[queries.WorkflowSummary]:
    """Every workflow with a recorded Risk consultation; packages awaiting Risk review first."""
    with_consultation = [s for s in queries.list_workflows(app)
                         if app.store.list_messages(s.workflow_id, message_type="consultation_response")]
    return sorted(with_consultation, key=lambda s: s.state != "awaiting_risk_review")


def _read_only_reason(workflow, revision: int, package_open: bool) -> str:
    if package_open:
        return (f"You are viewing revision {revision}, a historical assessment. The open review package is revision "
                f"{workflow.revision}; select it to record a decision.")
    if workflow.state == "risk_consultation_failed":
        return (f"The consultation for revision {workflow.revision} failed or is incomplete, so it can never be "
                "approved. A Risk Reviewer or AI Operator can retry it on the Failed and incomplete page.")
    return (f"No Risk review package is open for this workflow (it is {workflow.state}). The assessment is shown "
            "for reference only.")


def workspace_page(app: LabApp, me: ActingAs) -> None:
    """One place to read an assessment, weigh it and, when a package is open, record the Risk decision."""
    with theme.card("workspace-head"):
        wid = ui.workflow_selector(app, _workspace_workflows(app), key="review_workflow",
                                   label="Workflow or review package")
        if wid is None:
            return
        workflow = app.store.require_workflow(wid)
        package = queries.checkpoint_view(app, wid, me)
        if package is not None and package.checkpoint.checkpoint != "risk_review":
            package = None  # the open checkpoint is the Business decision: it is not decided here
        st.markdown(f"### {ui.esc(queries.summarise(app, workflow).title)}")
        ui.show_state(app, workflow)
        pick, timeline = st.columns([1, 4], gap="medium", vertical_alignment="center")
        revision = ui.revision_choice(pick, workflow, key=f"risk_rev_{wid}")
        with timeline:
            ui.state_timeline(app, wid, revision)
        decidable = package is not None and revision == workflow.revision
        reason = "" if decidable else _read_only_reason(workflow, revision, package is not None)
        if decidable:
            sha = package.checkpoint.package_sha256
            st.markdown(":primary-badge[:material/gavel: Review package open] **Package awaiting your decision**")
            st.code(sha, language=None)
            st.caption("Everything below is exactly what this hash pins. Your decision is recorded against it; if the "
                       "package changes before you submit, the Approval Service refuses the decision as stale.")
            if package.viewer_problems:
                st.warning("Advisory check: you cannot decide this checkpoint: " + "; ".join(package.viewer_problems)
                           + ". The Approval Service makes the final check.")
        else:
            st.markdown(":gray-badge[:material/visibility: Read-only] " + reason)
    decided = None if decidable else queries.decided_package_findings(app, wid, revision)
    if decidable:
        view, shown_as = package.findings, " Shown exactly as the package pins it."
    elif decided is not None:  # audit L5: the record shows what the reviewer decided on, not later outputs
        view, approval = decided
        shown_as = (f" Shown exactly as the package decided on in {approval.approval_id} pins it (package "
                    f"{approval.reviewed_artifact_sha256[:16]}).")
    else:
        view, shown_as = queries.findings_view(app, wid, revision), " The revision's latest recorded outputs."

    theme.section("1 · Assessment", "What the Risk Agent concluded, what code checked, and what is left for you to "
                  "judge." + shown_as)
    assessment_overview(view)
    verification_panel()
    with theme.card("workspace-assessment"):
        findings_tab, changes_tab, business_tab, sources_tab = st.tabs(
            [":material/fact_check: Findings and evidence", ":material/list_alt: Proposed changes",
             ":material/work: Business recommendation", ":material/menu_book: Cited sources"])
        with findings_tab:
            cited = ui.render_consultation(app, view)
            grouped_views(view)
        with changes_tab:
            proposed_changes(view)
        with business_tab:
            st.caption("The Business Operations Agent's consolidated recommendation (model-generated). It refers to "
                       "the Risk findings by ID and cannot drop or reword them.")
            recommendation_cited = ui.render_recommendation(app, view)
        with sources_tab:
            st.caption("Shown under the Risk & Compliance access rules: Risk documents (including confidential ones "
                       "for Risk staff), shared documents, and restricted Business sections this workflow cites.")
            cited = [*cited, *recommendation_cited]  # the Risk findings' and the Business recommendation's
            if not cited:
                st.info("This assessment cites no source sections.")
            ui.source_viewer(app, cited, viewer=me, workflow_id=wid, context_department=CONTEXT,
                             key=f"risk_src_{wid}_{revision}")

    theme.section("2 · Your review and decision",
                  "Complete the checklist against the assessment above, then record your decision. When you submit, "
                  "the Approval Service checks your role, segregation of duties and the package hash."
                  if decidable else None)
    if decidable:
        decision_panel(me, wid, sha, package.viewer_problems)
    else:
        recorded_decisions(app, wid, revision)
        st.info("No decision can be recorded here. " + reason, icon=":material/visibility:")


def recorded_decisions(app: LabApp, wid: str, revision: int) -> None:
    """The human decisions already recorded on this revision, as the Approval Service stored them."""
    approvals = app.store.list_approvals(wid, revision=revision)
    if not approvals:
        return
    with theme.panel("human", f"recorded-{wid}-{revision}"):
        st.markdown(f":primary-badge[:material/gavel: Human decision] **Decisions recorded for revision {revision}**")
        for a in approvals:
            st.markdown(f"**{ui.esc(a.checkpoint)}** · `{ui.code(a.decision)}` by {ui.esc(a.decider_id)} · "
                        f"{ui.esc(a.decided_at[:16])} UTC · package `{ui.code(a.reviewed_artifact_sha256[:16])}`")
            st.caption(ui.esc(a.rationale))
            for condition in a.conditions:
                st.markdown(f"- Condition: {ui.esc(condition)}")


def decision_panel(me: ActingAs, wid: str, sha: str, problems: tuple[str, ...] = ()) -> None:
    """The reviewer checklist and the Risk decision form for the package with hash ``sha``.

    ``problems`` is the advisory eligibility check for the person acting (role, active, segregation of
    duties). With any problem the submit button is disabled and the reason shown; the Approval Service
    still makes every check itself, for every request that reaches it.
    """
    with theme.panel("human", f"checklist-{wid}"):
        st.markdown(":primary-badge[:material/gavel: Human decision] Your review is recorded with the package hash.")
        st.subheader("Reviewer checklist")
        for item, name, text in CHECKLIST:
            st.radio(f"**{name}**: {text}", [NOT_CHECKED, CONFIRMED, PROBLEM], key=checklist_key(wid, sha, item),
                     horizontal=True)
        values = checklist_state(wid, sha)
        material = [item for item in MATERIAL if values[item] == PROBLEM]
        if material:
            st.error("You recorded a material problem. **Recommended decision: return for revision.**\n\n"
                     + RETURN_GUIDANCE)
        else:
            st.caption(RETURN_GUIDANCE)

        with st.form(f"risk_decision_{wid}_{sha[:12]}", border=False):
            st.radio("Decision", ["accept", "accept_with_conditions", "return_for_revision"],
                     key=decision_key("decision", wid, sha), horizontal=True, index=2 if material else 0)
            st.text_area("Conditions (one per line; only with accept_with_conditions; requirements on the change)",
                         key=decision_key("conditions", wid, sha))
            st.text_area("Rationale (required; recorded with your checklist answers)", key=decision_key("rationale", wid, sha),
                         max_chars=900)
            st.checkbox(f"I reviewed package {sha[:12]}... and completed the checklist", key=decision_key("confirm", wid, sha))
            if material:
                st.checkbox("Override: accept despite the material problems I recorded", key=decision_key("override", wid, sha))
                st.text_area(f"Override justification (required to accept; at least {MIN_OVERRIDE_JUSTIFICATION} "
                             "characters; recorded)", key=decision_key("override_reason", wid, sha), max_chars=250)
            if problems:
                st.warning(f"**{ui.esc(me.staff_id)} cannot record this decision:** "
                           + "; ".join(ui.esc(p) for p in problems) + ". Choose an eligible Risk Reviewer under "
                           "*Acting as* to decide. The Approval Service would refuse the decision anyway.",
                           icon=":material/block:")
            ui.form_submit("Record risk decision", lambda: _risk_decide(wid, sha, me.staff_id), disabled=bool(problems))


def failed_page(app: LabApp, me: ActingAs) -> None:
    failed = queries.list_workflows(app, states=["risk_consultation_failed"])
    working = queries.list_workflows(app, states=["risk_consultation"])
    with theme.panel("alert", "blocked"):
        st.markdown(":red-badge[:material/block: No path to approval]")
        st.caption("A failed or incomplete consultation has no transition to consolidation or to any approval: only "
                   "a retry (Risk Reviewer or AI Operator) or the submitter's withdrawal moves it on.")
    if working:
        with theme.card("waiting-runner"):
            st.markdown(f"**Consultations waiting for the runner** ({len(working)})")
            ui.workflow_table(working)
            ui.run_controls(app, tuple(s.workflow_id for s in working), key="run_consultations",
                            label="Run the pending consultations")
    with theme.card("failed-body"):
        wid = ui.workflow_selector(app, failed, key="failed_workflow", label="Failed or incomplete consultation")
        if wid is None:
            return
        view = queries.findings_view(app, wid)
        ui.render_consultation(app, view, detail=True)
        st.text_input("Reason for the retry (recorded)", key=f"risk_retry_reason_{wid}")
        member = me.member
        allowed = bool(member and member.active and (member.has_role("risk_reviewer")
                                                     or member.has_role("ai_operator")))
        ui.action_button("Retry the consultation", f"risk_retry_{wid}", lambda: _retry(wid, me.staff_id),
                         disabled=not allowed,
                         help=None if allowed else "Only a Risk Reviewer or AI Operator can retry.")


# ---------------------------------------------------------------------- entry point


def main() -> None:
    ui.page_frame("Risk & Compliance Portal", "Review AI risk assessments and record the human risk decision",
                  theme_key="risk")
    ui.apply_deep_link(DEEP_LINK_PAGES, DEEP_LINK_WORKFLOW_KEYS)
    with ui.guarded_page(), ui.lab() as app:
        ui.sidebar_brand("Risk & Compliance Portal")
        page = st.sidebar.radio("Navigate", PAGES, key="page")
        me = ui.identity_sidebar(app, roles=ROLES)
        ui.sidebar_status(app)
        ui.show_flash()
        {"Review queue": queue_page, WORKSPACE: workspace_page, "Failed and incomplete": failed_page}[page](app, me)
