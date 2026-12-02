"""The Risk & Compliance Portal (port 8511), driven headlessly with Streamlit's AppTest."""

from __future__ import annotations

import pytest
from fakes import (
    DEFAULT_FINDINGS,
    ScriptedBusinessAgent,
    ScriptedRiskAgent,
    assessment_for,
    failed,
    faithful_consolidation,
    incomplete,
)
from portal_harness import PRP2, RISK, PortalLab, button, check, plain, text

from ops_lab.agents.ports import RiskConsultationCompleted
from ops_lab.app import acting_as, actions
from ops_lab.contracts import ControlEffect, EvidencedStatement, RiskFinding
from ops_lab.portals.risk import CHECKLIST, CONFIRMED, PROBLEM, checklist_key, decision_key
from ops_lab.portals.ui import esc as ui_esc
from ops_lab.workflows import Refusal

pytestmark = pytest.mark.integration

PAGES = ("Review queue", "Review workspace", "Failed and incomplete")
CONFIDENTIAL = "RCS-FRAUD-IND@2026.1#2.2"


@pytest.fixture
def lab(tmp_path, monkeypatch) -> PortalLab:
    return PortalLab(tmp_path / "var" / "opslab.db", monkeypatch)


def review(lab, acting: str = "STF-003"):
    return lab.portal(RISK, acting=acting, page="Review workspace", workflow="WF-0001",
                      workflow_key="review_workflow")


def fill(at, sha: str, *, problems=(), decision="accept", conditions="", confirm=True, override=False,
         rationale="Findings, controls and severities checked against the guidance.", justification=None):
    for item, _, _ in CHECKLIST:
        at.radio(key=checklist_key("WF-0001", sha, item)).set_value(PROBLEM if item in problems else CONFIRMED)
    at.run()
    at.radio(key=decision_key("decision", "WF-0001", sha)).set_value(decision)
    at.text_area(key=decision_key("conditions", "WF-0001", sha)).input(conditions)
    at.text_area(key=decision_key("rationale", "WF-0001", sha)).input(rationale)
    if confirm:
        at.checkbox(key=decision_key("confirm", "WF-0001", sha)).check()
    if override:
        at.checkbox(key=decision_key("override", "WF-0001", sha)).check()
    if justification is not None:
        at.text_area(key=decision_key("override_reason", "WF-0001", sha)).input(justification)
    button(at, "Record risk decision").click().run()
    check(at)
    return at


# ====================================================================== navigation and rendering


@pytest.mark.parametrize("acting", ["STF-003", "STF-004", "STF-005", "STF-007"])
def test_every_page_renders_for_every_risk_identity(lab, acting) -> None:
    lab.at_risk_review()
    at = lab.portal(RISK, acting=acting)
    for page in PAGES:
        at.sidebar.radio(key="page").set_value(page).run()
        check(at)
    assert "not authentication" in "\n".join(str(c.value) for c in at.sidebar.caption)


def test_the_queue_shows_what_needs_review_and_attention(lab) -> None:
    lab.at_risk_review()
    lab.risk = ScriptedRiskAgent([incomplete])
    lab.submit()
    lab.run()
    at = lab.portal(RISK, acting="STF-003", page="Review queue")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Awaiting Risk review"] == "1" and metrics["Failed or incomplete consultations"] == "1"
    assert "Waiting for your review (1)" in plain(text(at))
    operator = lab.portal(RISK, acting="STF-005", page="Review queue")
    assert "Waiting for your review (0)" in plain(text(operator))  # an AI Operator cannot decide


def test_the_assessment_separates_verification_from_judgement(lab) -> None:
    lab.at_risk_review()
    at = lab.portal(RISK, acting="STF-003", page="Review workspace", workflow="WF-0001", workflow_key="review_workflow")
    page = plain(text(at))
    assert "Checked by code (evidence verification)" in page and "For you to judge (correctness)" in page
    assert "Passing the code checks does not make an assessment correct" in page
    assert "RF-2 · Identity re-verification removed" in page and ":red-badge[CRITICAL]" in page
    tables = [d.value for d in at.dataframe]
    assert any("Change" in t.columns and "CHG-4" in set(t["Change"]) for t in tables)  # organised by change
    assert any("Control" in t.columns and "CTL-INTAKE-01" in set(t["Control"]) for t in tables)  # by control


def test_risk_staff_can_read_confidential_sources_but_others_cannot(lab) -> None:
    def with_confidential(request):
        finding = RiskFinding(**{**DEFAULT_FINDINGS[0].model_dump(),
                                 "citations": ("RCS-FRAUD@2026.1#4.2", CONFIDENTIAL)})
        return RiskConsultationCompleted(assessment=assessment_for(request, findings=(finding, *DEFAULT_FINDINGS[1:])))

    lab.risk = ScriptedRiskAgent([with_confidential])
    lab.at_risk_review()
    officer = lab.portal(RISK, acting="STF-003", page="Review workspace", workflow="WF-0001", workflow_key="review_workflow")
    officer.selectbox(key="risk_src_WF-0001_1").set_value(CONFIDENTIAL).run()
    assert "shown on the basis: department" in plain(text(officer))
    operator = lab.portal(RISK, acting="STF-005", page="Review workspace", workflow="WF-0001", workflow_key="review_workflow")
    operator.selectbox(key="risk_src_WF-0001_1").set_value(CONFIDENTIAL).run()
    assert "Not shown (confidential)" in plain(text(operator))
    assert "65 or more" not in plain(text(operator))


# ====================================================================== the reviewer checklist and decision


def test_an_accepted_review_records_the_checklist_in_the_rationale(lab) -> None:
    lab.at_risk_review()
    sha = lab.package_sha()
    at = fill(review(lab), sha, decision="accept_with_conditions", conditions="Keep the 30-day verification period")
    assert lab.state() == "awaiting_business_decision" and "Recorded APR-" in plain(text(at))
    with lab.app() as app:
        [approval] = app.store.list_approvals("WF-0001")
    assert approval.reviewed_artifact_sha256 == sha
    assert approval.conditions == ("Keep the 30-day verification period",)
    assert "[Reviewer checklist] control applicability: confirmed" in approval.rationale


def test_the_checklist_must_be_completed_and_the_package_confirmed(lab) -> None:
    lab.at_risk_review()
    at = review(lab)
    button(at, "Record risk decision").click().run()
    assert "Complete the reviewer checklist first" in plain(text(at))
    fill(at, lab.package_sha(), confirm=False)
    assert "Tick the confirmation" in plain(text(at))
    assert lab.state() == "awaiting_risk_review" and lab.count("approval.refused") == 0


@pytest.mark.parametrize("problem", ["controls", "severity", "missing"])
def test_material_problems_recommend_return_for_revision(lab, problem) -> None:
    lab.at_risk_review()
    sha = lab.package_sha()
    at = review(lab)
    at.radio(key=checklist_key("WF-0001", sha, problem)).set_value(PROBLEM).run()
    page = plain(text(at))
    assert "Recommended decision: return for revision" in page
    assert "Conditions are requirements on the *change*, not corrections to the *assessment*" in page
    fill(at, sha, problems=(problem,), decision="accept_with_conditions", conditions="Fix the control mapping")
    assert "The recommended decision is return_for_revision" in plain(text(at))
    assert lab.state() == "awaiting_risk_review"  # not accepted without an explicit override
    fill(at, sha, problems=(problem,), decision="return_for_revision",
         rationale="RF-1 names CTL-FRAUD-02 but CHG-1 affects CTL-INTAKE-01.")
    assert lab.state() == "returned_for_revision"


def test_an_override_is_explicit_justified_recorded_and_still_goes_through_the_service(lab) -> None:
    lab.at_risk_review()
    sha = lab.package_sha()
    at = fill(review(lab), sha, problems=("severity",), decision="accept", override=True)
    assert "needs a written justification" in plain(text(at))  # the tick alone is not enough
    fill(at, sha, problems=("severity",), decision="accept", override=True, justification="too short")
    assert lab.state() == "awaiting_risk_review" and lab.count("approval.refused") == 0
    reason = "CHG-2 is a pilot limited to 50 claims with weekly monitoring; severity accepted as stated."
    fill(at, sha, problems=("severity",), decision="accept", override=True, justification=reason)
    assert lab.state() == "awaiting_business_decision"
    with lab.app() as app:
        [approval] = app.store.list_approvals("WF-0001")
    assert f"[Override: accepted despite material checklist problems] {reason}" in approval.rationale
    assert "severity accuracy: problem found" in approval.rationale
    assert approval.decider_id == "STF-003" and approval.reviewed_artifact_sha256 == sha


def test_an_override_cannot_bypass_the_approval_service(lab) -> None:
    # Since the audit (L1) the portal disables the button for an inactive reviewer. The request the button
    # would send, override and justification included, is still refused by the Approval Service and recorded.
    lab.at_risk_review()
    sha = lab.package_sha()
    at = review(lab, "STF-007")
    assert button(at, "Record risk decision").disabled and "STF-007 cannot record this decision" in plain(text(at))
    with lab.app() as app, pytest.raises(Refusal) as refused:
        request = actions.prepare_decision(
            app, "WF-0001", actor=acting_as(app.staff, "STF-007"), checkpoint="risk_review", decision="accept",
            rationale="Overriding the checklist as an inactive reviewer.\n[Reviewer checklist] control "
                      "applicability: problem found\n[Override: accepted despite material checklist problems] "
                      "Overriding the checklist as an inactive reviewer.", package=sha)
        actions.decide(app, request)
    assert refused.value.code == "inactive_staff"
    assert lab.state() == "awaiting_risk_review"
    assert [e.data["code"] for e in lab.events("WF-0001") if e.event_type == "approval.refused"] == ["inactive_staff"]


def test_the_appended_checklist_never_satisfies_the_rationale_rule(lab) -> None:
    """The Approval Service's minimum rationale applies to the reviewer's own words."""
    lab.at_risk_review()
    at = fill(review(lab), lab.package_sha(), decision="return_for_revision", rationale="")
    assert "Refused (missing_rationale)" in plain(text(at))
    assert lab.state() == "awaiting_risk_review"
    assert [e.data["code"] for e in lab.events("WF-0001") if e.event_type == "approval.refused"] == [
        "missing_rationale"]


@pytest.mark.parametrize("acting, code, reason", [("STF-007", "inactive_staff", "STF-007 is inactive"),
                                                  ("STF-005", "missing_role", "does not hold the")])
def test_only_active_risk_reviewers_can_decide(lab, acting, code, reason) -> None:
    lab.at_risk_review()
    sha = lab.package_sha()
    at = review(lab, acting)
    page = plain(text(at))
    assert "RF-2 · Identity re-verification removed" in page  # the assessment stays readable
    assert button(at, "Record risk decision").disabled  # audit L1: the portal does not offer the action
    assert f"{acting} cannot record this decision" in page and reason in page
    assert lab.count("approval.recorded") == 0 and lab.count("approval.refused") == 0  # viewing records nothing
    # The Approval Service, not the button, is the control: the same request is refused and recorded.
    with lab.app() as app, pytest.raises(Refusal) as refused:
        actions.decide(app, actions.prepare_decision(
            app, "WF-0001", actor=acting_as(app.staff, acting), checkpoint="risk_review", decision="accept",
            rationale="Findings, controls and severities checked against the guidance.", package=sha))
    assert refused.value.code == code
    assert lab.state() == "awaiting_risk_review"
    assert [e.data["code"] for e in lab.events("WF-0001") if e.event_type == "approval.refused"] == [code]


def test_an_eligible_reviewer_gets_an_enabled_button(lab) -> None:
    lab.at_risk_review()
    at = review(lab, "STF-003")
    assert not button(at, "Record risk decision").disabled
    assert "cannot record this decision" not in plain(text(at))


def test_a_review_of_a_package_that_changed_is_refused_as_stale(lab) -> None:
    lab.at_risk_review()
    old = lab.package_sha()
    stale_view = review(lab)  # the old package is on screen
    for item, _, _ in CHECKLIST:
        stale_view.radio(key=checklist_key("WF-0001", old, item)).set_value(CONFIRMED)
    stale_view.run()
    lab.decide("WF-0001", "risk_review", "STF-004", "return_for_revision")  # another reviewer returns it
    with lab.app() as app:
        actions.resubmit(app, "WF-0001", PRP2, acting_as(app.staff, "STF-006"))
    lab.run()
    assert lab.package_sha() != old
    stale_view.radio(key=decision_key("decision", "WF-0001", old)).set_value("accept")
    stale_view.text_area(key=decision_key("rationale", "WF-0001", old)).input("Accepting what I reviewed.")
    stale_view.checkbox(key=decision_key("confirm", "WF-0001", old)).check()
    button(stale_view, "Record risk decision").click().run()
    assert "Refused (stale_package)" in plain(text(stale_view))
    assert lab.state() == "awaiting_risk_review"


def test_work_on_one_package_never_carries_over_to_the_next(lab) -> None:
    # Independent UI audit, finding L2. The decision, rationale and confirmation were keyed by workflow only.
    # A new package always comes with a new revision, so the old form is never drawn on the way and
    # Streamlit drops its state: nothing carried over even before the keys included the hash (checked). The
    # keys now carry the hash anyway, like the checklist's; this test pins what the reviewer sees.
    lab.at_risk_review()
    old = lab.package_sha()
    at = review(lab)
    for item, _, _ in CHECKLIST:
        at.radio(key=checklist_key("WF-0001", old, item)).set_value(CONFIRMED)
    at.text_area(key=decision_key("rationale", "WF-0001", old)).input("Reviewed the first package.")
    at.checkbox(key=decision_key("confirm", "WF-0001", old)).check()
    at.run()
    lab.decide("WF-0001", "risk_review", "STF-004", "return_for_revision")  # meanwhile: returned and resubmitted
    with lab.app() as app:
        actions.resubmit(app, "WF-0001", PRP2, acting_as(app.staff, "STF-006"))
    lab.run()
    new = lab.package_sha()
    assert new != old
    at.run()  # the same browser session, after the package changed
    if at.selectbox(key="risk_rev_WF-0001").value != 2:  # it may still show the revision chosen earlier
        at.selectbox(key="risk_rev_WF-0001").set_value(2).run()
    check(at)
    assert at.text_area(key=decision_key("rationale", "WF-0001", new)).value == ""
    assert at.checkbox(key=decision_key("confirm", "WF-0001", new)).value is False
    assert all(at.radio(key=checklist_key("WF-0001", new, item)).value == "Not checked yet" for item, _, _ in CHECKLIST)
    assert f"I reviewed package {new[:12]}" in [c.label for c in at.checkbox][0]


def test_a_recorded_decision_is_never_repeated_by_a_refresh(lab) -> None:
    lab.at_risk_review()
    at = fill(review(lab), lab.package_sha())
    for _ in range(3):
        at.run()
        check(at)
    assert lab.count("approval.recorded") == 1 and lab.count("approval.refused") == 0
    assert "Record risk decision" not in [b.label for b in at.button]  # no package awaits any more


# ====================================================================== failed and incomplete consultations


@pytest.mark.parametrize("result, outcome", [(incomplete, "INCOMPLETE"), (failed, "FAILED")])
def test_failed_consultations_are_visible_but_never_approvable(lab, result, outcome) -> None:
    lab.risk = ScriptedRiskAgent([result])
    lab.submit()
    lab.run()
    assert lab.state() == "risk_consultation_failed"
    workspace = lab.portal(RISK, acting="STF-003", page="Review workspace")
    assert "Record risk decision" not in [b.label for b in workspace.button]
    shown = plain(text(workspace))
    assert "Read-only" in shown and "can never be approved" in shown and "Consultation outcome :" in shown
    assert not [r for r in workspace.radio if r.key and r.key.startswith("chk_")]  # no checklist either
    at = lab.portal(RISK, acting="STF-003", page="Failed and incomplete", workflow="WF-0001",
                    workflow_key="failed_workflow")
    page = plain(text(at))
    assert "Consultation outcome :" in page and outcome in page
    assert "can never be packaged for approval" in page
    if outcome == "INCOMPLETE":
        assert "Incomplete assessment" in page
    at.text_input(key="risk_retry_reason_WF-0001").input("Retry after checking the guidance")
    button(at, "Retry the consultation").click().run()
    assert lab.state() == "risk_consultation"
    button(at, "Run the pending consultations").click().run()
    assert lab.state() == "awaiting_risk_review"


def test_only_risk_reviewers_and_ai_operators_can_retry(lab) -> None:
    lab.risk = ScriptedRiskAgent([incomplete])
    lab.submit()
    lab.run()
    inactive = lab.portal(RISK, acting="STF-007", page="Failed and incomplete", workflow="WF-0001",
                          workflow_key="failed_workflow")
    assert button(inactive, "Retry the consultation").disabled


def test_state_persists_across_portal_restarts(lab) -> None:
    lab.at_risk_review()
    fill(review(lab), lab.package_sha())
    fresh = lab.portal(RISK, acting="STF-003", page="Review queue")  # a new session after a restart
    assert "Waiting for your review (0)" in plain(text(fresh))
    assert lab.state() == "awaiting_business_decision"


def test_a_deep_link_opens_the_package_awaiting_review(lab) -> None:
    from streamlit.testing.v1 import AppTest

    lab.at_risk_review()
    second = lab.at_risk_review()
    at = AppTest.from_file(RISK, default_timeout=60)
    at.query_params["page"] = "review"
    at.query_params["workflow"] = second
    at.run()
    check(at)
    at.sidebar.selectbox(key="acting_as").set_value("STF-003").run()
    assert at.sidebar.radio(key="page").value == "Review workspace"
    assert at.selectbox(key="review_workflow").value == second
    assert lab.package_sha(second) in [c.value for c in at.code]


@pytest.mark.parametrize("slug", ["assessment", "workspace"])
def test_former_and_new_deep_links_open_the_review_workspace(lab, slug) -> None:
    from streamlit.testing.v1 import AppTest

    lab.at_risk_review()
    at = AppTest.from_file(RISK, default_timeout=60)
    at.query_params["page"] = slug
    at.query_params["workflow"] = "WF-0001"
    at.run()
    check(at)
    assert at.sidebar.radio(key="page").value == "Review workspace"
    assert at.selectbox(key="review_workflow").value == "WF-0001"


# ====================================================================== the combined review workspace


def test_one_workspace_shows_the_assessment_the_checks_and_the_decision_together(lab) -> None:
    lab.at_risk_review()
    at = review(lab)
    page = plain(text(at))
    for part in ("1 · Assessment", "At a glance:", "Checked by code (evidence verification)",
                 "For you to judge (correctness)", "RF-2 · Identity re-verification removed",  # findings and evidence
                 "Problem statement", "Proposed changes",  # the proposal, change by change
                 "Questions sent to Risk", "Reviewer checklist", "2 · Your review and decision"):
        assert part in page, part
    assert lab.package_sha() in [c.value for c in at.code]  # the pinned package hash is on screen
    assert "Record risk decision" in [b.label for b in at.button]
    assert len([r for r in at.radio if r.key and r.key.startswith("chk_WF-0001_")]) == len(CHECKLIST)
    assert "Read-only" not in page


def test_an_open_package_is_shown_from_what_its_hash_pins(lab, monkeypatch) -> None:
    # The revision's latest outputs can differ from the package (for example an extra consultation response
    # appended with code-level write access). What the reviewer reads must be what the hash pins.
    from ops_lab.app import queries

    lab.at_risk_review()

    def latest_outputs(*args, **kwargs):
        raise AssertionError("an open package must be rendered from the package, not the latest outputs")

    monkeypatch.setattr(queries, "findings_view", latest_outputs)
    at = review(lab)
    check(at)
    assert "RF-2 · Identity re-verification removed" in plain(text(at))
    assert "Record risk decision" in [b.label for b in at.button]


def test_each_change_shows_the_findings_recorded_against_it(lab) -> None:
    lab.at_risk_review()
    at = review(lab)
    page = plain(text(at))
    assert ":red-badge[CRITICAL] RF-2" in page  # CHG-4's finding, beside the change it concerns
    with lab.app() as app:
        proposal = app.store.list_artifacts("WF-0001", kind="proposal")[-1].content
    for change in proposal.proposed_changes:  # every change is listed, each with the Risk Agent's conclusion
        assert f"**{change.change_id} · " in page, change.change_id
    assert "No finding or no-finding conclusion recorded" not in page  # the scripted assessment covers every change


def test_a_historical_revision_is_read_only_and_the_current_package_is_decidable(lab) -> None:
    lab.at_risk_review()
    lab.decide("WF-0001", "risk_review", "STF-004", "return_for_revision")
    with lab.app() as app:
        actions.resubmit(app, "WF-0001", PRP2, acting_as(app.staff, "STF-006"))
    lab.run()
    assert lab.state() == "awaiting_risk_review"
    at = review(lab)
    assert at.selectbox(key="risk_rev_WF-0001").value == 2
    assert "Record risk decision" in [b.label for b in at.button]
    at.selectbox(key="risk_rev_WF-0001").set_value(1).run()
    check(at)
    page = plain(text(at))
    assert "Record risk decision" not in [b.label for b in at.button]
    assert "revision 1, a historical assessment" in page and "RF-2 · Identity re-verification removed" in page
    assert not [r for r in at.radio if r.key and r.key.startswith("chk_")]
    assert lab.package_sha() not in [c.value for c in at.code]  # no hash is offered for a decision


def test_a_decided_workflow_stays_viewable_without_decision_actions(lab) -> None:
    lab.at_risk_review()
    at = fill(review(lab), lab.package_sha())
    assert lab.state() == "awaiting_business_decision"
    at.run()
    check(at)
    page = plain(text(at))
    assert "RF-2 · Identity re-verification removed" in page  # the assessment is still there to read
    assert "No Risk review package is open for this workflow (it is awaiting_business_decision)" in page
    assert "Record risk decision" not in [b.label for b in at.button]
    assert "Decisions recorded for revision 1" in page  # the human decision, as stored, beside the assessment
    assert "**risk_review** · `accept` by STF-003" in page and "[Reviewer checklist]" in page


def test_a_decided_revision_is_shown_as_the_package_the_reviewer_decided_on(lab, monkeypatch) -> None:
    # Independent UI audit, finding L5: after a decision the record must show the package the reviewer saw
    # (by the hash the approval recorded), never later outputs of the same revision.
    from ops_lab.app import queries

    lab.at_risk_review()
    sha = lab.package_sha()
    fill(review(lab), sha)
    assert lab.state() == "awaiting_business_decision"

    def latest_outputs(*args, **kwargs):
        raise AssertionError("a decided revision must be shown from its reviewed package")

    monkeypatch.setattr(queries, "findings_view", latest_outputs)
    at = review(lab)
    check(at)
    page = plain(text(at))
    with lab.app() as app:
        [approval] = app.store.list_approvals("WF-0001")
    assert f"decided on in {approval.approval_id} pins it (package {sha[:16]})" in page
    assert "RF-2 · Identity re-verification removed" in page and "Record risk decision" not in [b.label for b in at.button]


def test_an_undecided_read_only_revision_says_it_shows_the_latest_outputs(lab) -> None:
    lab.risk = ScriptedRiskAgent([incomplete])
    lab.submit()
    lab.run()
    page = plain(text(review(lab)))
    assert "The revision's latest recorded outputs." in page and "Read-only" in page


def test_the_queue_opens_the_next_package_in_the_workspace_without_acting(lab) -> None:
    lab.at_risk_review()
    at = lab.portal(RISK, acting="STF-003", page="Review queue")
    events = len(lab.events("WF-0001"))
    button(at, "Open WF-0001 in the review workspace").click().run()
    check(at)
    assert at.sidebar.radio(key="page").value == "Review workspace"
    assert at.selectbox(key="review_workflow").value == "WF-0001"
    assert "Reviewer checklist" in plain(text(at))
    assert len(lab.events("WF-0001")) == events and lab.state() == "awaiting_risk_review"  # navigation only


def test_workspace_text_from_the_proposal_and_the_model_is_escaped(lab) -> None:
    lab.at_risk_review()
    at = review(lab)
    with lab.app() as app:
        proposal = app.store.list_artifacts("WF-0001", kind="proposal")[-1].content
    rendered = "\n".join(str(m.value) for m in at.markdown)
    assert ui_esc(proposal.problem_statement) != proposal.problem_statement  # the text has Markdown characters
    assert ui_esc(proposal.problem_statement) in rendered  # shown through esc, never as raw Markdown
    for change in proposal.proposed_changes:
        assert ui_esc(change.summary) in rendered


def test_model_effects_are_labelled_unverified_and_a_code_raise_is_attributed(lab) -> None:
    # Presentation (2026-11-15): the reviewer must see what the model classified and what code did with it.
    def raised(request):
        base = DEFAULT_FINDINGS[1]  # RF-2: CHG-4 / CTL-INTAKE-01, critical
        effect = ControlEffect(change_id="CHG-4", control_id="CTL-INTAKE-01", effect="removed",
                               basis="stated_in_source", rationale="Skipping re-verification removes the check.",
                               citations=("RCS-CLAIMS-INTAKE@2026.1#3.1",))
        finding = RiskFinding(**{**base.model_dump(), "model_severity": "high", "control_effects": (effect,)})
        return RiskConsultationCompleted(assessment=assessment_for(request, findings=(DEFAULT_FINDINGS[0], finding)))

    lab.risk = ScriptedRiskAgent([raised])
    lab.at_risk_review()
    at = lab.portal(RISK, acting="STF-003", page="Review workspace", workflow="WF-0001", workflow_key="review_workflow")
    page = plain(text(at))
    assert "Model-generated finding" in page
    assert "Severity raised by code from high (RMP-POLICY 5.1), based on the model's effect classification" in page
    assert "Control effects as classified by the model** (not verified by code)" in page
    assert "it does **not** verify that the classification, or the control, is right" in page
    effects = [d.value for d in at.dataframe if "Effect (model)" in d.value.columns]
    assert len(effects) == 1 and list(effects[0]["Effect (model)"]) == ["removed"]
    assert "Severity: the model's rating" in page  # RF-1 kept the model's own rating
    # Audit L4: the summaries say who set each rating too, not only the finding's detail.
    [table] = [d.value for d in at.dataframe if "Rating set by" in d.value.columns]
    rated = dict(zip(table["Finding"], table["Rating set by"], strict=True))
    assert rated["RF-1"] == "model" and rated["RF-2"] == "code (raised from high)" and rated.get("-", "-") == "-"
    assert any(plain(e.label).startswith("RF-2 · CRITICAL (raised by code from high) · ") for e in at.expander)
    assert ":red-badge[CRITICAL] RF-2 (raised by code)" in page  # beside the change, in Proposed changes
    assert "RF-2 (CHG-4, raised by code)" in page  # findings grouped by severity


def test_cited_sources_include_control_effect_and_recommendation_citations(lab) -> None:
    # Independent UI audit, finding L3: the source list held only the findings' own citations.
    def with_effect_citation(request):
        effect = ControlEffect(change_id="CHG-4", control_id="CTL-INTAKE-01", effect="removed",
                               basis="stated_in_source", rationale="Skipping re-verification removes the check.",
                               citations=("RMP-POLICY@2026.1#5.1",))
        finding = RiskFinding(**{**DEFAULT_FINDINGS[1].model_dump(), "control_effects": (effect,)})
        return RiskConsultationCompleted(assessment=assessment_for(request, findings=(DEFAULT_FINDINGS[0], finding)))

    def with_benefit_citation(request):
        benefit = EvidencedStatement(statement="Abandonment is highest on the long form.",
                                     citations=("BOP-METRICS@2026.1#2.1",))
        return faithful_consolidation(request).model_copy(update={"benefits": (benefit,)})

    lab.risk = ScriptedRiskAgent([with_effect_citation])
    lab.business = ScriptedBusinessAgent(consolidations=[with_benefit_citation])
    lab.at_risk_review()
    at = review(lab)
    options = set(at.selectbox(key="risk_src_WF-0001_1").options)
    assert "RMP-POLICY@2026.1#5.1" in options  # cited only by a control effect
    assert "BOP-METRICS@2026.1#2.1" in options  # cited only by the Business recommendation
    at.selectbox(key="risk_src_WF-0001_1").set_value("RMP-POLICY@2026.1#5.1").run()
    assert "shown on the basis" in plain(text(at))  # read through the same access check as every source
