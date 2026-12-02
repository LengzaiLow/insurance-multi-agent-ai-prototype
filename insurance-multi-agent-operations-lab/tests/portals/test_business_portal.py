"""The Business Operations Portal (port 8510), driven headlessly with Streamlit's AppTest."""

from __future__ import annotations

import json

import pytest
from fakes import DEFAULT_FINDINGS, ScriptedBusinessAgent, ScriptedRiskAgent, assessment_for
from portal_harness import BUSINESS, PRP1, PortalLab, button, check, plain, text

from ops_lab.agents.ports import RiskConsultationCompleted
from ops_lab.app import acting_as, actions
from ops_lab.app.explain import explain
from ops_lab.app.runner import RunnerLock
from ops_lab.contracts import RiskFinding
from ops_lab.workflows import Refusal

pytestmark = pytest.mark.integration

PAGES = ("Dashboard", "Submit a proposal", "Workflow details", "Decisions and actions")
CONFIDENTIAL = "RCS-FRAUD-IND@2026.1#2.2"
SECRET_MARKERS = ("65 or more", "40 to 64", "enhanced desk review")


@pytest.fixture
def lab(tmp_path, monkeypatch) -> PortalLab:
    return PortalLab(tmp_path / "var" / "opslab.db", monkeypatch)


# ====================================================================== navigation and rendering


@pytest.mark.parametrize("acting", ["STF-001", "STF-002", "STF-005", "STF-006"])
def test_every_page_renders_for_every_business_identity(lab, acting) -> None:
    lab.at_risk_review()
    at = lab.portal(BUSINESS, acting=acting)
    for page in PAGES:
        at.sidebar.radio(key="page").set_value(page).run()
        check(at)
        assert "FMI" in text(at)
    assert "not authentication" in "\n".join(str(c.value) for c in at.sidebar.caption)


def test_identities_are_limited_to_business_roles(lab) -> None:
    at = lab.portal(BUSINESS)
    options = at.sidebar.selectbox(key="acting_as").options
    assert any(o.startswith("STF-001") for o in options) and any(o.startswith("STF-005") for o in options)
    assert not any(o.startswith("STF-003") for o in options)  # a pure Risk Reviewer uses the Risk portal


def test_dashboard_shows_real_counts_and_your_work(lab) -> None:
    lab.at_risk_review()
    lab.submit(PRP1, by="STF-001")
    at = lab.portal(BUSINESS, acting="STF-006", page="Dashboard")
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Awaiting Risk review"] == "1" and metrics["With the agents"] == "1"
    page = text(at)
    assert "Proposals you submitted** (1)" in page and "Waiting for your business decision** (0)" in page
    assert len(at.dataframe) >= 2


# ====================================================================== submissions


def submit_form(at, template: str = "PRP-0002"):
    at.selectbox(key="template").set_value(template).run()
    button(at, "Submit proposal").click().run()
    check(at)
    return at


def test_a_business_manager_submits_a_demonstration_proposal_once(lab) -> None:
    at = lab.portal(BUSINESS, acting="STF-006", page="Submit a proposal")
    submit_form(at, "PRP-0002")
    assert lab.workflows() == ["WF-0001"]
    assert "Submitted WF-0001" in plain(text(at))
    for _ in range(3):  # refreshing the page never submits again
        at.run()
    assert lab.workflows() == ["WF-0001"]
    with lab.app() as app:
        proposal = app.store.list_artifacts("WF-0001", kind="proposal")[0].content
    assert proposal.submitted_by == "STF-006" and len(proposal.proposed_changes) == 6
    assert proposal.proposed_changes[0].detail  # the ' -- ' detail survived the form


def test_the_acting_person_is_always_the_submitter(lab) -> None:
    at = lab.portal(BUSINESS, acting="STF-001", page="Submit a proposal")
    submit_form(at, "PRP-0002")  # the template names STF-006, but STF-001 is the one submitting
    with lab.app() as app:
        assert app.store.require_workflow("WF-0001").submitted_by == "STF-001"


def test_only_business_managers_can_submit(lab) -> None:
    at = lab.portal(BUSINESS, acting="STF-002", page="Submit a proposal")
    assert button(at, "Submit proposal").disabled
    assert "Only an active Business Manager can submit" in text(at)


def test_invalid_form_input_is_explained_and_nothing_is_recorded(lab) -> None:
    at = lab.portal(BUSINESS, acting="STF-001", page="Submit a proposal")
    at.selectbox(key="template").set_value("Blank proposal").run()
    at.text_input(key="new_Blank proposal_title").input("A title")
    button(at, "Submit proposal").click().run()
    check(at)
    assert "enter at least one proposed change" in plain(text(at))
    at.text_area(key="new_Blank proposal_changes").input("\n".join(f"Change {i}" for i in range(11)))
    button(at, "Submit proposal").click().run()
    assert "is not a valid proposal" in plain(text(at)) and "proposed_changes" in plain(text(at))
    assert lab.workflows() == []


def test_untrusted_text_cannot_inject_markdown_or_external_images(lab, tmp_path) -> None:
    data = json.loads(PRP1.read_text(encoding="utf-8"))
    data["title"] = "Faster claims ![x](http://evil.example/pixel.png) [click](javascript:alert(1)) :red[alarm]"
    data["proposed_changes"][0]["summary"] = "Shorter form <img src=http://evil.example/a.png> $x^2$"
    path = tmp_path / "hostile.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    lab.submit(path, by="STF-001")
    at = lab.portal(BUSINESS, acting="STF-001", page="Workflow details", workflow="WF-0001")
    markdown = "\n".join(str(m.value) for m in at.markdown)
    assert "Faster claims" in plain(markdown)
    for raw in ("](http", "](javascript", ":red[", "$x^2$"):
        assert raw not in markdown, raw


# ====================================================================== running the agents


def test_the_run_button_starts_the_shared_runner_once(lab) -> None:
    wid = lab.submit()
    at = lab.portal(BUSINESS, acting="STF-006", page="Workflow details", workflow=wid)
    run = button(at, "Run the agents")
    assert not run.disabled
    run.click().run()
    check(at)
    assert lab.launches == [(wid,)] and lab.state(wid) == "awaiting_risk_review"
    assert "The runner started in the background" in plain(text(at))
    at.run()  # a refresh never launches again
    assert lab.launches == [(wid,)]
    assert "Run the agents" not in [b.label for b in at.button]  # nothing is waiting for an agent now


def test_no_run_starts_when_the_model_is_down(lab) -> None:
    wid = lab.submit()
    lab.model_ready = False
    at = lab.portal(BUSINESS, acting="STF-006", page="Workflow details", workflow=wid)
    assert button(at, "Run the agents").disabled
    assert "Local model not ready" in plain(text(at))
    assert lab.launches == [] and lab.count("step.started", wid) == 0


def test_no_second_runner_starts_while_one_holds_the_lock(lab) -> None:
    wid = lab.submit()
    at = lab.portal(BUSINESS, acting="STF-006", page="Workflow details", workflow=wid)
    with RunnerLock(lab.db):
        at.run()
        assert button(at, "Run the agents").disabled
        assert "already working" in plain(text(at))
    assert lab.launches == []


def test_interrupted_steps_are_shown_and_recovered_by_the_next_run(lab) -> None:
    from fakes import Crash

    lab.risk = ScriptedRiskAgent([Crash()])
    wid = lab.submit()
    with pytest.raises(Crash):
        lab.run()
    lab.risk = ScriptedRiskAgent()
    at = lab.portal(BUSINESS, acting="STF-006", page="Workflow details", workflow=wid)
    assert "interrupted" in plain(text(at))
    button(at, "Run the agents").click().run()
    assert lab.state(wid) == "awaiting_risk_review" and lab.count("step.abandoned", wid) == 1


def test_progress_shows_only_recorded_events(lab) -> None:
    wid = lab.at_risk_review()
    at = lab.portal(BUSINESS, acting="STF-006", page="Workflow details", workflow=wid)
    [table] = [d for d in at.dataframe if "Event" in d.value.columns]
    recorded = [e.seq for e in lab.events(wid) if e.event_type.startswith(("step.", "state.changed"))]
    assert list(table.value["#"]) == recorded  # exactly the recorded events: nothing estimated or invented
    assert set(table.value["Event"]) == {"state.changed", "step.started", "step.succeeded"}


# ====================================================================== what Business may see


def confidential_assessment(request):
    finding = RiskFinding(**{**DEFAULT_FINDINGS[0].model_dump(), "citations": ("RCS-FRAUD@2026.1#4.2", CONFIDENTIAL)})
    return RiskConsultationCompleted(assessment=assessment_for(request, findings=(finding, *DEFAULT_FINDINGS[1:])))


@pytest.mark.parametrize("acting", ["STF-006", "STF-002", "STF-004"])
def test_confidential_risk_text_never_appears_in_the_business_portal(lab, acting) -> None:
    lab.risk = ScriptedRiskAgent([confidential_assessment])
    wid = lab.at_risk_review()
    at = lab.portal(BUSINESS, acting=acting, page="Workflow details", workflow=wid)
    at.selectbox(key=f"src_{wid}_1").set_value(CONFIDENTIAL).run()
    page = plain(text(at))
    assert "Not shown (confidential)" in page  # even STF-004, a Risk employee, in the Business portal
    assert "title withheld" in page
    for marker in SECRET_MARKERS:
        assert marker not in page


def test_restricted_risk_sections_cited_by_the_workflow_are_readable_by_its_participants(lab) -> None:
    wid = lab.at_risk_review()
    cited = "RCS-CLAIMS-INTAKE@2026.1#3.1"
    shown = lab.portal(BUSINESS, acting="STF-006", page="Workflow details", workflow=wid)  # the submitter
    shown.selectbox(key=f"src_{wid}_1").set_value(cited).run()
    assert "workflow_citation" in plain(text(shown)) and "account takeover" in plain(text(shown))
    outsider = lab.portal(BUSINESS, acting="STF-001", page="Workflow details", workflow=wid)  # not part of it
    outsider.selectbox(key=f"src_{wid}_1").set_value(cited).run()
    assert "Not shown (restricted)" in plain(text(outsider))


def test_the_consultation_and_its_influence_are_shown_with_provenance(lab) -> None:
    wid = lab.at_risk_review()
    at = lab.portal(BUSINESS, acting="STF-006", page="Workflow details", workflow=wid)
    page = plain(text(at))
    assert "Consultation outcome :green-badge[COMPLETED]" in page
    assert page.count("Model output (no agent-run record)") == 3  # scripted test agents record no run
    assert "does **not** mean the finding is right" in page
    assert "How the Risk findings shaped each change" in page or "Response to each Risk finding" in page


def test_fallback_outputs_are_labelled_prominently(lab) -> None:
    from fakes import sample_analysis

    lab.business = ScriptedBusinessAgent(analyses=[sample_analysis(produced_by="deterministic_fallback")])
    wid = lab.at_risk_review()
    at = lab.portal(BUSINESS, acting="STF-006", page="Workflow details", workflow=wid)
    assert "Deterministic fallback: NOT written by the model" in plain(text(at))


# ====================================================================== the business decision


def decision_page(lab, acting: str):
    return lab.portal(BUSINESS, acting=acting, page="Decisions and actions", workflow="WF-0001")


def decide(at, decision: str = "approve", *, confirm: bool = True, rationale: str = "Plan with the conditions."):
    # The form's keys carry the package hash (decision_key); take the one on screen.
    [radio] = [r for r in at.radio if (r.key or "").startswith("bd_decision_WF-0001_")]
    sha12 = radio.key.rsplit("_", 1)[1]
    radio.set_value(decision)
    at.text_area(key=f"bd_rationale_WF-0001_{sha12}").input(rationale)
    if confirm:
        at.checkbox(key=f"bd_confirm_WF-0001_{sha12}").check()
    button(at, "Record business decision").click().run()
    check(at)
    return at


def at_business_decision(lab, risk_by: str = "STF-003") -> None:
    lab.at_risk_review()
    lab.decide("WF-0001", "risk_review", risk_by, "accept_with_conditions", conditions=("Keep verification",))


def test_a_business_approver_approves_the_package_on_screen(lab) -> None:
    at_business_decision(lab)
    at = decision_page(lab, "STF-002")
    page = plain(text(at))
    assert "accept_with_conditions" in page and "Keep verification" in page and lab.package_sha() in page
    decide(at)
    assert lab.state() == "approved_for_planning" and "Recorded APR-" in plain(text(at))
    at.run()
    at.run()
    assert lab.count("approval.recorded") == 2 and lab.count("approval.refused") == 0  # risk + business, once each


def test_without_the_confirmation_nothing_is_recorded(lab) -> None:
    at_business_decision(lab)
    at = decide(decision_page(lab, "STF-002"), confirm=False)
    assert "Tick the confirmation" in plain(text(at))
    assert lab.state() == "awaiting_business_decision" and lab.count("approval.refused") == 0


@pytest.mark.parametrize("acting, risk_by, code, reason", [
    ("STF-006", "STF-003", "submitter_conflict", "submitted this proposal (segregation of duties)"),  # also an approver
    ("STF-004", "STF-004", "same_reviewer_conflict", "made the risk decision (segregation of duties)"),
    ("STF-001", "STF-003", "missing_role", "does not hold the"),
])
def test_segregation_of_duties_and_roles_are_enforced_and_explained(lab, acting, risk_by, code, reason) -> None:
    # Final audit, N4: like the Risk portal, the portal no longer offers the action to an ineligible person.
    at_business_decision(lab, risk_by=risk_by)
    sha = lab.package_sha()
    at = decision_page(lab, acting)
    page = plain(text(at))
    assert sha in page and "Keep verification" in page  # read access stays: the package and the Risk conditions
    assert button(at, "Record business decision").disabled
    assert f"{acting} cannot record this decision" in page and reason in page
    assert lab.count("approval.refused") == 0 and lab.count("approval.recorded") == 1  # viewing recorded nothing
    # The Approval Service, not the button, is the control: the request the button would send is refused, recorded.
    with lab.app() as app, pytest.raises(Refusal) as refused:
        actions.decide(app, actions.prepare_decision(
            app, "WF-0001", actor=acting_as(app.staff, acting), checkpoint="business_decision", decision="approve",
            rationale="Plan with the conditions.", package=sha))
    assert refused.value.code == code and explain(code).rule  # the refusal still has its plain-English rule
    assert lab.state() == "awaiting_business_decision"
    assert [e.data["code"] for e in lab.events("WF-0001") if e.event_type == "approval.refused"] == [code]


def test_an_eligible_business_approver_gets_an_enabled_button(lab) -> None:
    at_business_decision(lab)
    at = decision_page(lab, "STF-002")
    assert not button(at, "Record business decision").disabled
    assert "cannot record this decision" not in plain(text(at))


def test_a_decision_on_a_package_that_changed_on_screen_is_refused_as_stale(lab) -> None:
    at_business_decision(lab)
    stale_view = decision_page(lab, "STF-002")  # package 1 is on screen
    old = lab.package_sha()
    # Meanwhile: returned, resubmitted, re-run and re-accepted, so a new package awaits.
    lab.decide("WF-0001", "business_decision", "STF-004", "return_for_revision")
    with lab.app() as app:
        from ops_lab.app import acting_as, actions
        actions.resubmit(app, "WF-0001", "data/proposals/PRP-0002.json", acting_as(app.staff, "STF-006"))
    lab.run()
    lab.decide("WF-0001", "risk_review", "STF-003", "accept")
    assert lab.package_sha() != old
    decide(stale_view)  # submits the form drawn with the old package
    assert "Refused (stale_package)" in plain(text(stale_view))
    assert lab.state() == "awaiting_business_decision"


# ====================================================================== revisions, withdrawal and retries


def test_the_submitter_revises_and_resubmits_a_returned_proposal(lab) -> None:
    lab.at_risk_review()
    lab.decide("WF-0001", "risk_review", "STF-003", "return_for_revision")
    outsider = decision_page(lab, "STF-001")
    assert button(outsider, "Resubmit as revision 2").disabled
    at = decision_page(lab, "STF-006")
    page = plain(text(at))
    assert "Returned at risk_review by STF-003" in page
    at.text_input(key="revise_WF-0001_1_title").input("Partner repairer lodgement, revised")
    button(at, "Resubmit as revision 2").click().run()
    check(at)
    with lab.app() as app:
        workflow = app.store.require_workflow("WF-0001")
        assert workflow.revision == 2 and workflow.state == "business_analysis"
        assert app.store.list_artifacts("WF-0001", revision=2, kind="proposal")[0].content.title.endswith("revised")


def test_withdrawal_is_for_the_submitter_only(lab) -> None:
    lab.at_risk_review()
    other = decision_page(lab, "STF-001")
    assert button(other, "Withdraw").disabled
    at = decision_page(lab, "STF-006")
    at.text_input(key="withdraw_reason_WF-0001").input("Superseded by a new proposal")
    button(at, "Withdraw").click().run()
    assert lab.state() == "withdrawn"


def test_failed_business_steps_are_retried_by_an_ai_operator(lab) -> None:
    lab.business = ScriptedBusinessAgent(analyses=[RuntimeError("model said SECRET-TEXT")] * 3)
    lab.submit()
    lab.run()
    assert lab.state() == "business_analysis_failed"
    manager = decision_page(lab, "STF-006")
    assert button(manager, "Retry the failed step").disabled
    assert "SECRET-TEXT" not in text(manager)
    at = decision_page(lab, "STF-005")
    at.text_input(key="retry_reason_WF-0001").input("Ollama restarted")
    button(at, "Retry the failed step").click().run()
    assert lab.state() == "business_analysis"


# ====================================================================== persistence and side effects


def test_state_persists_across_portal_restarts_and_views_never_write(lab) -> None:
    wid = lab.at_risk_review()
    before = len(lab.events())
    for acting in ("STF-001", "STF-006"):
        at = lab.portal(BUSINESS, acting=acting)
        for page in PAGES:
            at.sidebar.radio(key="page").set_value(page).run()
            check(at)
    assert len(lab.events()) == before
    fresh = lab.portal(BUSINESS, acting="STF-006", page="Workflow details", workflow=wid)  # a new session
    assert "awaiting_risk_review" in text(fresh)


def test_form_submissions_always_name_the_acting_person_as_submitter(lab) -> None:
    """The shared action ignores any submitted_by in the data: a front end cannot submit for someone else."""
    from ops_lab.app import acting_as, actions
    from ops_lab.portals.business import proposal_data, proposal_fields

    with lab.app() as app:
        from ops_lab.app.proposals import sample_proposals
        data = {**proposal_data(**proposal_fields(sample_proposals()["PRP-0002"])), "submitted_by": "STF-006"}
        result = actions.submit_data(app, data, acting_as(app.staff, "STF-001"))
        assert result.workflow.submitted_by == "STF-001" and result.proposal.submitted_by == "STF-001"


def test_a_deep_link_from_hermes3d_opens_the_workflow_without_acting(lab) -> None:
    from streamlit.testing.v1 import AppTest

    wid = lab.at_risk_review()
    before = len(lab.events())
    at = AppTest.from_file(BUSINESS, default_timeout=60)
    at.query_params["page"] = "details"
    at.query_params["workflow"] = wid
    at.run()
    check(at)
    assert at.sidebar.radio(key="page").value == "Workflow details"
    assert at.selectbox(key="workflow").value == wid
    assert len(lab.events()) == before  # a link only selects what to show
    at.sidebar.radio(key="page").set_value("Dashboard").run()
    assert at.sidebar.radio(key="page").value == "Dashboard"  # applied once: later navigation is not overridden
    hostile = AppTest.from_file(BUSINESS, default_timeout=60)
    hostile.query_params["page"] = "nowhere"
    hostile.query_params["workflow"] = "WF-1&x=<script>"
    hostile.run()
    check(hostile)
    assert hostile.sidebar.radio(key="page").value == "Dashboard"


def test_the_timeline_shows_only_states_the_workflow_has_entered(lab) -> None:
    # Presentation (2026-11-15): the stepper is built from recorded state.changed events, never predicted.
    wid = lab.submit()
    page = text(lab.portal(BUSINESS, acting="STF-006", page="Workflow details", workflow=wid))
    assert "business_analysis ·" in page and "risk_consultation ·" not in page
    lab.run()
    page = text(lab.portal(BUSINESS, acting="STF-006", page="Workflow details", workflow=wid))
    order = [page.index(f"{state} ·") for state in ("business_analysis", "risk_consultation",
                                                    "business_consolidation", "awaiting_risk_review")]
    assert order == sorted(order)
    assert "awaiting_business_decision ·" not in page and "approved_for_planning ·" not in page
