"""M2 inside the workflow: scoped sessions, grants, citation checks, evidence records, approvals."""

from __future__ import annotations

from datetime import UTC, date, datetime

import pytest
from fakes import (
    AI_OPERATOR,
    DEFAULT_FINDINGS,
    ScriptedBusinessAgent,
    ScriptedRiskAgent,
    TickingClock,
    assessment_for,
    faithful_consolidation,
    sample_analysis,
)

from ops_lab.agents.ports import RiskConsultationCompleted
from ops_lab.contracts import ORCHESTRATOR, EvidencedStatement, ReviewPackage, human
from ops_lab.ids import new_id
from ops_lab.knowledge import AccessDenied
from ops_lab.workflows import ApprovalRefused

pytestmark = pytest.mark.integration

RISK_CITATIONS = ("RCS-FRAUD@2026.1#4.2", "RCS-CLAIMS-INTAKE@2026.1#3.1", "RCS-CLAIMS-INTAKE@2026.1#5.2")


def rejection_errors(lab, wid) -> list[str]:
    return [e.data["error"] for e in lab.store.list_events(wid) if e.event_type == "step.output_rejected"]


def analysis_citing(*citations: str):
    return sample_analysis(intended_benefits=(EvidencedStatement(statement="Evidence.", citations=citations),))


def findings_with(**update):
    return (DEFAULT_FINDINGS[0].model_copy(update=update), *DEFAULT_FINDINGS[1:])


# ---------------------------------------------------------------------- the evidence trail


def test_every_agent_step_leaves_a_pinned_evidence_record(lab) -> None:
    wid = lab.submit_and_run().workflow_id
    records = lab.evidence_records(wid)
    assert set(records) == {"business_analysis", "risk_consultation", "business_consolidation"}

    analysis = records["business_analysis"]
    assert (analysis.agent_id, analysis.as_of, analysis.cited_citation_ids) == (
        "business-operations", date(2026, 11, 12), ("BOP-METRICS@2026.1#2.1",))
    risk = records["risk_consultation"]
    # Findings' citations, then the evidence for the "no material weakness" conclusions (CHG-1, CHG-5).
    assert risk.cited_citation_ids == (*RISK_CITATIONS, "RCS-PRIVACY@2026.1#2.1", "RCS-CONDUCT@2026.1#4")
    assert risk.grants == ()
    assert {p.access_basis for p in risk.passages} == {"department", "shared"}  # no grant was needed
    # M7 provenance: the scripted agent never looked a control up; validation records the controls
    # its output named separately (before the fix these appeared as lookups).
    assert risk.controls_checked == ()
    assert risk.controls_named == ("CTL-FRAUD-02", "CTL-INTAKE-01", "CTL-EVID-03")
    assert risk.control_definitions_shown == () and {p.exposure for p in risk.passages} == {None}  # no model tools
    # The Business Agent may read the restricted risk sections the assessment cites, and only those.
    consolidation = records["business_consolidation"]
    assert tuple(g.citation_id for g in consolidation.grants) == RISK_CITATIONS
    assert all(g.reason.startswith("cited in risk assessment ART-") for g in consolidation.grants)
    assert {r.corpus_sha256 for r in records.values()} == {lab.knowledge.corpus_sha256}

    request = lab.store.list_messages(wid, message_type="consultation_request")[-1].payload
    response = lab.store.list_messages(wid, message_type="consultation_response")[-1].payload
    package = lab.approvals.open_checkpoint(wid).package.content
    record_ids = {a.content.step_state: a.artifact_id for a in lab.store.list_artifacts(wid, kind="retrieval_record")}
    assert request.evidence_ref.artifact_id == record_ids["business_analysis"]
    assert response.evidence_ref.artifact_id == record_ids["risk_consultation"]
    assert [r.artifact_id for r in package.evidence_refs] == [
        record_ids["business_analysis"], record_ids["risk_consultation"], record_ids["business_consolidation"]]
    lab.risk_decide(wid)
    assert lab.business_decide(wid).workflow.state == "approved_for_planning"


def test_injected_document_text_never_reaches_the_agent(make_lab) -> None:
    seen = []

    def reads_feedback(request, knowledge):
        seen.append(knowledge.get_section("BOP-CX@2026.1#3").text)
        return analysis_citing("BOP-CX@2026.1#3")

    lab = make_lab(business=ScriptedBusinessAgent(analyses=[reads_feedback]))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "awaiting_risk_review"
    assert "postcode 2999" not in seen[0] and "withheld" in seen[0]
    assert [i.location for i in lab.evidence_records(wid)["business_analysis"].injections_withheld] == [
        "BOP-CX@2026.1#3"]


# ---------------------------------------------------------------------- fabricated citations


@pytest.mark.parametrize(("business", "code"), [
    (ScriptedBusinessAgent(analyses=[analysis_citing("BOP-METRICS@2026.1#9.9")] * 3), "unknown_section"),
    (ScriptedBusinessAgent(reads_cited=False), "not_retrieved"),  # cites BOP-METRICS 2.1 without reading it
    (ScriptedBusinessAgent(analyses=[analysis_citing("RCS-FRAUD@2026.1#4.2")] * 3), "not_authorised"),
    (ScriptedBusinessAgent(analyses=[analysis_citing("BOP-INTAKE@2025.1#3.3")] * 3), "not_effective"),
])
def test_unverifiable_business_citations_never_reach_risk(make_lab, business, code) -> None:
    lab = make_lab(business=business)
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "business_analysis_failed"
    errors = rejection_errors(lab, wid)
    assert len(errors) == 3 and all(code in error for error in errors)
    assert lab.risk.inputs == [] and lab.store.list_messages(wid, message_type="consultation_request") == []


def test_unread_risk_citations_are_rejected(make_lab) -> None:
    lab = make_lab(risk=ScriptedRiskAgent(reads_cited=False))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "risk_consultation_failed"
    assert all("not_retrieved" in error for error in rejection_errors(lab, wid))
    assert "risk_assessment" not in lab.artifact_kinds(wid)


@pytest.mark.parametrize(("control", "code"), [("CTL-MADE-UP-99", "unknown_control"), ("CTL-INTAKE-00", "retired_control")])
def test_findings_must_reference_active_controls(make_lab, control, code) -> None:
    bad = lambda request: RiskConsultationCompleted(  # noqa: E731
        assessment=assessment_for(request, findings=findings_with(control_ids=(control,))))
    lab = make_lab(risk=ScriptedRiskAgent([bad] * 3))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "risk_consultation_failed"
    assert all(code in error for error in rejection_errors(lab, wid))


# ---------------------------------------------------------------------- confidential content


def test_the_risk_agent_cannot_pass_confidential_text_to_the_business(make_lab) -> None:
    def leaky(request, knowledge):
        secret = knowledge.get_section("RCS-FRAUD-IND@2026.1#2.1").text
        return RiskConsultationCompleted(assessment=assessment_for(
            request, findings=findings_with(description=f"Referral rules: {secret}")))

    lab = make_lab(risk=ScriptedRiskAgent([leaky] * 3))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "risk_consultation_failed"
    errors = rejection_errors(lab, wid)
    assert all("RCS-FRAUD-IND@2026.1#2.1: confidential_disclosure" in error for error in errors)
    everything_recorded = " ".join(str(e.data) for e in lab.store.list_events(wid))
    assert "65 or more" not in everything_recorded  # the audit log never repeats the secret


def test_confidential_evidence_can_be_cited_but_is_never_shown_to_the_business(make_lab) -> None:
    cites_confidential = lambda request: RiskConsultationCompleted(assessment=assessment_for(  # noqa: E731
        request, findings=findings_with(citations=("RCS-FRAUD@2026.1#4.2", "RCS-FRAUD-IND@2026.1#2.2"))))
    attempts = []

    def curious_consolidation(request, knowledge):
        try:
            knowledge.get_section("RCS-FRAUD-IND@2026.1#2.2")
        except AccessDenied as exc:
            attempts.append(exc.code)
        return faithful_consolidation(request)

    lab = make_lab(risk=ScriptedRiskAgent([cites_confidential]),
                   business=ScriptedBusinessAgent(consolidations=[curious_consolidation]))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "awaiting_risk_review"  # the Risk Officer can review it
    assert attempts == ["confidential"]
    consolidation = lab.evidence_records(wid)["business_consolidation"]
    assert "RCS-FRAUD-IND@2026.1#2.2" not in {g.citation_id for g in consolidation.grants}
    assert {(d.target, d.code) for d in consolidation.denials} == {
        ("RCS-FRAUD-IND@2026.1#2.2", "not_grantable"), ("RCS-FRAUD-IND@2026.1#2.2", "confidential")}


# ---------------------------------------------------------------------- workflow grants


def test_restricted_business_evidence_is_granted_to_risk_section_by_section(make_lab) -> None:
    probes = {}

    def risk_reads_the_cited_contract_terms(request, knowledge):
        probes["granted"] = knowledge.get_section("BOP-VENDOR@2026.1#2.1").access_basis
        try:
            knowledge.get_section("BOP-VENDOR@2026.1#2.2")
        except AccessDenied as exc:
            probes["neighbour"] = exc.code
        return RiskConsultationCompleted(assessment=assessment_for(request))

    lab = make_lab(business=ScriptedBusinessAgent(analyses=[analysis_citing("BOP-VENDOR@2026.1#2.1")]),
                   risk=ScriptedRiskAgent([risk_reads_the_cited_contract_terms]))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "awaiting_risk_review"
    assert probes == {"granted": "workflow_grant", "neighbour": "restricted"}
    risk = lab.evidence_records(wid)["risk_consultation"]
    analysis_id = lab.store.list_artifacts(wid, kind="business_analysis")[-1].artifact_id
    assert [(g.citation_id, g.source_artifact_id) for g in risk.grants] == [("BOP-VENDOR@2026.1#2.1", analysis_id)]


def test_consolidation_may_cite_granted_risk_sections_only(make_lab) -> None:
    def cites(citation):
        def consolidation(request):
            return faithful_consolidation(request).model_copy(update={
                "benefits": (EvidencedStatement(statement="Mitigation basis.", citations=(citation,)),)})
        return consolidation

    granted = make_lab(business=ScriptedBusinessAgent(consolidations=[cites("RCS-FRAUD@2026.1#4.2")]))
    wid = granted.submit_and_run().workflow_id
    assert granted.state(wid) == "awaiting_risk_review"
    assert granted.evidence_records(wid)["business_consolidation"].cited_citation_ids == ("RCS-FRAUD@2026.1#4.2",)
    granted.close()

    other = make_lab(business=ScriptedBusinessAgent(consolidations=[cites("RCF-CTRL@2026.1#3.3")] * 3))
    wid = other.submit_and_run().workflow_id
    assert other.state(wid) == "business_consolidation_failed"
    assert all("not_authorised" in error for error in rejection_errors(other, wid))


# ---------------------------------------------------------------------- versions in force


def test_guidance_is_applied_as_it_stood_when_the_proposal_was_submitted(make_lab) -> None:
    """A proposal submitted on 1 May 2026 is assessed against the 2025.1 intake standard."""
    old_standard = lambda request: RiskConsultationCompleted(assessment=assessment_for(  # noqa: E731
        request, findings=(DEFAULT_FINDINGS[0],
                           DEFAULT_FINDINGS[1].model_copy(update={"citations": ("RCS-CLAIMS-INTAKE@2025.1#3.1",)}),
                           DEFAULT_FINDINGS[2].model_copy(update={"citations": ("RCS-CLAIMS-INTAKE@2025.1#5.2",)}))))
    no_kpi_yet = sample_analysis(intended_benefits=())  # the Q3 KPI report did not exist on 1 May
    lab = make_lab(clock=TickingClock(datetime(2026, 5, 1, 9, 0, tzinfo=UTC)),
                   business=ScriptedBusinessAgent(analyses=[no_kpi_yet, no_kpi_yet]),
                   risk=ScriptedRiskAgent([*[lambda request: RiskConsultationCompleted(
                       assessment=assessment_for(request))] * 3, old_standard]))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "risk_consultation_failed"  # 2026.1 citations were not yet in force
    assert all("not_effective" in error for error in rejection_errors(lab, wid))

    lab.workflows.retry(wid, actor=human(AI_OPERATOR), reason="Re-assess against the standard in force.")
    assert lab.engine.run_workflow(wid).state == "awaiting_risk_review"
    risk = lab.evidence_records(wid)["risk_consultation"]
    assert risk.as_of == date(2026, 5, 1)
    assert "RCS-CLAIMS-INTAKE@2025.1#3.1" in risk.cited_citation_ids


# ---------------------------------------------------------------------- budgets and the approval gate


def test_retrieval_budget_exhaustion_is_a_failed_attempt(make_lab) -> None:
    def scraper(request, knowledge):
        for i in range(100):
            knowledge.search(f"claims {i}")
        return RiskConsultationCompleted(assessment=assessment_for(request))

    lab = make_lab(risk=ScriptedRiskAgent([scraper] * 3))
    wid = lab.submit_and_run().workflow_id
    assert lab.state(wid) == "risk_consultation_failed"
    failures = [e.data["error"] for e in lab.store.list_events(wid) if e.event_type == "step.failed"]
    assert len(failures) == 3 and all("search_budget" in f for f in failures)


def test_the_approval_service_reverifies_the_evidence_trail(lab) -> None:
    wid = lab.submit_and_run().workflow_id
    genuine = lab.approvals.open_checkpoint(wid).package
    lab.approvals._require_completed_consultation(genuine)  # the real package passes

    stripped: ReviewPackage = genuine.content.model_copy(update={"evidence_refs": genuine.content.evidence_refs[:1]})
    with lab.store.transaction() as tx:
        forged = tx.insert_artifact(artifact_id=new_id("ART"), workflow_id=wid, revision=1, content=stripped,
                                    producer=ORCHESTRATOR)
    with pytest.raises(ApprovalRefused) as refusal:
        lab.approvals._require_completed_consultation(forged)
    assert refusal.value.code == "evidence_not_verified"
