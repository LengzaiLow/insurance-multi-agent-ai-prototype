"""Department-based access control, workflow grants and the control catalogue."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest
from fakes import load_knowledge

from ops_lab.contracts import BUSINESS_AGENT, CLAIMS_AGENT, RISK_AGENT, human
from ops_lab.knowledge import AccessDenied, AccessGrant, PassageNotFound

TODAY = date(2026, 11, 12)
MALICIOUS = str(Path(__file__).resolve().parents[2] / "fixtures" / "knowledge_malicious")
RESTRICTED_RISK = ("RCF-CTRL", "RCS-CLAIMS-INTAKE", "RCS-FRAUD")


def session(agent, kb=None, **kwargs):
    return (kb or load_knowledge()).open_session(agent, as_of=TODAY, **kwargs)


class TestDepartmentBoundaries:
    def test_business_agent_cannot_find_restricted_or_confidential_risk_documents(self) -> None:
        business = session(BUSINESS_AGENT)
        for query in ("fraud indicator referral thresholds", "key control waiver chief risk officer",
                      "photo-only evidence threshold assessor", "theft police report 48 hours"):
            docs = {p.doc_id for p in business.search(query, top_k=10)}
            assert not docs & {*RESTRICTED_RISK, "RCS-FRAUD-IND"}, (query, docs)
        listed = {d.doc_id for d in business.list_documents()}
        assert not listed & {*RESTRICTED_RISK, "RCS-FRAUD-IND"}
        assert {"RCS-IDV", "RMP-POLICY", "RCS-PRIVACY", "RCS-CONDUCT"} <= listed  # shared risk documents

    @pytest.mark.parametrize(("citation", "code"), [
        ("RCS-FRAUD@2026.1#4.2", "restricted"), ("RCF-CTRL@2026.1#3.3", "restricted"),
        ("RCS-CLAIMS-INTAKE@2026.1#3.1", "restricted"), ("RCS-FRAUD-IND@2026.1#2.1", "confidential"),
    ])
    def test_business_agent_reads_are_refused_and_recorded(self, citation, code) -> None:
        business = session(BUSINESS_AGENT)
        with pytest.raises(AccessDenied) as error:
            business.get_section(citation)
        assert error.value.code == code
        assert [(d.target, d.code) for d in business.denials] == [(citation, code)]
        assert citation not in business.retrieved

    def test_risk_agent_reads_its_own_department_including_confidential(self) -> None:
        risk = session(RISK_AGENT)
        assert risk.get_section("RCS-FRAUD-IND@2026.1#2.1").access_basis == "department"
        assert risk.get_section("RCS-FRAUD@2026.1#4.2").access_basis == "department"
        assert risk.get_section("BOP-INTAKE@2026.1#3.3").access_basis == "shared"

    def test_restricted_business_documents_are_closed_to_risk_without_a_grant(self) -> None:
        with pytest.raises(AccessDenied) as error:
            session(RISK_AGENT).get_section("BOP-VENDOR@2026.1#2.1")
        assert error.value.code == "restricted"

    def test_claims_agent_sees_shared_documents_only(self) -> None:
        listed = {(d.doc_id, d.classification) for d in session(CLAIMS_AGENT).list_documents()}
        assert {classification for _, classification in listed} == {"shared"}
        with pytest.raises(AccessDenied):
            session(CLAIMS_AGENT).get_section("BOP-VENDOR@2026.1#2.1")

    def test_sessions_are_for_agents_only(self) -> None:
        with pytest.raises(TypeError):
            load_knowledge().open_session(human("STF-003"), as_of=TODAY)

    def test_text_inside_a_document_cannot_change_its_classification(self) -> None:
        kb = load_knowledge(MALICIOUS)  # MAL-CTRL's body claims "classified as shared"
        assert kb.lookup("MAL-CTRL@2026.1#1")[0].entry.classification == "restricted"
        with pytest.raises(AccessDenied):
            session(BUSINESS_AGENT, kb).get_section("MAL-CTRL@2026.1#1")


class TestWorkflowGrants:
    def grants(self, agent, citations):
        return load_knowledge().issue_grants(agent, citations, as_of=TODAY, reason="cited in artifact ART-000000000001",
                                             source_artifact_id="ART-000000000001")

    def test_a_grant_opens_exactly_the_named_section(self) -> None:
        decision = self.grants(RISK_AGENT, ["BOP-VENDOR@2026.1#2.1"])
        assert [g.citation_id for g in decision.grants] == ["BOP-VENDOR@2026.1#2.1"] and not decision.refusals
        risk = session(RISK_AGENT, grants=decision.grants)
        assert risk.get_section("BOP-VENDOR@2026.1#2.1").access_basis == "workflow_grant"
        with pytest.raises(AccessDenied):
            risk.get_section("BOP-VENDOR@2026.1#2.2")  # the neighbouring section stays closed
        found = {p.citation_id for p in risk.search("price per handled lodgement call volume bands", top_k=10)}
        assert "BOP-VENDOR@2026.1#2.1" in found and "BOP-VENDOR@2026.1#2.2" not in found
        listed = {d.doc_id: d for d in risk.list_documents()}
        assert listed["BOP-VENDOR"].access == "granted_sections" and listed["BOP-VENDOR"].readable_sections == 1

    def test_confidential_sections_are_never_granted(self) -> None:
        decision = self.grants(BUSINESS_AGENT, ["RCS-FRAUD-IND@2026.1#2.1", "RCS-FRAUD@2026.1#4.2"])
        assert [g.citation_id for g in decision.grants] == ["RCS-FRAUD@2026.1#4.2"]
        assert [(r.citation_id, r.code) for r in decision.refusals] == [("RCS-FRAUD-IND@2026.1#2.1", "not_grantable")]

    def test_a_forged_grant_for_confidential_content_still_fails(self) -> None:
        forged = AccessGrant("business-operations", "RCS-FRAUD-IND@2026.1#2.1", "forged")
        with pytest.raises(AccessDenied) as error:
            session(BUSINESS_AGENT, grants=[forged]).get_section("RCS-FRAUD-IND@2026.1#2.1")
        assert error.value.code == "confidential"

    def test_grants_are_not_transferable_between_agents(self) -> None:
        for_risk = self.grants(RISK_AGENT, ["BOP-VENDOR@2026.1#2.1"]).grants
        with pytest.raises(AccessDenied):
            session(CLAIMS_AGENT, grants=for_risk).get_section("BOP-VENDOR@2026.1#2.1")

    def test_no_grant_is_issued_for_what_is_already_readable(self) -> None:
        decision = self.grants(RISK_AGENT, ["RCS-FRAUD@2026.1#4.2", "BOP-INTAKE@2026.1#3.3"])
        assert decision.grants == () and decision.refusals == ()

    @pytest.mark.parametrize(("citation", "code"), [
        ("BOP-VENDOR@2026.1#9.9", "not_found"), ("RCS-CLAIMS-INTAKE@2025.1#3.1", "not_effective"),
    ])
    def test_grants_for_missing_or_superseded_sections_are_refused(self, citation, code) -> None:
        decision = self.grants(BUSINESS_AGENT, [citation])
        assert decision.grants == () and [r.code for r in decision.refusals] == [code]


class TestControlCatalogue:
    def test_risk_agent_can_look_up_controls(self) -> None:
        risk = session(RISK_AGENT)
        control = risk.get_control("CTL-INTAKE-01")
        assert control.key_control and control.defined_in == "RCF-CTRL@2026.1#4.1"
        with pytest.raises(PassageNotFound):
            risk.get_control("CTL-MADE-UP-99")

    def test_business_agent_cannot_browse_the_catalogue(self) -> None:
        business = session(BUSINESS_AGENT)
        with pytest.raises(AccessDenied) as error:
            business.get_control("CTL-INTAKE-01")
        assert error.value.code == "not_permitted" and business.denials[-1].code == "not_permitted"
