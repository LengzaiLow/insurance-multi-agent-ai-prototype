"""Only passages actually retrieved from authorised, in-force documents are citable."""

from __future__ import annotations

from datetime import date

import pytest
from fakes import DEFAULT_FINDINGS, load_knowledge, sample_analysis
from pydantic import ValidationError

from ops_lab.contracts import BUSINESS_AGENT, RISK_AGENT, EvidencedStatement, QuestionResponse, RiskAssessment
from ops_lab.contracts.evidence import PassageRecord, RetrievalRecord
from ops_lab.knowledge import AccessDenied, collect_citations, collect_control_ids, collect_text

TODAY = date(2026, 11, 12)


def session(agent=RISK_AGENT, **kwargs):
    return load_knowledge().open_session(agent, as_of=TODAY, workflow_id="WF-0001", revision=1,
                                         step_state="risk_consultation", **kwargs)


def codes(report):
    return {p.citation_id: p.code for p in report.problems}


class TestCitationVerification:
    def test_retrieved_passages_are_citable_whether_searched_or_fetched(self) -> None:
        risk = session()
        searched = risk.search("theft claim police report number deadline", top_k=3)[0].citation_id
        fetched = risk.get_section("RMP-POLICY@2026.1#5.1").citation_id
        report = risk.verify_citations([searched, fetched])
        assert report.ok and report.verified == (searched, fetched)

    @pytest.mark.parametrize(("citation", "code"), [
        ("RCS-IDV@2026.1#9.9", "unknown_section"),  # invented section number
        ("RCS-MADEUP@2026.1#1", "unknown_section"),  # invented document
        ("RCS-IDV@2026.9#3.2", "unknown_section"),  # invented version
        ("RCS-IDV 3.2", "malformed"),
        ("rcs-idv@2026.1#3.2", "malformed"),
        ("RCS-IDV@2025.1#3.2", "not_effective"),  # real, but superseded
        ("RCS-IDV@2027.1#3.2", "not_effective"),  # real, but not yet in force
        ("RCS-IDV@2026.1#3.2", "not_retrieved"),  # real and readable, but never retrieved
    ])
    def test_fabricated_or_unread_citations_fail(self, citation, code) -> None:
        assert codes(session().verify_citations([citation])) == {citation: code}

    def test_restricted_citations_fail_for_an_unauthorised_agent(self) -> None:
        business = load_knowledge().open_session(BUSINESS_AGENT, as_of=TODAY)
        report = business.verify_citations(["RCS-FRAUD@2026.1#4.2", "RCS-FRAUD-IND@2026.1#2.1"])
        assert set(codes(report).values()) == {"not_authorised"}

    def test_retrieval_does_not_carry_over_between_sessions(self) -> None:
        first = session()
        first.get_section("RCS-FRAUD@2026.1#4.2")
        assert codes(session().verify_citations(["RCS-FRAUD@2026.1#4.2"])) == {"RCS-FRAUD@2026.1#4.2": "not_retrieved"}

    def test_a_refused_read_never_makes_a_citation_valid(self) -> None:
        business = load_knowledge().open_session(BUSINESS_AGENT, as_of=TODAY)
        with pytest.raises(AccessDenied):
            business.get_section("RCS-FRAUD@2026.1#4.2")
        assert not business.verify_citations(["RCS-FRAUD@2026.1#4.2"]).ok

    def test_control_ids_must_be_active_catalogue_entries(self) -> None:
        problems = {p.citation_id: p.code for p in session().verify_controls(
            ["CTL-INTAKE-01", "CTL-MADE-UP-99", "CTL-INTAKE-00"])}
        assert problems == {"CTL-MADE-UP-99": "unknown_control", "CTL-INTAKE-00": "retired_control"}


class TestCollectors:
    def test_citations_are_found_in_nested_outputs(self) -> None:
        analysis = sample_analysis(intended_benefits=(
            EvidencedStatement(statement="a", citations=("BOP-METRICS@2026.1#2.1", "BOP-CX@2026.1#2.1")),
            EvidencedStatement(statement="b", citations=("BOP-METRICS@2026.1#2.1",)),
        ))
        assert collect_citations(analysis) == ("BOP-METRICS@2026.1#2.1", "BOP-CX@2026.1#2.1")
        assessment = RiskAssessment(
            consultation_request_id="MSG-00000000000A", findings=DEFAULT_FINDINGS, completeness="complete",
            produced_by="model", question_responses=(QuestionResponse(question_id="Q-1", answer="a"),),
        )
        assert collect_citations(assessment) == (
            "RCS-FRAUD@2026.1#4.2", "RCS-CLAIMS-INTAKE@2026.1#3.1", "RCS-CLAIMS-INTAKE@2026.1#5.2")
        assert collect_control_ids(assessment) == ("CTL-FRAUD-02", "CTL-INTAKE-01", "CTL-EVID-03")
        assert "Theft claims lodged without a police report number" in collect_text(assessment)


class TestRetrievalRecords:
    def test_the_record_pins_exactly_what_was_retrieved(self) -> None:
        risk = session()
        risk.search("photo-only damage evidence threshold", top_k=2)
        risk.get_section("RCS-FRAUD-IND@2026.1#2.1")
        with pytest.raises(AccessDenied):
            risk.get_section("BOP-VENDOR@2026.1#2.1")
        record = risk.to_record(cited=["RCS-FRAUD-IND@2026.1#2.1"])
        kb = load_knowledge()
        assert {p.citation_id for p in record.passages} == set(risk.retrieved)
        for passage in record.passages:
            assert passage.sha256 == kb.lookup(passage.citation_id)[1].sha256
        assert [(d.target, d.code) for d in record.denials] == [("BOP-VENDOR@2026.1#2.1", "restricted")]
        assert record.queries[0].result_citation_ids == tuple(p.citation_id for p in record.passages[:2])
        assert record.corpus_sha256 == kb.corpus_sha256 and record.as_of == TODAY

    def test_a_record_cannot_claim_citations_it_never_retrieved(self) -> None:
        with pytest.raises(ValidationError, match="never retrieved"):
            session().to_record(cited=["RCS-FRAUD@2026.1#4.2"])

    def test_a_record_cannot_claim_confidential_access_through_a_grant(self) -> None:
        with pytest.raises(ValidationError, match="can only be read by its department"):
            RetrievalRecord(
                workflow_id="WF-0001", revision=1, step_state="business_consolidation", agent_id="business-operations",
                department="business_operations", as_of=TODAY, corpus_sha256="a" * 64,
                passages=(PassageRecord(citation_id="RCS-FRAUD-IND@2026.1#2.1", sha256="b" * 64,
                                        owner_department="risk_compliance", classification="confidential",
                                        access_basis="department"),
                          PassageRecord(citation_id="RCS-FRAUD-IND@2026.1#2.2", sha256="b" * 64,
                                        owner_department="risk_compliance", classification="confidential",
                                        access_basis="shared")),
            )

    def test_only_workflow_sessions_produce_records(self) -> None:
        with pytest.raises(ValueError):
            load_knowledge().open_session(RISK_AGENT, as_of=TODAY).to_record()


class TestConfidentialLeaks:
    def test_verbatim_quotes_of_confidential_passages_are_detected(self) -> None:
        risk = session()
        passage = risk.get_section("RCS-FRAUD-IND@2026.1#2.1")
        quoted = "Note: " + " ".join(passage.text.split()[:14])
        assert [cid for cid, _ in risk.confidential_leaks([quoted])] == ["RCS-FRAUD-IND@2026.1#2.1"]

    def test_short_or_paraphrased_mentions_are_not_leaks(self) -> None:
        risk = session()
        risk.get_section("RCS-FRAUD-IND@2026.1#2.1")
        safe = ["Claims above the confidential referral threshold are referred before payment.",
                "A score of 65 or more"]  # 6 words: below the 8-word verbatim threshold
        assert risk.confidential_leaks(safe) == []

    def test_restricted_but_not_confidential_quotes_are_allowed(self) -> None:
        risk = session()
        passage = risk.get_section("RCS-FRAUD@2026.1#4.2")
        assert risk.confidential_leaks([passage.text]) == []
