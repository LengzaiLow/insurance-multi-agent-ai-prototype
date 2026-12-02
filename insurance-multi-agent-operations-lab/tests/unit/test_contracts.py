"""Message and artifact contracts: structure, statuses, evidence rules and routing."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from fakes import DEFAULT_FINDINGS, sample_proposal
from pydantic import ValidationError

from ops_lab.canonical import canonical_json, sha256_text
from ops_lab.contracts import (
    APPROVAL_SERVICE,
    BUSINESS_AGENT,
    CLAIMS_AGENT,
    ORCHESTRATOR,
    RISK_AGENT,
    WORKFLOW_SERVICE,
    AgentPrincipal,
    ApprovalDecisionRecord,
    ApprovalRequest,
    ArtifactRef,
    ClaimReviewRequest,
    ClaimReviewResult,
    ConsolidatedRecommendation,
    ConsultationQuestion,
    ConsultationRequest,
    ConsultationResponse,
    ContractViolation,
    ControlEffect,
    DecisionPackage,
    HumanPrincipal,
    MessageEnvelope,
    MitigationProposal,
    ProcessChangeProposal,
    ProposedChange,
    QuestionResponse,
    ReviewPackage,
    RiskAssessment,
    RiskFinding,
    RoleQueue,
    StatusNotice,
    SystemPrincipal,
    TaskAssignment,
    check_artifact_producer,
    human,
)
from ops_lab.contracts.artifacts import ARTIFACT_ADAPTER

NOW = datetime(2026, 11, 12, 9, 0, tzinfo=UTC)


def ref(kind: str, n: int = 1) -> ArtifactRef:
    return ArtifactRef(artifact_id=f"ART-{n:012X}", artifact_kind=kind, sha256=f"{n:064x}")


def envelope(sender, recipient, payload) -> MessageEnvelope:
    return MessageEnvelope(
        message_id="MSG-00000000000A", workflow_id="WF-0001", revision=1, sender=sender, recipient=recipient,
        created_at=NOW, payload=payload,
    )


def consultation_request() -> ConsultationRequest:
    return ConsultationRequest(
        proposal_ref=ref("proposal", 1), analysis_ref=ref("business_analysis", 2),
        questions=(ConsultationQuestion(question_id="Q-1", question="Identify control weaknesses.", mandated=True),),
        changes_in_scope=("CHG-1",),
    )


def completed_response() -> ConsultationResponse:
    return ConsultationResponse(
        request_message_id="MSG-00000000000B", outcome="completed", assessment_ref=ref("risk_assessment", 3)
    )


def failed_response() -> ConsultationResponse:
    return ConsultationResponse(request_message_id="MSG-00000000000B", outcome="failed", reason="model unavailable")


def decision_record(checkpoint: str = "risk_review", decision: str = "accept") -> ApprovalDecisionRecord:
    return ApprovalDecisionRecord(
        approval_id="APR-00000000000C", checkpoint=checkpoint, decision=decision, rationale="Evidence reviewed.",
        reviewed_artifact_sha256="a" * 64,
    )


def complete_assessment(**overrides) -> RiskAssessment:
    data = dict(
        consultation_request_id="MSG-00000000000B", findings=DEFAULT_FINDINGS,
        question_responses=(QuestionResponse(question_id="Q-1", answer="See findings.", finding_ids=("RF-1",)),),
        completeness="complete", produced_by="model",
    )
    data.update(overrides)
    return RiskAssessment(**data)


# ---------------------------------------------------------------------- structure


class TestStructure:
    def test_contracts_are_immutable(self) -> None:
        proposal = sample_proposal()
        with pytest.raises(ValidationError):
            proposal.title = "changed"  # type: ignore[misc]

    def test_unknown_fields_are_rejected(self) -> None:
        with pytest.raises(ValidationError, match="Extra inputs"):
            ProposedChange(change_id="CHG-1", summary="x", approved=True)  # type: ignore[call-arg]

    @pytest.mark.parametrize(
        ("factory", "message"),
        [
            (lambda: HumanPrincipal(staff_id="STF-1"), "pattern"),
            (lambda: AgentPrincipal(agent_id="underwriting"), "literal"),
            (lambda: ArtifactRef(artifact_id="ART-1", artifact_kind="proposal", sha256="a" * 64), "pattern"),
            (lambda: ArtifactRef(artifact_id="ART-000000000001", artifact_kind="proposal", sha256="A" * 64), "pattern"),
            (lambda: ArtifactRef(artifact_id="ART-000000000001", artifact_kind="memo", sha256="a" * 64), "literal"),
        ],
    )
    def test_identifier_formats_are_enforced(self, factory, message) -> None:
        with pytest.raises(ValidationError, match=message):
            factory()

    def test_regexes_reject_non_ascii_digits(self) -> None:
        with pytest.raises(ValidationError):
            HumanPrincipal(staff_id="STF-١٢٣")  # Arabic-Indic digits

    def test_duplicate_change_ids_are_rejected(self) -> None:
        change = ProposedChange(change_id="CHG-1", summary="x")
        with pytest.raises(ValidationError, match="duplicate change IDs"):
            ProcessChangeProposal(
                title="t", process_area="motor_claims_intake", problem_statement="p",
                proposed_changes=(change, change), submitted_by="STF-001",
            )

    def test_envelope_round_trip_restores_exact_principal_classes(self) -> None:
        original = envelope(BUSINESS_AGENT, RISK_AGENT, consultation_request())
        restored = MessageEnvelope.model_validate_json(original.model_dump_json())
        assert restored == original
        assert isinstance(restored.sender, AgentPrincipal)
        assert isinstance(restored.payload, ConsultationRequest)


# ---------------------------------------------------------------------- statuses


class TestStatusesOnlyDescribeWhatHumansMustDo:
    def test_risk_assessment_status_cannot_say_approved(self) -> None:
        with pytest.raises(ValidationError):
            complete_assessment(status="Approved")
        assert complete_assessment().status == "Pending Human Risk Review"

    def test_recommendation_status_cannot_say_approved(self) -> None:
        with pytest.raises(ValidationError):
            ConsolidatedRecommendation(
                risk_assessment_ref=ref("risk_assessment"), summary="s", decision_requested="d",
                produced_by="model", status="Approved",
            )

    def test_review_package_can_only_wrap_a_completed_consultation(self) -> None:
        with pytest.raises(ValidationError):
            ReviewPackage(
                workflow_id="WF-0001", revision=1, proposal_ref=ref("proposal", 1), analysis_ref=ref("business_analysis", 2),
                risk_assessment_ref=ref("risk_assessment", 3), recommendation_ref=ref("consolidated_recommendation", 4),
                consultation_response_id="MSG-00000000000B", consultation_outcome="incomplete",
            )

    def test_claim_review_result_keeps_v1_status(self) -> None:
        with pytest.raises(ValidationError):
            ClaimReviewResult(
                request_message_id="MSG-00000000000B", claim_id="CLM-1004", report_id="RVW-34D18D94B3",
                report_sha256="a" * 64, status="Approved",
            )


# ---------------------------------------------------------------------- risk evidence


class TestRiskAssessmentRules:
    def test_findings_require_controls_and_citations(self) -> None:
        base = DEFAULT_FINDINGS[0].model_dump()
        with pytest.raises(ValidationError):
            RiskFinding(**{**base, "control_ids": ()})
        with pytest.raises(ValidationError):
            RiskFinding(**{**base, "citations": ()})
        with pytest.raises(ValidationError):
            RiskFinding(**{**base, "control_ids": ("not-a-control",)})

    def test_deterministic_fallback_can_never_be_complete(self) -> None:
        with pytest.raises(ValidationError, match="fallback"):
            complete_assessment(produced_by="deterministic_fallback")
        partial = complete_assessment(produced_by="deterministic_fallback", completeness="incomplete")
        assert partial.completeness == "incomplete"

    def test_complete_needs_findings_or_an_explicit_rationale(self) -> None:
        with pytest.raises(ValidationError, match="findings or a no-material-findings rationale"):
            complete_assessment(findings=(), question_responses=(
                QuestionResponse(question_id="Q-1", answer="Nothing found."),))
        ok = complete_assessment(
            findings=(), no_material_findings_rationale="No proposed change touches a control.",
            question_responses=(QuestionResponse(question_id="Q-1", answer="Nothing found."),),
        )
        assert ok.highest_severity is None

    def test_complete_must_answer_questions(self) -> None:
        with pytest.raises(ValidationError, match="answer the consultation questions"):
            complete_assessment(question_responses=())

    def test_answers_must_reference_reported_findings(self) -> None:
        with pytest.raises(ValidationError, match="unknown findings"):
            complete_assessment(question_responses=(
                QuestionResponse(question_id="Q-1", answer="a", finding_ids=("RF-9",)),))

    def test_rationale_and_findings_are_mutually_exclusive(self) -> None:
        with pytest.raises(ValidationError, match="must be empty"):
            complete_assessment(no_material_findings_rationale="none")

    def test_highest_severity(self) -> None:
        assert complete_assessment().highest_severity == "critical"


# ---------------------------------------------------------------------- consultation messages


class TestConsultationMessages:
    def test_request_must_contain_the_mandated_question(self) -> None:
        with pytest.raises(ValidationError, match="mandated"):
            ConsultationRequest(
                proposal_ref=ref("proposal"), analysis_ref=ref("business_analysis", 2),
                questions=(ConsultationQuestion(question_id="Q-1", question="Anything?"),),
                changes_in_scope=("CHG-1",),
            )

    def test_request_refs_must_have_the_right_kinds(self) -> None:
        with pytest.raises(ValidationError, match="must reference a proposal"):
            ConsultationRequest(
                proposal_ref=ref("business_analysis"), analysis_ref=ref("business_analysis", 2),
                questions=(ConsultationQuestion(question_id="Q-1", question="q", mandated=True),),
                changes_in_scope=("CHG-1",),
            )

    def test_completed_response_must_reference_an_assessment(self) -> None:
        with pytest.raises(ValidationError, match="must reference its risk assessment"):
            ConsultationResponse(request_message_id="MSG-00000000000B", outcome="completed")

    def test_completed_response_cannot_carry_failure_details(self) -> None:
        with pytest.raises(ValidationError):
            ConsultationResponse(
                request_message_id="MSG-00000000000B", outcome="completed", assessment_ref=ref("risk_assessment"),
                reason="partly failed",
            )
        with pytest.raises(ValidationError):
            ConsultationResponse(
                request_message_id="MSG-00000000000B", outcome="completed", assessment_ref=ref("risk_assessment"),
                unanswered_question_ids=("Q-2",),
            )

    def test_failed_response_cannot_reference_an_assessment(self) -> None:
        with pytest.raises(ValidationError, match="cannot reference an assessment"):
            ConsultationResponse(
                request_message_id="MSG-00000000000B", outcome="failed", reason="x", assessment_ref=ref("risk_assessment")
            )

    @pytest.mark.parametrize("outcome", ["failed", "incomplete"])
    def test_unsuccessful_responses_must_say_why(self, outcome: str) -> None:
        with pytest.raises(ValidationError, match="must state why"):
            ConsultationResponse(request_message_id="MSG-00000000000B", outcome=outcome)

    def test_only_completed_is_successful(self) -> None:
        assert completed_response().is_successful
        assert not failed_response().is_successful
        partial = ConsultationResponse(request_message_id="MSG-00000000000B", outcome="incomplete", reason="r")
        assert not partial.is_successful


# ---------------------------------------------------------------------- approvals vocabulary


class TestApprovalContracts:
    def test_approval_request_role_and_package_must_match_checkpoint(self) -> None:
        ApprovalRequest(checkpoint="risk_review", required_role="risk_reviewer", package_ref=ref("review_package"))
        with pytest.raises(ValidationError, match="requires role"):
            ApprovalRequest(checkpoint="risk_review", required_role="business_approver", package_ref=ref("review_package"))
        with pytest.raises(ValidationError, match="must reference a decision_package"):
            ApprovalRequest(checkpoint="business_decision", required_role="business_approver",
                            package_ref=ref("review_package"))

    @pytest.mark.parametrize(("checkpoint", "decision"), [("risk_review", "approve"), ("business_decision", "accept"),
                                                          ("risk_review", "waive_control"), ("business_decision", "implement")])
    def test_decision_vocabulary_is_per_checkpoint(self, checkpoint: str, decision: str) -> None:
        with pytest.raises(ValidationError, match="is not valid"):
            decision_record(checkpoint, decision)

    def test_conditions_only_with_accept_with_conditions(self) -> None:
        with pytest.raises(ValidationError, match="conditions"):
            ApprovalDecisionRecord(
                approval_id="APR-00000000000C", checkpoint="risk_review", decision="accept_with_conditions",
                rationale="r", reviewed_artifact_sha256="a" * 64,
            )
        with pytest.raises(ValidationError, match="conditions"):
            ApprovalDecisionRecord(
                approval_id="APR-00000000000C", checkpoint="risk_review", decision="accept", rationale="r",
                conditions=("c",), reviewed_artifact_sha256="a" * 64,
            )

    def test_decision_package_with_conditions_needs_them(self) -> None:
        with pytest.raises(ValidationError, match="requires the risk conditions"):
            DecisionPackage(
                workflow_id="WF-0001", revision=1, review_package_ref=ref("review_package"),
                risk_approval_id="APR-00000000000C", risk_decision="accept_with_conditions", risk_reviewer_id="STF-003",
            )

    def test_recommendation_mitigations_must_reference_listed_findings(self) -> None:
        with pytest.raises(ValidationError, match="not in risk_finding_ids"):
            ConsolidatedRecommendation(
                risk_assessment_ref=ref("risk_assessment"), summary="s", decision_requested="d", produced_by="model",
                risk_finding_ids=("RF-1",), mitigation_proposals=(MitigationProposal(finding_id="RF-2", response="r"),),
            )


# ---------------------------------------------------------------------- routing


ALLOWED_ROUTES = [
    ("task_assignment", ORCHESTRATOR, RISK_AGENT,
     lambda: TaskAssignment(task="assess_consultation", step_state="risk_consultation", attempt=1)),
    ("consultation_request", BUSINESS_AGENT, RISK_AGENT, consultation_request),
    ("consultation_response", RISK_AGENT, BUSINESS_AGENT, completed_response),
    ("consultation_response (failed, by system)", ORCHESTRATOR, BUSINESS_AGENT, failed_response),
    ("claim_review_request", BUSINESS_AGENT, CLAIMS_AGENT,
     lambda: ClaimReviewRequest(claim_id="CLM-1004", purpose="Estimate the proposal's impact on a sample claim.")),
    ("claim_review_result", CLAIMS_AGENT, BUSINESS_AGENT,
     lambda: ClaimReviewResult(request_message_id="MSG-00000000000B", claim_id="CLM-1004",
                               report_id="RVW-34D18D94B3", report_sha256="a" * 64,
                               cited_clause_ids=("FMI-COMP@2025.1#3.3",))),
    ("approval_request", ORCHESTRATOR, RoleQueue(role="risk_reviewer"),
     lambda: ApprovalRequest(checkpoint="risk_review", required_role="risk_reviewer", package_ref=ref("review_package"))),
    ("approval_decision", human("STF-003"), APPROVAL_SERVICE, decision_record),
    ("status_notice", APPROVAL_SERVICE, human("STF-001"),
     lambda: StatusNotice(notice="workflow_closed", state="rejected", detail="Closed.")),
]

REFUSED_ROUTES = [
    ("risk agent sends a consultation request", RISK_AGENT, BUSINESS_AGENT, consultation_request),
    ("business agent answers its own consultation", BUSINESS_AGENT, BUSINESS_AGENT, completed_response),
    ("system manufactures a successful consultation", ORCHESTRATOR, BUSINESS_AGENT, completed_response),
    ("claims agent answers a risk consultation", CLAIMS_AGENT, BUSINESS_AGENT, completed_response),
    ("risk agent approves", RISK_AGENT, APPROVAL_SERVICE, decision_record),
    ("business agent approves", BUSINESS_AGENT, APPROVAL_SERVICE, decision_record),
    ("claims agent approves", CLAIMS_AGENT, APPROVAL_SERVICE, lambda: decision_record("business_decision", "approve")),
    ("orchestrator approves", ORCHESTRATOR, APPROVAL_SERVICE, decision_record),
    ("approval service approves itself", APPROVAL_SERVICE, APPROVAL_SERVICE, decision_record),
    ("human decision sent to an agent", human("STF-003"), RISK_AGENT, decision_record),
    ("agent raises an approval request", BUSINESS_AGENT, RoleQueue(role="risk_reviewer"),
     lambda: ApprovalRequest(checkpoint="risk_review", required_role="risk_reviewer", package_ref=ref("review_package"))),
    ("approval request to the wrong role", ORCHESTRATOR, RoleQueue(role="business_approver"),
     lambda: ApprovalRequest(checkpoint="risk_review", required_role="risk_reviewer", package_ref=ref("review_package"))),
    ("agent assigns tasks", BUSINESS_AGENT, RISK_AGENT,
     lambda: TaskAssignment(task="assess_consultation", step_state="risk_consultation", attempt=1)),
    ("agent sends a status notice", RISK_AGENT, human("STF-001"),
     lambda: StatusNotice(notice="workflow_closed", state="approved_for_planning", detail="Done.")),
    ("risk agent asks for a claim review", RISK_AGENT, CLAIMS_AGENT,
     lambda: ClaimReviewRequest(claim_id="CLM-1004", purpose="p")),
    ("claims result sent to the risk agent", CLAIMS_AGENT, RISK_AGENT,
     lambda: ClaimReviewResult(request_message_id="MSG-00000000000B", claim_id="CLM-1004",
                               report_id="RVW-34D18D94B3", report_sha256="a" * 64)),
]


class TestRouting:
    @pytest.mark.parametrize(("name", "sender", "recipient", "payload"), ALLOWED_ROUTES, ids=[r[0] for r in ALLOWED_ROUTES])
    def test_allowed_routes(self, name, sender, recipient, payload) -> None:
        assert envelope(sender, recipient, payload()).message_type == payload().message_type

    @pytest.mark.parametrize(("name", "sender", "recipient", "payload"), REFUSED_ROUTES, ids=[r[0] for r in REFUSED_ROUTES])
    def test_refused_routes(self, name, sender, recipient, payload) -> None:
        with pytest.raises(ValidationError):
            envelope(sender, recipient, payload())

    def test_routing_is_rechecked_when_a_stored_message_is_parsed(self) -> None:
        stored = envelope(human("STF-003"), APPROVAL_SERVICE, decision_record()).model_dump(mode="json")
        stored["sender"] = {"kind": "agent", "agent_id": "risk-compliance"}  # tampered sender
        with pytest.raises(ValidationError, match="may not send approval_decision"):
            MessageEnvelope.model_validate(stored)

    def test_naive_timestamps_are_rejected(self) -> None:
        with pytest.raises(ValidationError):
            MessageEnvelope(
                message_id="MSG-00000000000A", workflow_id="WF-0001", revision=1, sender=BUSINESS_AGENT,
                recipient=RISK_AGENT, created_at=datetime(2026, 11, 12, 9, 0), payload=consultation_request(),
            )


# ---------------------------------------------------------------------- artifact producers


class TestArtifactProducers:
    @pytest.mark.parametrize(
        ("kind", "producer"),
        [("proposal", human("STF-001")), ("business_analysis", BUSINESS_AGENT), ("risk_assessment", RISK_AGENT),
         ("consolidated_recommendation", BUSINESS_AGENT), ("review_package", ORCHESTRATOR),
         ("decision_package", APPROVAL_SERVICE)],
    )
    def test_each_kind_has_its_producer(self, kind, producer) -> None:
        check_artifact_producer(kind, producer)

    @pytest.mark.parametrize(
        ("kind", "producer"),
        [("proposal", BUSINESS_AGENT), ("risk_assessment", BUSINESS_AGENT), ("business_analysis", RISK_AGENT),
         ("review_package", BUSINESS_AGENT), ("review_package", APPROVAL_SERVICE),
         ("decision_package", ORCHESTRATOR), ("decision_package", RISK_AGENT),
         ("consolidated_recommendation", WORKFLOW_SERVICE), ("risk_assessment", SystemPrincipal(component="orchestrator"))],
    )
    def test_no_one_else_can_produce_it(self, kind, producer) -> None:
        with pytest.raises(ContractViolation):
            check_artifact_producer(kind, producer)


# ---------------------------------------------------------------------- control effects (M7)


def control_effect(change="CHG-1", control="CTL-INTAKE-01", effect="removed", **overrides) -> ControlEffect:
    data = {"change_id": change, "control_id": control, "effect": effect, "basis": "inferred",
            "rationale": "The change stops the control running for these claims.",
            "citations": ("RCS-CLAIMS-INTAKE@2026.1#3.1",)}
    return ControlEffect(**{**data, **overrides})


def multi_finding(effects, **overrides) -> RiskFinding:
    data = {**DEFAULT_FINDINGS[1].model_dump(), "affected_change_ids": ("CHG-1", "CHG-2"),
            "control_ids": ("CTL-INTAKE-01", "CTL-PRIV-01"), "control_effects": tuple(effects)}
    return RiskFinding(**{**data, **overrides})


ALL_PAIRS = [("CHG-1", "CTL-INTAKE-01"), ("CHG-1", "CTL-PRIV-01"), ("CHG-2", "CTL-INTAKE-01"), ("CHG-2", "CTL-PRIV-01")]


class TestControlEffects:
    def test_one_effect_per_change_and_control_pair(self) -> None:
        finding = multi_finding([control_effect(c, k) for c, k in ALL_PAIRS])
        assert [(e.change_id, e.control_id) for e in finding.control_effects] == ALL_PAIRS

    @pytest.mark.parametrize("pairs", [
        ALL_PAIRS[:3],  # a pair has no effect
        [*ALL_PAIRS, ("CHG-3", "CTL-INTAKE-01")],  # a change the finding does not assert
        [*ALL_PAIRS, ("CHG-1", "CTL-FRAUD-02")],  # a control the finding does not assert
    ])
    def test_missing_or_extraneous_pairs_are_refused(self, pairs) -> None:
        with pytest.raises(ValidationError, match="exactly the finding's change and control pairs"):
            multi_finding([control_effect(c, k) for c, k in pairs])

    def test_a_pair_cannot_have_two_effects(self) -> None:
        with pytest.raises(ValidationError, match="duplicate"):
            multi_finding([*(control_effect(c, k) for c, k in ALL_PAIRS),
                           control_effect("CHG-1", "CTL-INTAKE-01", "partly_weakened")])

    def test_an_effect_needs_a_known_kind_a_basis_and_a_citation(self) -> None:
        with pytest.raises(ValidationError):
            control_effect(effect="weakened")
        with pytest.raises(ValidationError):
            control_effect(basis="obvious")
        with pytest.raises(ValidationError):
            control_effect(citations=())
        with pytest.raises(ValidationError):
            control_effect(citations=("not a citation",))
        with pytest.raises(ValidationError):
            control_effect(control_id="CTL-intake")
        assert control_effect(effect="bypassed", basis="stated_in_source").effect == "bypassed"

    def test_model_severity_is_kept_only_below_the_stored_rating(self) -> None:
        base = {**DEFAULT_FINDINGS[1].model_dump(), "affected_change_ids": ("CHG-2",),
                "control_effects": [control_effect("CHG-2", "CTL-INTAKE-01")]}
        assert RiskFinding(**{**base, "severity": "critical", "model_severity": "high"}).model_severity == "high"
        assert RiskFinding(**{**base, "severity": "critical"}).model_severity is None
        for severity, model_severity in [("critical", "critical"), ("high", "critical"), ("low", "medium")]:
            with pytest.raises(ValidationError, match="model_severity"):
                RiskFinding(**{**base, "severity": severity, "model_severity": model_severity})


class TestDraftKeys:
    """M7: a finding may carry the model's stable draft key, for audit; RF-n stays its identity."""

    def test_a_valid_key_is_kept_and_none_is_allowed(self) -> None:
        assert RiskFinding(**{**DEFAULT_FINDINGS[0].model_dump(), "draft_key": "F3"}).draft_key == "F3"
        assert DEFAULT_FINDINGS[0].draft_key is None

    @pytest.mark.parametrize("key", ["", "3F", "F 1", "A" * 17])
    def test_a_malformed_key_is_refused(self, key) -> None:
        with pytest.raises(ValidationError):
            RiskFinding(**{**DEFAULT_FINDINGS[0].model_dump(), "draft_key": key})

    def test_two_findings_cannot_share_a_key(self) -> None:
        findings = tuple(f.model_copy(update={"draft_key": "F1"}) for f in DEFAULT_FINDINGS[:2])
        with pytest.raises(ValidationError, match="draft finding keys"):
            complete_assessment(findings=findings)


class TestHistoricalRiskArtifacts:
    """Artifacts written before M7 have neither field; they must stay readable, and hashes stay put."""

    def old_assessment_text(self) -> str:
        data = complete_assessment().model_dump(mode="json")
        for finding in data["findings"]:
            del finding["control_effects"], finding["model_severity"], finding["draft_key"]
        return canonical_json(data)

    def test_an_assessment_without_effects_still_parses(self) -> None:
        text = self.old_assessment_text()
        assert "control_effects" not in text
        parsed = RiskAssessment.model_validate_json(text)
        assert all(f.control_effects == () and f.model_severity is None and f.draft_key is None
                   for f in parsed.findings)
        assert [f.severity for f in parsed.findings] == [f.severity for f in DEFAULT_FINDINGS]

    def test_a_stored_pre_m7_artifact_still_verifies_and_parses(self) -> None:
        # The store's own read path: verify the stored text against its stored hash, then parse.
        # Hashes are never recomputed from a re-serialised model (canonical.py), and a
        # re-serialised old artifact would differ, which is why that rule matters here.
        text = self.old_assessment_text()
        stored_sha = sha256_text(text)
        assert sha256_text(text) == stored_sha
        parsed = ARTIFACT_ADAPTER.validate_json(text)
        assert parsed.artifact_kind == "risk_assessment" and parsed.findings[1].severity == "critical"
        assert canonical_json(parsed) != text
