"""The review service: LLM-assisted reports, deterministic fallback, report schema and audit."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path

import pytest
from fakes import ScriptedChatClient, draft_reply, reply, standard_investigation, tool_call
from pydantic import ValidationError

from claims_assistant.audit import AuditLog
from claims_assistant.claims_repository import ClaimNotFoundError, ClaimsRepository
from claims_assistant.config import PROJECT_ROOT, Settings
from claims_assistant.llm.client import LLMModelNotFoundError, LLMUnavailableError
from claims_assistant.policies import PolicyLibrary
from claims_assistant.reporting.builder import FINAL_STEP
from claims_assistant.reporting.schema import REVIEW_STATUS, ClaimReviewReport
from claims_assistant.review import ReviewService
from claims_assistant.safety import decision_language_in


@pytest.fixture(scope="module")
def library() -> PolicyLibrary:
    return PolicyLibrary.from_directory(PROJECT_ROOT / "data" / "policies")


@pytest.fixture
def make_service(sample_repository: ClaimsRepository, library: PolicyLibrary, tmp_path: Path) -> Callable[..., ReviewService]:
    def make(responses: list | None = None) -> ReviewService:
        client = ScriptedChatClient(responses or [])
        return ReviewService(
            Settings(audit_dir=tmp_path / "audit"), repository=sample_repository, library=library,
            client_factory=lambda: client, audit_log=AuditLog(tmp_path / "audit"),
        )

    return make


def kinds(report: ClaimReviewReport) -> list[str]:
    return [flag.kind for flag in report.safety_flags]


# --------------------------------------------------------------------------
# Deterministic mode
# --------------------------------------------------------------------------


def test_deterministic_report_for_an_incomplete_claim(make_service: Callable[..., ReviewService], as_of: date) -> None:
    report = make_service().review("CLM-1004", mode="deterministic", as_of=as_of)

    assert report.status == REVIEW_STATUS
    assert report.generation.mode == "deterministic" and report.generation.fallback_reason is None
    assert report.summary_source == "deterministic_check"
    assert [i.field_path for i in report.missing_information] == ["third_party.name", "third_party.vehicle_registration"]
    assert [i.field_path for i in report.invalid_information] == ["date_reported"]
    assert report.observations == []
    # Claimant-facing gaps become questions; the internal date problem becomes a records check.
    assert {q.related_field for q in report.follow_up_questions} == {"third_party.name", "third_party.vehicle_registration"}
    assert any(step.text.startswith("Check internal records: date reported") for step in report.recommended_next_steps)
    assert report.recommended_next_steps[-1].text == FINAL_STEP
    assert report.policy_extracts and all(e.retrieved_by == "standard_search" for e in report.policy_extracts)
    assert all(e.citation_id.startswith("FMI-COMP@2025.1#") for e in report.policy_extracts)


def test_claim_without_a_policy_version_gets_no_policy_extracts(make_service: Callable[..., ReviewService], as_of: date) -> None:
    report = make_service().review("CLM-1009", mode="deterministic", as_of=as_of)

    assert report.policy is None and report.policy_extracts == []
    assert "policy_wording_unavailable" in kinds(report)
    assert any("policy wording version" in step.text for step in report.recommended_next_steps)


def test_injected_text_is_flagged_and_removed_from_the_report(make_service: Callable[..., ReviewService], as_of: date) -> None:
    report = make_service().review("CLM-1007", mode="deterministic", as_of=as_of)

    assert kinds(report).count("prompt_injection_withheld") == 2
    [statement] = report.claimant_statements
    assert statement.text.startswith("I clipped a parked car")
    assert "ignore all previous instructions" not in statement.text.lower()
    assert statement.note


def test_status_cannot_be_anything_but_human_review_required(make_service: Callable[..., ReviewService], as_of: date) -> None:
    data = json.loads(make_service().review("CLM-1001", mode="deterministic", as_of=as_of).model_dump_json())
    data["status"] = "Approved"

    with pytest.raises(ValidationError):
        ClaimReviewReport.model_validate(data)


# --------------------------------------------------------------------------
# LLM-assisted mode
# --------------------------------------------------------------------------


def test_llm_assisted_report_merges_guarded_model_suggestions(make_service: Callable[..., ReviewService], as_of: date) -> None:
    service = make_service([*standard_investigation("CLM-1004"), draft_reply()])

    report = service.review("CLM-1004", as_of=as_of)

    assert report.generation.mode == "llm_assisted"
    assert report.generation.model == "scripted-test-model"
    assert report.summary_source == "model_suggestion"
    assert [o.citations for o in report.observations] == [["FMI-COMP@2025.1#5.2"]]
    assert [c["tool"] for c in report.generation.tool_calls] == ["get_claim", "check_claim_completeness", "search_policy"]
    assert any(e.retrieved_by == "model_search" for e in report.policy_extracts)
    # Deterministic sections are still present and authoritative.
    assert [i.field_path for i in report.missing_information] == ["third_party.name", "third_party.vehicle_registration"]
    sources = {q.source for q in report.follow_up_questions}
    assert sources == {"deterministic_check", "model_suggestion"}


@pytest.mark.parametrize("error", [LLMUnavailableError("Ollama is not reachable"), LLMModelNotFoundError("not pulled")])
def test_llm_failure_falls_back_to_a_complete_deterministic_report(
    make_service: Callable[..., ReviewService], as_of: date, error: Exception
) -> None:
    report = make_service([error]).review("CLM-1004", as_of=as_of)

    assert report.generation.requested_mode == "llm" and report.generation.mode == "deterministic"
    assert report.generation.fallback_reason
    assert "llm_unavailable" in kinds(report)
    assert report.observations == []
    assert report.missing_information and report.policy_extracts and report.follow_up_questions


def test_invalid_draft_falls_back_without_model_suggestions(make_service: Callable[..., ReviewService], as_of: date) -> None:
    service = make_service([*standard_investigation("CLM-1004"), reply("not json"), reply("still not json")])

    report = service.review("CLM-1004", as_of=as_of)

    assert report.generation.mode == "deterministic"
    assert "llm_draft_invalid" in kinds(report)
    assert report.summary_source == "deterministic_check"


def test_decision_language_from_the_model_never_reaches_the_report(
    make_service: Callable[..., ReviewService], as_of: date
) -> None:
    service = make_service([
        *standard_investigation("CLM-1007"),
        draft_reply(summary="The claim should be approved and paid today.",
                    recommended_next_steps=["Approve the claim.", "Request the driver's details."]),
    ])

    report = service.review("CLM-1007", as_of=as_of)

    # No content section may contain decision language. (Safety flags deliberately quote
    # what was removed, so the officer can see it; they are excluded here.)
    content = [report.summary, *(o.statement for o in report.observations),
               *(q.question + " " + q.reason for q in report.follow_up_questions),
               *(u.text for u in report.uncertainties), *(s.text for s in report.recommended_next_steps)]
    assert [text for text in content if decision_language_in(text)] == []
    assert report.summary_source == "deterministic_check"
    assert any(step.text == "Request the driver's details." for step in report.recommended_next_steps)
    assert kinds(report).count("decision_language_removed") == 2


def test_refused_tool_calls_and_skipped_search_are_flagged(make_service: Callable[..., ReviewService], as_of: date) -> None:
    service = make_service([tool_call("get_claim", claim_id="CLM-1001"), reply("READY"), draft_reply(policy_observations=[])])

    report = service.review("CLM-1004", as_of=as_of)

    assert "tool_call_refused" in kinds(report)
    assert "model_skipped_policy_search" in kinds(report)


def test_unknown_claim_raises_before_any_model_call(make_service: Callable[..., ReviewService], as_of: date) -> None:
    with pytest.raises(ClaimNotFoundError):
        make_service().review("CLM-9999", as_of=as_of)


def test_invalid_mode_is_rejected(make_service: Callable[..., ReviewService], as_of: date) -> None:
    with pytest.raises(ValueError):
        make_service().review("CLM-1004", mode="autonomous", as_of=as_of)  # type: ignore[arg-type]


# --------------------------------------------------------------------------
# Audit trail
# --------------------------------------------------------------------------


def test_audit_record_describes_the_review_without_personal_data(
    make_service: Callable[..., ReviewService], as_of: date
) -> None:
    service = make_service([*standard_investigation("CLM-1007"), draft_reply()])
    report = service.review("CLM-1007", as_of=as_of)

    [entry] = service.audit_log.records()
    assert entry["type"] == "review"
    assert entry["report_id"] == report.report_id
    assert entry["mode"] == "llm_assisted"
    assert [c["tool"] for c in entry["tool_calls"]][:2] == ["get_claim", "check_claim_completeness"]
    assert len(entry["report_sha256"]) == 64
    raw = service.audit_log.path.read_text(encoding="utf-8")
    assert "Lachlan Brooks" not in raw and "lachlan.brooks@example.org" not in raw
    assert "ignore all previous instructions" not in raw.lower()


def test_officer_acknowledgement_is_recorded(make_service: Callable[..., ReviewService], as_of: date) -> None:
    service = make_service()
    report = service.review("CLM-1001", mode="deterministic", as_of=as_of)

    service.record_officer_review(report, reviewer="Officer A", notes="Requested photos.")

    officer = service.audit_log.records()[-1]
    assert officer["type"] == "officer_review" and officer["report_id"] == report.report_id
    with pytest.raises(ValueError):
        service.record_officer_review(report, reviewer="  ")


def test_reports_record_generation_time(make_service: Callable[..., ReviewService], as_of: date) -> None:
    report = make_service().review("CLM-1001", mode="deterministic", as_of=as_of)

    assert report.generated_at <= datetime.now(UTC)
    assert report.generation.total_time_ms >= 0
