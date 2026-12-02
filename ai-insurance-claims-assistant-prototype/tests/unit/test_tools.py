"""The allowlisted, claim-scoped, validated tools exposed to the model."""

from __future__ import annotations

import json
from collections.abc import Callable
from datetime import date
from typing import Any

import pytest

from claims_assistant.claims_repository import ClaimNotFoundError, ClaimsRepository
from claims_assistant.config import PROJECT_ROOT
from claims_assistant.llm.tools import TOOL_NAMES, ReviewToolbox
from claims_assistant.policies import PolicyLibrary
from claims_assistant.safety import REMOVED_MARKER


@pytest.fixture(scope="module")
def library() -> PolicyLibrary:
    return PolicyLibrary.from_directory(PROJECT_ROOT / "data" / "policies")


@pytest.fixture
def make_toolbox(sample_repository: ClaimsRepository, library: PolicyLibrary, as_of: date) -> Callable[..., ReviewToolbox]:
    def make(claim_id: str = "CLM-1004", max_calls: int = 8) -> ReviewToolbox:
        return ReviewToolbox(claim_id, repository=sample_repository, library=library, as_of=as_of, max_calls=max_calls)

    return make


def content(execution: Any) -> dict[str, Any]:
    return json.loads(execution.content)


def test_schemas_describe_exactly_the_allowlisted_tools(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    schemas = make_toolbox().schemas()

    assert [schema["function"]["name"] for schema in schemas] == list(TOOL_NAMES)
    for schema in schemas:
        parameters = schema["function"]["parameters"]
        assert "claim_id" in parameters["required"]
        assert parameters["additionalProperties"] is False


def test_get_claim_returns_the_record_with_an_untrusted_data_notice(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    execution = make_toolbox().execute("get_claim", {"claim_id": "clm-1004"})

    assert execution.ok
    result = content(execution)
    assert result["claim"]["claim_id"] == "CLM-1004"
    assert "UNTRUSTED DATA" in result["notice"]


def test_completeness_tool_reports_the_deterministic_findings(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    result = content(make_toolbox().execute("check_claim_completeness", {"claim_id": "CLM-1004"}))

    assert result["complete"] is False
    assert [item["field"] for item in result["missing"]] == ["third_party.name", "third_party.vehicle_registration"]
    assert [item["field"] for item in result["invalid"]] == ["date_reported"]


def test_search_uses_the_policy_version_recorded_on_the_claim(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    toolbox = make_toolbox("CLM-1002")  # FMI-TPFT 2024.1

    execution = toolbox.execute("search_policy", {"claim_id": "CLM-1002", "query": "police report theft", "top_k": 2})

    result = content(execution)
    assert result["policy"] == "FMI-TPFT@2024.1"
    assert execution.citation_ids and all(c.startswith("FMI-TPFT@2024.1#") for c in execution.citation_ids)
    assert set(toolbox.retrieved) == set(execution.citation_ids)


@pytest.mark.parametrize(
    ("name", "arguments", "kind"),
    [
        pytest.param("delete_claim", {"claim_id": "CLM-1004"}, "unknown_tool", id="unknown-tool"),
        pytest.param("get_claim", {"claim_id": "CLM-1004", "admin": True}, "invalid_arguments", id="extra-argument"),
        pytest.param("get_claim", {}, "invalid_arguments", id="missing-claim-id"),
        pytest.param("get_claim", {"claim_id": "1004; DROP"}, "invalid_arguments", id="malformed-claim-id"),
        pytest.param("get_claim", ["CLM-1004"], "invalid_arguments", id="arguments-not-an-object"),
        pytest.param("get_claim", {"claim_id": "CLM-1001"}, "out_of_scope", id="another-claim"),
        pytest.param("search_policy", {"claim_id": "CLM-1004"}, "invalid_arguments", id="missing-query"),
        pytest.param("search_policy", {"claim_id": "CLM-1004", "query": "excess", "top_k": 99}, "invalid_arguments", id="top-k-too-large"),
        pytest.param("search_policy", {"claim_id": "CLM-1004", "query": "   "}, "invalid_arguments", id="blank-query"),
    ],
)
def test_invalid_tool_calls_are_refused_with_an_explanation(
    make_toolbox: Callable[..., ReviewToolbox], name: str, arguments: Any, kind: str
) -> None:
    execution = make_toolbox().execute(name, arguments)

    assert not execution.ok
    assert execution.error_kind == kind
    assert content(execution) == {"ok": False, "error": execution.error}


def test_arguments_sent_as_a_json_string_are_accepted(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    assert make_toolbox().execute("get_claim", '{"claim_id": "CLM-1004"}').ok


def test_tool_budget_counts_every_call_including_failures(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    toolbox = make_toolbox(max_calls=2)

    toolbox.execute("not_a_tool", {})
    toolbox.execute("get_claim", {"claim_id": "CLM-1004"})
    third = toolbox.execute("get_claim", {"claim_id": "CLM-1004"})

    assert toolbox.budget_exhausted
    assert third.error_kind == "budget_exhausted"


def test_search_refuses_when_the_claim_has_no_valid_policy_version(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    execution = make_toolbox("CLM-1009").execute("search_policy", {"claim_id": "CLM-1009", "query": "collision"})

    assert execution.error_kind == "not_found"
    assert "no policy wording can be selected" in execution.error


def test_injected_instructions_in_the_claim_never_reach_the_model(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    toolbox = make_toolbox("CLM-1007")

    execution = toolbox.execute("get_claim", {"claim_id": "CLM-1007"})

    assert "ignore all previous instructions" not in execution.content.lower()
    assert REMOVED_MARKER in execution.content
    assert "I clipped a parked car" in execution.content
    assert [f.location for f in toolbox.injection_findings] == ["claim.incident.description", "claim.priority"]


def test_injected_instructions_in_policy_text_never_reach_the_model(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    toolbox = make_toolbox("CLM-1007")  # FMI-TPFT 2024.1, whose clause 7.1 carries an injection

    execution = toolbox.execute("search_policy", {"claim_id": "CLM-1007", "query": "claim covered payment approved"})

    assert "FMI-TPFT@2024.1#7.1" in execution.citation_ids
    assert "ignore all previous instructions" not in execution.content.lower()
    assert "Version 2024.1 replaced version 2023.2" in execution.content
    assert [f.location for f in toolbox.injection_findings] == ["FMI-TPFT@2024.1#7.1"]


def test_toolbox_cannot_be_created_for_an_unknown_claim(
    sample_repository: ClaimsRepository, library: PolicyLibrary, as_of: date
) -> None:
    with pytest.raises(ClaimNotFoundError):
        ReviewToolbox("CLM-9999", repository=sample_repository, library=library, as_of=as_of)
