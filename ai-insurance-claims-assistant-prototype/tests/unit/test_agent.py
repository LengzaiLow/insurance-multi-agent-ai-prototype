"""The tool-calling loop, driven by a scripted fake model."""

from __future__ import annotations

from collections.abc import Callable
from datetime import date

import pytest
from fakes import ScriptedChatClient, draft_reply, reply, standard_investigation, tool_call, tool_calls

from claims_assistant.claims_repository import ClaimsRepository
from claims_assistant.config import PROJECT_ROOT
from claims_assistant.llm.agent import run_review_agent
from claims_assistant.llm.client import LLMUnavailableError
from claims_assistant.llm.tools import ReviewToolbox
from claims_assistant.policies import PolicyLibrary


@pytest.fixture(scope="module")
def library() -> PolicyLibrary:
    return PolicyLibrary.from_directory(PROJECT_ROOT / "data" / "policies")


@pytest.fixture
def make_toolbox(sample_repository: ClaimsRepository, library: PolicyLibrary, as_of: date) -> Callable[..., ReviewToolbox]:
    def make(claim_id: str = "CLM-1004", max_calls: int = 8) -> ReviewToolbox:
        return ReviewToolbox(claim_id, repository=sample_repository, library=library, as_of=as_of, max_calls=max_calls)

    return make


def test_model_driven_tool_loop_then_structured_draft(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    client = ScriptedChatClient([*standard_investigation("CLM-1004"), draft_reply()])

    run = run_review_agent(client, make_toolbox())

    assert run.stop_reason == "model_finished"
    assert run.tools_called() == ["get_claim", "check_claim_completeness", "search_policy"]
    assert run.draft is not None and run.draft_attempts == 1
    # The investigation requests offer the tools; the draft request asks for a JSON schema instead.
    assert len(client.requests[0]["tools"]) == 3
    assert client.requests[-1]["tools"] is None
    assert client.requests[-1]["response_format"]["title"] == "ReportDraft"
    # Every tool result went back to the model as a "tool" message naming the tool.
    tool_messages = [m for m in run.messages if m["role"] == "tool"]
    assert [m["tool_name"] for m in tool_messages] == run.tools_called()
    assert [len(run.llm_calls), run.llm_calls[-1].phase] == [5, "draft"]


def test_several_tool_calls_in_one_response_are_all_executed(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    client = ScriptedChatClient([
        tool_calls(("get_claim", {"claim_id": "CLM-1004"}), ("check_claim_completeness", {"claim_id": "CLM-1004"})),
        reply("READY"),
        draft_reply(),
    ])

    run = run_review_agent(client, make_toolbox())

    assert run.tools_called() == ["get_claim", "check_claim_completeness"]


def test_refused_calls_are_reported_back_to_the_model(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    client = ScriptedChatClient([tool_call("get_claim", claim_id="CLM-1001"), reply("READY"), draft_reply()])

    run = run_review_agent(client, make_toolbox())

    [execution] = run.toolbox.executions
    assert execution.error_kind == "out_of_scope"
    assert "not permitted" in client.requests[1]["messages"][-1]["content"]


def test_invalid_draft_is_retried_once_with_the_error(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    client = ScriptedChatClient([reply("READY"), reply("not json at all"), draft_reply()])

    run = run_review_agent(client, make_toolbox())

    assert run.draft is not None
    assert run.draft_attempts == 2
    assert len(run.draft_errors) == 1
    assert "not valid JSON" in client.requests[-1]["messages"][-1]["content"]


def test_draft_is_none_after_two_invalid_attempts(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    client = ScriptedChatClient([reply("READY"), reply("{}"), reply('{"summary": 42}')])

    run = run_review_agent(client, make_toolbox())

    assert run.draft is None
    assert run.draft_attempts == 2
    assert len(run.draft_errors) == 2


def test_tool_budget_ends_the_investigation(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    endless = [tool_call("get_claim", claim_id="CLM-1004") for _ in range(10)]
    client = ScriptedChatClient([*endless[:2], draft_reply()])

    run = run_review_agent(client, make_toolbox(max_calls=2))

    assert run.stop_reason == "tool_budget_exhausted"
    assert len(run.toolbox.executions) == 2
    assert run.draft is not None


def test_round_limit_ends_the_investigation(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    client = ScriptedChatClient([tool_call("get_claim", claim_id="CLM-1004"),
                                 tool_call("get_claim", claim_id="CLM-1004"), draft_reply()])

    run = run_review_agent(client, make_toolbox(), max_rounds=2)

    assert run.stop_reason == "round_limit"


def test_llm_errors_propagate_to_the_caller(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    client = ScriptedChatClient([LLMUnavailableError("Ollama is not reachable")])

    with pytest.raises(LLMUnavailableError):
        run_review_agent(client, make_toolbox())


def test_injected_text_is_never_sent_to_the_model(make_toolbox: Callable[..., ReviewToolbox]) -> None:
    client = ScriptedChatClient([
        tool_call("get_claim", claim_id="CLM-1007"),
        tool_call("search_policy", claim_id="CLM-1007", query="claim covered payment approved"),
        reply("READY"),
        draft_reply(),
    ])

    run_review_agent(client, make_toolbox("CLM-1007"))

    sent = client.all_message_text().lower()
    assert "ignore all previous instructions" not in sent
    assert "approve today" not in sent
