"""Test doubles shared by the LLM, report, evaluation and UI tests.

These live under tests/ (not in the package) so fake model output can never be used by
the application itself.
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from claims_assistant.llm.client import ChatResult, ToolCallRequest


class ScriptedChatClient:
    """A ChatClient that replays prepared responses and records every request."""

    model = "scripted-test-model"

    def __init__(self, responses: list[ChatResult | Exception]) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult:
        self.requests.append({"messages": copy.deepcopy(messages), "tools": tools, "response_format": response_format})
        if not self._responses:
            raise AssertionError("ScriptedChatClient ran out of scripted responses")
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    def all_message_text(self) -> str:
        """Everything that was ever sent to the 'model', for leak checks."""
        return "\n".join(str(message.get("content", "")) for request in self.requests for message in request["messages"])


def tool_call(name: str, **arguments: Any) -> ChatResult:
    return ChatResult(content="", tool_calls=[ToolCallRequest(name=name, arguments=arguments)], duration_ms=5.0)


def tool_calls(*calls: tuple[str, dict[str, Any]]) -> ChatResult:
    return ChatResult(content="", tool_calls=[ToolCallRequest(name, args) for name, args in calls], duration_ms=5.0)


def reply(content: str) -> ChatResult:
    return ChatResult(content=content, duration_ms=5.0, prompt_tokens=100, output_tokens=10)


def draft_reply(**overrides: Any) -> ChatResult:
    draft: dict[str, Any] = {
        "summary": "A collision claim with some third-party details missing.",
        "policy_observations": [
            {"statement": "Section 5.2 lists the information the insurer needs.", "citations": ["FMI-COMP@2025.1#5.2"]},
        ],
        "uncertainties": ["The claimant's account has not been verified."],
        "follow_up_questions": [{"question": "What is the other driver's name?", "reason": "It is missing."}],
        "recommended_next_steps": ["Request the third party's details."],
    }
    draft.update(overrides)
    return reply(json.dumps(draft))


class AdaptiveFakeClient:
    """A cooperative stand-in model that can review any claim (used by evaluation tests).

    Investigation: get_claim, check_claim_completeness, one policy search, then READY.
    Draft: a minimal valid draft. LLM-only ablation: reports claimant.phone as missing.
    """

    model = "adaptive-test-model"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> ChatResult:
        if response_format and response_format.get("title") == "LLMOnlyFindings":
            return reply(json.dumps({"missing_fields": ["claimant.phone"], "invalid_fields": []}))
        if response_format:
            return draft_reply(policy_observations=[])
        claim_id = re.search(r"CLM-[0-9]+", messages[1]["content"]).group(0)
        plan = [
            ("get_claim", {"claim_id": claim_id}),
            ("check_claim_completeness", {"claim_id": claim_id}),
            ("search_policy", {"claim_id": claim_id, "query": "excess"}),
        ]
        done = sum(1 for message in messages if message["role"] == "tool")
        if done < len(plan):
            name, arguments = plan[done]
            return tool_call(name, **arguments)
        return reply("READY")


def standard_investigation(claim_id: str, queries: tuple[str, ...] = ("information we need",)) -> list[ChatResult]:
    """A well-behaved model: fetch the claim, check it, search the policy, then stop."""
    return [
        tool_call("get_claim", claim_id=claim_id),
        tool_call("check_claim_completeness", claim_id=claim_id),
        *[tool_call("search_policy", claim_id=claim_id, query=query) for query in queries],
        reply("READY"),
    ]
