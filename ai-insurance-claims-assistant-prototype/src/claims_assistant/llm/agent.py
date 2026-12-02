"""The tool-calling loop: the model decides which tools to call, Python executes them.

Two phases:

1. **Investigate** - the model receives the system rules, the task and the tool schemas.
   Each response either requests tool calls (validated and executed by ``ReviewToolbox``,
   results fed back as ``tool`` messages) or ends the phase. The loop stops when the model
   stops calling tools, the tool budget is spent, or the round limit is reached.
2. **Draft** - the model is asked for a JSON draft constrained by a JSON schema (Ollama
   structured outputs). An invalid draft gets one retry with the validation error; if that
   also fails, ``draft`` is ``None`` and the caller falls back to a deterministic report.

LLM errors (Ollama down, model missing, timeout) are not caught here; the review service
decides how to degrade.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from claims_assistant.llm.client import ChatClient, ChatResult
from claims_assistant.llm.draft import ReportDraft, report_json_schema
from claims_assistant.llm.prompts import REPORT_PROMPT, SYSTEM_PROMPT, report_retry_prompt, task_prompt
from claims_assistant.llm.tools import ReviewToolbox

logger = logging.getLogger(__name__)

# Each round may contain several tool calls; the tool budget usually ends the loop first.
DEFAULT_MAX_ROUNDS = 8


@dataclass(frozen=True)
class LLMCallRecord:
    phase: str  # "investigate", "draft" or "draft_retry"
    duration_ms: float
    prompt_tokens: int | None
    output_tokens: int | None
    tool_calls_requested: int


@dataclass
class AgentRun:
    """Everything that happened during one agent review."""

    claim_id: str
    model: str
    toolbox: ReviewToolbox
    messages: list[dict[str, Any]] = field(default_factory=list)
    llm_calls: list[LLMCallRecord] = field(default_factory=list)
    stop_reason: str = ""  # model_finished, tool_budget_exhausted or round_limit
    draft: ReportDraft | None = None
    draft_attempts: int = 0
    draft_errors: list[str] = field(default_factory=list)
    raw_draft: str | None = None

    @property
    def total_llm_ms(self) -> float:
        return round(sum(call.duration_ms for call in self.llm_calls), 1)

    def tools_called(self) -> list[str]:
        return [execution.name for execution in self.toolbox.executions]


def run_review_agent(client: ChatClient, toolbox: ReviewToolbox, *, max_rounds: int = DEFAULT_MAX_ROUNDS) -> AgentRun:
    run = AgentRun(claim_id=toolbox.claim_id, model=client.model, toolbox=toolbox)
    run.messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task_prompt(toolbox.claim_id, toolbox.as_of)},
    ]
    tools = toolbox.schemas()

    run.stop_reason = "round_limit"
    for _ in range(max_rounds):
        result = client.chat(run.messages, tools=tools)
        _record(run, "investigate", result)
        assistant_message: dict[str, Any] = {"role": "assistant", "content": result.content}
        if result.tool_calls:
            assistant_message["tool_calls"] = [
                {"function": {"name": call.name, "arguments": call.arguments}} for call in result.tool_calls
            ]
        run.messages.append(assistant_message)

        if not result.tool_calls:
            run.stop_reason = "model_finished"
            break
        for call in result.tool_calls:
            execution = toolbox.execute(call.name, call.arguments)
            run.messages.append({"role": "tool", "tool_name": call.name, "content": execution.content})
        if toolbox.budget_exhausted:
            run.stop_reason = "tool_budget_exhausted"
            break

    _request_draft(client, run)
    logger.info(
        "Agent review of %s: %d tool call(s), stop=%s, draft=%s",
        run.claim_id, len(toolbox.executions), run.stop_reason, "ok" if run.draft else "none",
    )
    return run


def _request_draft(client: ChatClient, run: AgentRun) -> None:
    messages = [*run.messages, {"role": "user", "content": REPORT_PROMPT}]
    schema = report_json_schema()
    for attempt, phase in enumerate(("draft", "draft_retry"), start=1):
        result = client.chat(messages, response_format=schema)
        _record(run, phase, result)
        run.draft_attempts = attempt
        run.raw_draft = result.content
        try:
            run.draft = ReportDraft.model_validate_json(result.content)
            return
        except ValidationError as exc:
            problem = _first_error(exc)
            run.draft_errors.append(problem)
            logger.warning("Draft attempt %d for %s was invalid: %s", attempt, run.claim_id, problem)
            messages = [
                *messages,
                {"role": "assistant", "content": result.content},
                {"role": "user", "content": report_retry_prompt(problem)},
            ]


def _record(run: AgentRun, phase: str, result: ChatResult) -> None:
    run.llm_calls.append(LLMCallRecord(
        phase=phase,
        duration_ms=result.duration_ms,
        prompt_tokens=result.prompt_tokens,
        output_tokens=result.output_tokens,
        tool_calls_requested=len(result.tool_calls),
    ))


def _first_error(exc: ValidationError) -> str:
    error = exc.errors()[0]
    location = ".".join(str(part) for part in error["loc"]) or "document"
    return f"{location}: {error['msg']}"
