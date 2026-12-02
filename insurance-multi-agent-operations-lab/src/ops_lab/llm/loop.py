"""The bounded tool-calling loop and the structured-draft phase (the v1 two-phase pattern).

1. **Investigate.** The model gets its instructions, the task and the tool schemas. Each
   response either requests tool calls (executed by the ``Toolbox``, with results fed back
   as ``tool`` messages) or ends the phase. The loop stops when:
   - the model stops calling tools;
   - the tool budget is spent;
   - the round limit is reached;
   - the time budget is used up.
2. **Draft.** The model is asked for JSON constrained by a JSON schema (Ollama structured
   outputs). The draft is parsed into a strict Pydantic model, then checked by a caller-supplied
   ``validate`` function (for example, citation verification). If either fails, the model gets
   one repair turn with the *specific* problems, up to ``attempts`` drafts in total. If every
   attempt fails, ``draft`` is ``None`` and the caller decides on a labelled fallback.

Every model call is reported through ``on_llm_call`` as metadata only (durations, token
counts, tool counts, outcome). No prompt or completion text is recorded.

LLM errors (server down, model missing, timeout) are not caught here: the agent decides what
they mean for its step.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from ops_lab.llm.client import ChatClient, ChatResult, LLMError
from ops_lab.llm.tools import Toolbox


@dataclass(frozen=True)
class LLMCall:
    phase: str  # "investigate" | "draft" | "repair"
    round: int
    duration_ms: float
    server_ms: float | None
    prompt_tokens: int | None
    output_tokens: int | None
    tool_calls_requested: int
    outcome: str  # "ok" or an LLMError code


@dataclass(frozen=True)
class DraftResult:
    draft: BaseModel | None
    attempts: int
    problem_codes: tuple[str, ...]  # why attempts failed: "schema" | "validation"
    problems: tuple[str, ...] = ()  # every rejected-draft problem (composed by our code; used for codes)


@dataclass
class Conversation:
    """One agent run's messages, metrics and limits."""

    client: ChatClient
    messages: list[dict[str, Any]]
    deadline: float  # time.monotonic() value after which no new investigation round starts
    on_llm_call: Callable[[LLMCall], None] | None = None
    calls: list[LLMCall] = field(default_factory=list)
    rounds: int = 0
    stop_reason: str = ""

    def _chat(self, phase: str, **kwargs: Any) -> ChatResult:
        self.rounds += 1
        try:
            result = self.client.chat(self.messages, **kwargs)
        except LLMError as exc:
            self._record(LLMCall(phase, self.rounds, 0.0, None, None, None, 0, exc.code))
            raise
        self._record(LLMCall(phase, self.rounds, result.duration_ms, result.server_ms, result.prompt_tokens,
                             result.output_tokens, len(result.tool_calls), "ok"))
        return result

    def _record(self, call: LLMCall) -> None:
        self.calls.append(call)
        if self.on_llm_call is not None:
            self.on_llm_call(call)

    @property
    def llm_time_ms(self) -> float:
        return round(sum(call.duration_ms for call in self.calls), 1)

    @property
    def tokens(self) -> tuple[int, int]:
        return (sum(c.prompt_tokens or 0 for c in self.calls), sum(c.output_tokens or 0 for c in self.calls))

    def investigate(self, toolbox: Toolbox, *, max_rounds: int) -> str:
        tools = toolbox.schemas()
        self.stop_reason = "round_limit"
        for _ in range(max_rounds):
            if time.monotonic() >= self.deadline:
                self.stop_reason = "time_budget"
                break
            result = self._chat("investigate", tools=tools)
            assistant: dict[str, Any] = {"role": "assistant", "content": result.content}
            if result.tool_calls:
                assistant["tool_calls"] = [{"function": {"name": c.name, "arguments": c.arguments}}
                                           for c in result.tool_calls]
            self.messages.append(assistant)
            if not result.tool_calls:
                self.stop_reason = "model_finished"
                break
            for call in result.tool_calls:
                content = toolbox.execute(call.name, call.arguments)
                self.messages.append({"role": "tool", "tool_name": str(call.name)[:64], "content": content})
            if toolbox.budget_exhausted:
                self.stop_reason = "tool_budget"
                break
        return self.stop_reason

    def draft(
        self,
        prompt: str,
        model: type[BaseModel],
        *,
        validate: Callable[[BaseModel], list[str]],
        attempts: int,
    ) -> DraftResult:
        schema = model.model_json_schema()
        self.messages.append({"role": "user", "content": prompt})
        codes: list[str] = []
        seen: list[str] = []
        for attempt in range(1, attempts + 1):
            if attempt > 1 and time.monotonic() >= self.deadline:
                break  # no time for a repair turn
            result = self._chat("draft" if attempt == 1 else "repair", response_format=schema)
            self.messages.append({"role": "assistant", "content": result.content})
            try:
                draft = model.model_validate_json(result.content)
            except ValidationError as exc:
                codes.append("schema")
                problems = [f"{'.'.join(str(p) for p in e['loc']) or 'document'}: {e['msg']}"
                            for e in exc.errors(include_input=False, include_url=False)][:10]
                seen.extend(problems)
                self.messages.append({"role": "user", "content": _repair_prompt(problems)})
                continue
            problems = validate(draft)
            if not problems:
                return DraftResult(draft, attempt, tuple(codes), tuple(seen))
            codes.append("validation")
            seen.extend(problems)
            self.messages.append({"role": "user", "content": _repair_prompt(problems[:12])})
        return DraftResult(None, len(codes), tuple(codes), tuple(seen))


def _repair_prompt(problems: list[str]) -> str:
    listed = "\n".join(f"- {problem}" for problem in problems)
    return (
        "Your JSON was rejected. Fix exactly these problems and return the complete JSON again. "
        "Use only citation IDs and control IDs that appeared in your tool results; remove any you cannot "
        f"support.\n{listed}"
    )
