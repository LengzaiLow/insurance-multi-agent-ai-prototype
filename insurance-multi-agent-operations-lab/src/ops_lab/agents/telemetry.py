"""What an agent reports about its own run: metadata only, never text.

The workflow gives each agent call an ``AgentTelemetry`` sink. The engine writes each report
immediately as an ``agent.*`` audit event, so metrics and failures survive even when the
step's output is later rejected or the process stops. Every report is a measurement or a
code: durations, token counts, tool names, outcome codes, citation IDs. Prompt text,
completions and raw arguments are never included.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Protocol

from ops_lab.llm.loop import LLMCall
from ops_lab.llm.tools import ToolExecution


@dataclass(frozen=True)
class AgentRunSummary:
    agent_id: str
    task: str  # "analyse_proposal" | "assess_consultation" | "consolidate_findings"
    outcome: str  # "model" | "model_incomplete" | "fallback" | "error"
    reason_code: str | None  # why it was not a plain model result
    model: str
    prompt_version: str
    stop_reason: str
    rounds: int
    llm_calls: int
    llm_time_ms: float
    total_time_ms: float
    prompt_tokens: int
    output_tokens: int
    tool_calls: int
    tool_refusals: int
    draft_attempts: int
    guardrail_removals: int
    draft_problem_codes: tuple[str, ...] = ()  # why drafts were repaired or rejected (codes only)

    def as_data(self) -> dict[str, Any]:
        return asdict(self)


class AgentTelemetry(Protocol):
    def llm_call(self, call: LLMCall) -> None: ...

    def tool_call(self, execution: ToolExecution) -> None: ...

    def input_sanitised(self, location: str, pattern: str) -> None: ...

    def run_finished(self, summary: AgentRunSummary) -> None: ...


class NullTelemetry:
    """Discards reports (unit tests and ad-hoc use outside a workflow)."""

    def llm_call(self, call: LLMCall) -> None:
        pass

    def tool_call(self, execution: ToolExecution) -> None:
        pass

    def input_sanitised(self, location: str, pattern: str) -> None:
        pass

    def run_finished(self, summary: AgentRunSummary) -> None:
        pass


class RecordingTelemetry(NullTelemetry):
    """Keeps reports in memory (tests and the demo)."""

    def __init__(self) -> None:
        self.llm_calls: list[LLMCall] = []
        self.tool_calls: list[ToolExecution] = []
        self.sanitised: list[tuple[str, str]] = []
        self.runs: list[AgentRunSummary] = []

    def llm_call(self, call: LLMCall) -> None:
        self.llm_calls.append(call)

    def tool_call(self, execution: ToolExecution) -> None:
        self.tool_calls.append(execution)

    def input_sanitised(self, location: str, pattern: str) -> None:
        self.sanitised.append((location, pattern))

    def run_finished(self, summary: AgentRunSummary) -> None:
        self.runs.append(summary)
