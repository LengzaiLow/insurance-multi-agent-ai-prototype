"""Bridge from an agent's telemetry reports to ``agent.*`` audit events (M3).

Each report becomes one event, appended immediately through the step context's narrow audit
hook (``StepContext.record_agent_event``). Event data is built here from typed fields. It
contains only measurements, codes, tool names and IDs.
"""

from __future__ import annotations

from typing import Any

from ops_lab.agents.telemetry import AgentRunSummary
from ops_lab.llm.loop import LLMCall
from ops_lab.llm.tools import ToolExecution


class StepTelemetry:
    def __init__(self, ctx: Any, agent: Any) -> None:
        self._ctx = ctx
        self._agent = agent

    def llm_call(self, call: LLMCall) -> None:
        self._ctx.record_agent_event(self._agent, "agent.llm_call", {
            "phase": call.phase, "round": call.round, "duration_ms": call.duration_ms, "server_ms": call.server_ms,
            "prompt_tokens": call.prompt_tokens, "output_tokens": call.output_tokens,
            "tool_calls_requested": call.tool_calls_requested, "outcome": call.outcome,
        })

    def tool_call(self, execution: ToolExecution) -> None:
        self._ctx.record_agent_event(self._agent, "agent.tool_call", {
            "index": execution.index, "tool": execution.name, "ok": execution.ok, "code": execution.code,
            "duration_ms": execution.duration_ms, **{k: v for k, v in execution.audit.items() if k in _AUDIT_KEYS},
        })

    def input_sanitised(self, location: str, pattern: str) -> None:
        self._ctx.record_agent_event(self._agent, "agent.input_sanitised", {"location": location, "pattern": pattern})

    def run_finished(self, summary: AgentRunSummary) -> None:
        self._ctx.record_agent_event(self._agent, "agent.run", summary.as_data())


# Keys a tool handler may put in its audit summary. All values were made audit-safe by the
# handler (queries through ``KnowledgeSession.audit_safe_text``, IDs through ``safe_target``).
_AUDIT_KEYS = frozenset({"query", "document_types", "results", "citation_id", "control_id", "refusal"})
