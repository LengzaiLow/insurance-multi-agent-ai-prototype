"""Shared machinery for the Ollama-backed agents.

* ``AgentLimits``: rounds, tool calls, wall-clock time, draft attempts and result size.
* ``Guardrail``: removes decision language from model text and records a code-written note
  for each removal.
* ``sanitise_proposal``: withholds injected instructions in the human-submitted proposal
  before the model sees it.
* ``AgentRun``: one investigation plus draft, with metrics and telemetry.
* ``AgentModelError``: the only exception an agent raises for model problems. It has a fixed,
  audit-safe message, and the engine retries it within the step's attempt budget.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ValidationError

from ops_lab.agents.finding_identity import LEDGER_MARKER
from ops_lab.agents.knowledge_tools import knowledge_toolbox
from ops_lab.agents.prompts import PROMPT_VERSION
from ops_lab.agents.telemetry import AgentRunSummary, AgentTelemetry, NullTelemetry
from ops_lab.config import Settings
from ops_lab.errors import ControlledError
from ops_lab.knowledge import KnowledgeSession
from ops_lab.llm.client import ChatClient
from ops_lab.llm.loop import Conversation, DraftResult
from ops_lab.safety import sanitise_text, strip_decision_language

REMOVED_STATEMENT = "(statement removed by the decision-language guardrail)"

_EVIDENCE_CODE = re.compile(r": ([a-z_]+) \(")
# Most specific phrases first: a message may mention several fields.
_PROBLEM_KEYWORDS = (
    ("not allowed by rmp-policy 5.1", "severity_unsupported"),
    ("reuses finding key", "finding_key_reused"), ("finding key", "finding_keys_invalid"),
    ("every control_effect is not_weakened", "effects_all_not_weakened"),
    ("control_effects contradict", "effects_contradictory"), ("control_effects", "control_effects_invalid"),
    ("every change in scope", "coverage_missing"), ("every question", "answers_missing"),
    ("would weaken", "severity_rule"), ("control_ids is empty", "control_ids_missing"),
    ("citations is empty", "citations_missing"), ("changes_without_findings", "coverage_invalid"),
    ("finding_responses", "responses_invalid"), ("change_positions", "positions_invalid"),
    ("affected_change_ids", "change_ids_invalid"), ("change_id", "change_ids_invalid"),
    ("answers", "answers_invalid"),
    ("control_ids", "control_ids_invalid"), ("citations", "citations_invalid"),
)


def problem_code(problem: str) -> str:
    """A short, audit-safe category for a draft problem (the text itself is never logged)."""
    problem = problem.split(LEDGER_MARKER, 1)[0]  # an appended key ledger never changes the code
    match = _EVIDENCE_CODE.search(problem)
    if match:
        return match.group(1)
    lowered = problem.lower()
    for keyword, code in _PROBLEM_KEYWORDS:
        if keyword in lowered:
            return code
    return "schema"


class AgentModelError(ControlledError):
    """The local model could not be used for this step (server down, timeout, model missing)."""

    def __init__(self, code: str, agent_id: str) -> None:
        super().__init__(f"{code}: the {agent_id} agent could not use the local model")
        self.code = code


@dataclass(frozen=True)
class AgentLimits:
    max_rounds: int = 8
    max_tool_calls: int = 12
    time_budget_seconds: float = 480.0
    draft_attempts: int = 3
    tool_result_max_chars: int = 6000

    @classmethod
    def from_settings(cls, settings: Settings) -> AgentLimits:
        return cls(settings.agent_max_rounds, settings.agent_max_tool_calls, settings.agent_time_budget_seconds,
                   settings.agent_draft_attempts, settings.tool_result_max_chars)


@dataclass
class Guardrail:
    notes: list[str] = field(default_factory=list)
    removals: int = 0

    def clean(self, text: str, where: str) -> str:
        cleaned, removed = strip_decision_language(text)
        if removed:
            self.removals += len(removed)
            self.notes.append(f"decision language removed from {where} ({', '.join(sorted(set(removed)))})"[:300])
        return cleaned or REMOVED_STATEMENT

    def clean_optional(self, text: str, where: str) -> str | None:
        return self.clean(text, where) if text and text.strip() else None


def sanitise_proposal(proposal: Any, telemetry: AgentTelemetry) -> tuple[Any, list[str]]:
    """Withhold injected instructions from the proposal text before it reaches the model."""
    notes: list[str] = []

    def clean(text: str | None, location: str) -> str | None:
        if text is None:
            return None
        cleaned, findings = sanitise_text(text, location)
        for finding in findings:
            telemetry.input_sanitised(finding.location, finding.pattern)
            notes.append(f"proposal text withheld from the model at {finding.location} ({finding.pattern})"[:300])
        return cleaned or "(withheld by the safety filter)"

    changes = tuple(change.model_copy(update={
        "summary": clean(change.summary, f"proposal.{change.change_id}.summary"),
        "detail": clean(change.detail, f"proposal.{change.change_id}.detail"),
    }) for change in proposal.proposed_changes)
    sanitised = proposal.model_copy(update={
        "title": clean(proposal.title, "proposal.title"),
        "problem_statement": clean(proposal.problem_statement, "proposal.problem_statement"),
        "proposed_changes": changes,
        "expected_benefits": tuple(clean(b, f"proposal.expected_benefits[{i}]")
                                   for i, b in enumerate(proposal.expected_benefits)),
    })
    return sanitised, notes


def validation_problems(exc: ValidationError) -> list[str]:
    """Field locations and rules only, never input values (also used in repair prompts)."""
    return [f"{'.'.join(str(p) for p in e['loc']) or 'document'}: {e['msg']}"
            for e in exc.errors(include_input=False, include_url=False)][:10]


class AgentRun:
    """One agent step: an investigation with tools, then a structured draft."""

    def __init__(
        self,
        *,
        client: ChatClient,
        session: KnowledgeSession,
        telemetry: AgentTelemetry | None,
        limits: AgentLimits,
        agent_id: str,
        task: str,
        system_prompt: str,
        include_controls: bool,
        max_tool_calls: int | None = None,
    ) -> None:
        self.client = client
        self.session = session
        self.telemetry = telemetry or NullTelemetry()
        self.limits = limits
        self.agent_id = agent_id
        self.task = task
        self.started = time.monotonic()
        self.toolbox = knowledge_toolbox(
            session, include_controls=include_controls, max_calls=max_tool_calls or limits.max_tool_calls,
            max_result_chars=limits.tool_result_max_chars, on_execution=self.telemetry.tool_call,
        )
        self.conversation = Conversation(
            client=client, messages=[{"role": "system", "content": system_prompt}],
            deadline=self.started + limits.time_budget_seconds, on_llm_call=self.telemetry.llm_call,
        )
        self.draft_result: DraftResult | None = None

    def investigate(self, task_prompt: str, *, max_rounds: int | None = None) -> str:
        self.conversation.messages.append({"role": "user", "content": task_prompt})
        return self.conversation.investigate(self.toolbox, max_rounds=max_rounds or self.limits.max_rounds)

    def draft(self, prompt: str, model: type[BaseModel], validate: Any) -> DraftResult:
        self.draft_result = self.conversation.draft(prompt, model, validate=validate,
                                                    attempts=self.limits.draft_attempts)
        return self.draft_result

    def finish(self, outcome: str, reason_code: str | None, guardrail_removals: int = 0) -> AgentRunSummary:
        prompt_tokens, output_tokens = self.conversation.tokens
        summary = AgentRunSummary(
            agent_id=self.agent_id, task=self.task, outcome=outcome, reason_code=reason_code,
            model=getattr(self.client, "model", "?"), prompt_version=PROMPT_VERSION,
            stop_reason=self.conversation.stop_reason or "not_started", rounds=self.conversation.rounds,
            llm_calls=len(self.conversation.calls), llm_time_ms=self.conversation.llm_time_ms,
            total_time_ms=round((time.monotonic() - self.started) * 1000, 1), prompt_tokens=prompt_tokens,
            output_tokens=output_tokens, tool_calls=len(self.toolbox.executions),
            tool_refusals=sum(1 for e in self.toolbox.executions if not e.ok),
            draft_attempts=self.draft_result.attempts if self.draft_result else 0,
            guardrail_removals=guardrail_removals,
            draft_problem_codes=tuple(sorted({problem_code(p) for p in
                                              (self.draft_result.problems if self.draft_result else ())})),
        )
        self.telemetry.run_finished(summary)
        return summary
