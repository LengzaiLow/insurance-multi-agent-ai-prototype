"""Test doubles and a small harness shared by the test suite.

These live under ``tests/`` (not in the package) so scripted "agent" output can never be
used by the application itself, the same rule as v1's ``tests/fakes.py``.
"""

from __future__ import annotations

import functools
import inspect
import json
import sqlite3
from collections.abc import Callable, Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from ops_lab.agents.ports import (
    AgentPorts,
    AnalysisInput,
    ConsolidationInput,
    ConsultationInput,
    RiskConsultationCompleted,
    RiskConsultationFailed,
    RiskConsultationIncomplete,
)
from ops_lab.config import PROJECT_ROOT
from ops_lab.contracts import (
    BusinessAnalysis,
    ConsolidatedRecommendation,
    ConsultationQuestionDraft,
    EvidencedStatement,
    MitigationProposal,
    NoFindingChange,
    ProcessChangeProposal,
    QuestionResponse,
    RiskAssessment,
    RiskFinding,
    human,
)
from ops_lab.knowledge import KnowledgeBase, KnowledgeError, KnowledgeSession, collect_citations
from ops_lab.staff import StaffDirectory
from ops_lab.store import SqliteStore, WorkflowRecord
from ops_lab.workflows import (
    PROCESS_CHANGE_DEFINITION,
    ApprovalService,
    SqliteWorkflowEngine,
    WorkflowService,
    build_steps,
)

STAFF_PATH = PROJECT_ROOT / "data" / "staff.json"
KNOWLEDGE_DIR = PROJECT_ROOT / "data" / "knowledge"
PROPOSAL_PATH = PROJECT_ROOT / "data" / "proposals" / "PRP-0001.json"
LAB_START = datetime(2026, 11, 12, 9, 0, tzinfo=UTC)  # tests pin "today" so document versions are fixed


@functools.lru_cache(maxsize=8)
def load_knowledge(path: str = str(KNOWLEDGE_DIR)) -> KnowledgeBase:
    """The knowledge base is immutable, so tests share one loaded copy per folder."""
    return KnowledgeBase.from_directory(Path(path))


class TickingClock:
    """Deterministic clock: starts at a fixed instant and moves 1 ms per reading."""

    def __init__(self, start: datetime = LAB_START) -> None:
        self.current = start

    def __call__(self) -> datetime:
        self.current += timedelta(milliseconds=1)
        return self.current

# Fictional staff (see data/staff.json)
SUBMITTER = "STF-001"  # business_manager
APPROVER = "STF-002"  # business_approver
RISK_OFFICER = "STF-003"  # risk_reviewer
DUAL_ROLE = "STF-004"  # risk_reviewer + business_approver
AI_OPERATOR = "STF-005"  # ai_operator
MANAGER_APPROVER = "STF-006"  # business_manager + business_approver
INACTIVE_RISK = "STF-007"  # risk_reviewer, inactive


class Crash(BaseException):
    """Simulates the process dying mid-step. The engine deliberately does not catch it."""


# ---------------------------------------------------------------------- sample data


def sample_proposal(submitted_by: str = SUBMITTER, *, title: str | None = None) -> ProcessChangeProposal:
    """PRP-0001 "Simplify motor claims intake", loaded from data/proposals/PRP-0001.json."""
    data = json.loads(PROPOSAL_PATH.read_text(encoding="utf-8"))
    data["submitted_by"] = submitted_by
    if title is not None:
        data["title"] = title
    return ProcessChangeProposal.model_validate(data)


def sample_analysis(**overrides: Any) -> BusinessAnalysis:
    data: dict[str, Any] = {
        "summary": "The proposal targets form abandonment. Three changes touch existing intake controls.",
        "intended_benefits": (
            EvidencedStatement(statement="Abandonment is highest on the long form.", citations=("BOP-METRICS@2026.1#2.1",)),
        ),
        "consultation_questions": (
            ConsultationQuestionDraft(question="Does deferring the police report number weaken theft fraud controls?"),
            ConsultationQuestionDraft(question="Is skipping identity re-verification compatible with intake standards?"),
        ),
        "produced_by": "model",
    }
    data.update(overrides)
    return BusinessAnalysis(**data)


DEFAULT_FINDINGS = (
    RiskFinding(
        finding_id="RF-1", title="Theft claims lodged without a police report number",
        description="Deferring the police report number removes an early fraud indicator for theft claims.",
        affected_change_ids=("CHG-2",), control_ids=("CTL-FRAUD-02",), citations=("RCS-FRAUD@2026.1#4.2",),
        severity="high", severity_rationale="Theft is the highest-value fraud category in the guidance.",
        suggested_mitigations=("Require the number within 48 hours before the claim progresses.",),
    ),
    RiskFinding(
        finding_id="RF-2", title="Identity re-verification removed for existing customers",
        description="Account takeover could be used to lodge claims in another customer's name.",
        affected_change_ids=("CHG-4",), control_ids=("CTL-INTAKE-01",), citations=("RCS-CLAIMS-INTAKE@2026.1#3.1",),
        severity="critical", severity_rationale="The intake standard makes identity verification mandatory.",
    ),
    RiskFinding(
        finding_id="RF-3", title="Photo-only evidence",
        description="Photos alone may not establish the extent of damage for higher-value claims.",
        affected_change_ids=("CHG-3",), control_ids=("CTL-EVID-03",), citations=("RCS-CLAIMS-INTAKE@2026.1#5.2",),
        severity="medium", severity_rationale="Mitigated by an assessor review above the threshold.",
    ),
)


def assessment_for(
    request: ConsultationInput,
    *,
    findings: Sequence[RiskFinding] = DEFAULT_FINDINGS,
    answer: Sequence[str] | None = None,
    completeness: str = "complete",
    produced_by: str = "model",
    request_message_id: str | None = None,
    cover_all: bool = True,
) -> RiskAssessment:
    """A well-formed assessment. With ``cover_all`` (the default), every change in scope that
    has no finding gets an evidenced "no material weakness" conclusion, as the M3 coverage
    rule requires of a complete consultation."""
    question_ids = request.request.question_ids if answer is None else tuple(answer)
    covered = {change for finding in findings for change in finding.affected_change_ids}
    no_finding = tuple(
        NoFindingChange(change_id=change, rationale="No control weakness found for this change.",
                        citations=(NO_FINDING_EVIDENCE.get(change, "RMP-POLICY@2026.1#4.1"),))
        for change in request.request.changes_in_scope if cover_all and change not in covered
    )
    return RiskAssessment(
        consultation_request_id=request_message_id or request.request_message_id,
        findings=tuple(findings),
        question_responses=tuple(
            QuestionResponse(question_id=qid, answer=f"Answer to {qid}.",
                             finding_ids=tuple(f.finding_id for f in findings)[:1])
            for qid in question_ids
        ),
        completeness=completeness,  # type: ignore[arg-type]
        produced_by=produced_by,  # type: ignore[arg-type]
        limitations=("Fictional guidance only.",),
        no_finding_changes=no_finding,
    )


# Shared sections (in force from 2026-01-01) that a well-behaved agent would cite for a
# "no material weakness" conclusion. The scripted agents read them before citing (read_cited).
NO_FINDING_EVIDENCE = {"CHG-1": "RCS-PRIVACY@2026.1#2.1", "CHG-5": "RCS-CONDUCT@2026.1#4"}


def completed(request: ConsultationInput) -> RiskConsultationCompleted:
    return RiskConsultationCompleted(assessment=assessment_for(request))


def incomplete(request: ConsultationInput) -> RiskConsultationIncomplete:
    return RiskConsultationIncomplete(
        reason="Guidance for photo evidence could not be retrieved.",
        partial_assessment=assessment_for(request, answer=("Q-1",), completeness="incomplete"),
        unanswered_question_ids=tuple(q for q in request.request.question_ids if q != "Q-1"),
    )


def failed(_: ConsultationInput) -> RiskConsultationFailed:
    return RiskConsultationFailed(reason="The local model returned an unusable draft twice.")


def faithful_consolidation(request: ConsolidationInput) -> ConsolidatedRecommendation:
    return ConsolidatedRecommendation(
        risk_assessment_ref=request.assessment_ref,
        summary="Proceed only with mitigations for every risk finding.",
        risk_finding_ids=request.assessment.finding_ids,
        mitigation_proposals=tuple(
            MitigationProposal(finding_id=fid, response="Business owner to design a mitigation.")
            for fid in request.assessment.finding_ids
        ),
        decision_requested="Decide whether to plan the changes with the listed mitigations.",
        produced_by="model",
    )


# ---------------------------------------------------------------------- scripted agents

# Script items: a contract, an exception (raised), or a callable taking (input) or
# (input, knowledge_session) and returning a contract.
Script = list[Any]


def _next(script: Script, request: Any, knowledge: KnowledgeSession, default: Callable[..., Any]) -> Any:
    item = script.pop(0) if script else default
    if isinstance(item, BaseException):
        raise item
    if callable(item) and not isinstance(item, BaseModel):
        takes_session = len(inspect.signature(item).parameters) >= 2
        return item(request, knowledge) if takes_session else item(request)
    return item


def read_cited(knowledge: KnowledgeSession, output: Any) -> None:
    """What a well-behaved agent does: it has read every passage it cites.

    Refused or missing sections are left alone. The workflow's evidence check will then
    reject those citations, which is exactly what the access and fabrication tests rely on.
    """
    for citation_id in collect_citations(output):
        try:
            knowledge.get_section(citation_id)
        except KnowledgeError:
            pass


class ScriptedBusinessAgent:
    def __init__(
        self, analyses: Script | None = None, consolidations: Script | None = None, *, reads_cited: bool = True
    ) -> None:
        self.analyses = list(analyses or [])
        self.consolidations = list(consolidations or [])
        self.reads_cited = reads_cited
        self.analysis_inputs: list[AnalysisInput] = []
        self.consolidation_inputs: list[ConsolidationInput] = []
        self.sessions: list[KnowledgeSession] = []

    def analyse_proposal(self, request: AnalysisInput, knowledge: KnowledgeSession, telemetry: Any = None) -> BusinessAnalysis:
        self.analysis_inputs.append(request)
        self.sessions.append(knowledge)
        output = _next(self.analyses, request, knowledge, lambda _: sample_analysis())
        if self.reads_cited:
            read_cited(knowledge, output)
        return output

    def consolidate(self, request: ConsolidationInput, knowledge: KnowledgeSession,
                    telemetry: Any = None) -> ConsolidatedRecommendation:
        self.consolidation_inputs.append(request)
        self.sessions.append(knowledge)
        output = _next(self.consolidations, request, knowledge, faithful_consolidation)
        if self.reads_cited:
            read_cited(knowledge, output)
        return output


class ScriptedRiskAgent:
    def __init__(self, results: Script | None = None, *, reads_cited: bool = True) -> None:
        self.results = list(results or [])
        self.reads_cited = reads_cited
        self.inputs: list[ConsultationInput] = []
        self.sessions: list[KnowledgeSession] = []

    def assess(self, request: ConsultationInput, knowledge: KnowledgeSession, telemetry: Any = None) -> Any:
        self.inputs.append(request)
        self.sessions.append(knowledge)
        output = _next(self.results, request, knowledge, completed)
        if self.reads_cited:
            read_cited(knowledge, output)
        return output


# ---------------------------------------------------------------------- harness


OPEN_LABS: list[Lab] = []  # closed by the autouse fixture in conftest.py


class Lab:
    """Store + engine + services on one SQLite file, with scripted agents."""

    def __init__(
        self,
        db_path: Path,
        *,
        business: ScriptedBusinessAgent | None = None,
        risk: ScriptedRiskAgent | None = None,
        max_attempts: int = 3,
        staff: StaffDirectory | None = None,
        knowledge: KnowledgeBase | None = None,
        clock: Callable[[], datetime] | None = None,
    ) -> None:
        self.db_path = db_path
        self.max_attempts = max_attempts
        self.staff = staff or StaffDirectory.from_json_file(STAFF_PATH)
        self.knowledge = knowledge or load_knowledge()
        self.clock = clock or TickingClock()
        self.business = business or ScriptedBusinessAgent()
        self.risk = risk or ScriptedRiskAgent()
        self.store = SqliteStore(db_path, clock=self.clock)
        self.ports = AgentPorts(business=self.business, risk=self.risk)
        self.engine = SqliteWorkflowEngine(
            self.store, PROCESS_CHANGE_DEFINITION, build_steps(self.ports, self.knowledge), self.staff,
            max_attempts=max_attempts,
        )
        self.workflows = WorkflowService(self.store, PROCESS_CHANGE_DEFINITION, self.staff)
        self.approvals = ApprovalService(self.store, PROCESS_CHANGE_DEFINITION, self.staff)
        OPEN_LABS.append(self)

    def close(self) -> None:
        self.store.close()

    def restart(
        self, *, business: ScriptedBusinessAgent | None = None, risk: ScriptedRiskAgent | None = None
    ) -> Lab:
        """Simulate an application restart: new connection, new engine, new (fresh) agents."""
        self.close()
        return Lab(self.db_path, business=business, risk=risk, max_attempts=self.max_attempts, staff=self.staff,
                   knowledge=self.knowledge, clock=self.clock)

    # ------------------------------------------------------------------ shortcuts

    def submit(self, proposal: ProcessChangeProposal | None = None, *, by: str = SUBMITTER) -> WorkflowRecord:
        return self.workflows.submit(proposal or sample_proposal(submitted_by=by), actor=human(by))

    def submit_and_run(self, proposal: ProcessChangeProposal | None = None, *, by: str = SUBMITTER) -> WorkflowRecord:
        workflow = self.submit(proposal, by=by)
        return self.engine.run_workflow(workflow.workflow_id)

    def package_sha(self, workflow_id: str) -> str:
        checkpoint = self.approvals.open_checkpoint(workflow_id)
        assert checkpoint is not None, f"{workflow_id} has no open checkpoint"
        return checkpoint.package_sha256

    def risk_decide(
        self, workflow_id: str, *, by: str = RISK_OFFICER, decision: str = "accept",
        conditions: Sequence[str] = (), rationale: str = "Findings are evidenced and proportionate.",
    ):
        return self.approvals.decide(
            workflow_id, "risk_review", actor=human(by), decision=decision, rationale=rationale,
            reviewed_artifact_sha256=self.package_sha(workflow_id), conditions=conditions,
        )

    def business_decide(
        self, workflow_id: str, *, by: str = APPROVER, decision: str = "approve",
        rationale: str = "Benefits justify planning with the risk conditions.",
    ):
        return self.approvals.decide(
            workflow_id, "business_decision", actor=human(by), decision=decision, rationale=rationale,
            reviewed_artifact_sha256=self.package_sha(workflow_id),
        )

    def state(self, workflow_id: str) -> str:
        return self.store.require_workflow(workflow_id).state

    def event_types(self, workflow_id: str | None = None) -> list[str]:
        return [event.event_type for event in self.store.list_events(workflow_id)]

    def message_types(self, workflow_id: str) -> list[str]:
        return [message.envelope.message_type for message in self.store.list_messages(workflow_id)]

    def artifact_kinds(self, workflow_id: str) -> list[str]:
        return [artifact.artifact_kind for artifact in self.store.list_artifacts(workflow_id)]

    def evidence_records(self, workflow_id: str) -> dict[str, Any]:
        """Latest retrieval record per step state."""
        records: dict[str, Any] = {}
        for artifact in self.store.list_artifacts(workflow_id, kind="retrieval_record"):
            records[artifact.content.step_state] = artifact.content
        return records


def raw_connection(db_path: Path) -> sqlite3.Connection:
    """A second connection with direct file access: the 'someone bypasses the services' scenario."""
    connection = sqlite3.connect(str(db_path), isolation_level=None)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


# ---------------------------------------------------------------------- scripted model (M3)


class ScriptedChatClient:
    """A ChatClient that replays prepared model responses and records every request.

    Only the *model* is scripted: the tool calls it requests are executed for real by the
    agent's Toolbox against a real KnowledgeSession. Items are a ChatResult, an exception
    (raised), or a callable ``(messages, tools, response_format) -> ChatResult``.
    """

    model = "scripted-test-model"

    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.requests: list[dict[str, Any]] = []

    def chat(self, messages, *, tools=None, response_format=None):  # noqa: ANN001 - mirrors ChatClient
        import copy  # noqa: PLC0415

        self.requests.append({"messages": copy.deepcopy(messages), "tools": tools, "response_format": response_format})
        if not self._responses:
            raise AssertionError("ScriptedChatClient ran out of scripted responses")
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        if callable(item):
            return item(messages, tools, response_format)
        return item

    @property
    def remaining(self) -> int:
        return len(self._responses)

    def all_text(self) -> str:
        return "\n".join(str(m.get("content", "")) for r in self.requests for m in r["messages"])


def model_tool_call(name: str, **arguments: Any):
    from ops_lab.llm import ChatResult, ToolCallRequest  # noqa: PLC0415

    return ChatResult(content="", tool_calls=[ToolCallRequest(name, arguments)], duration_ms=5.0,
                      prompt_tokens=100, output_tokens=10)


def model_reply(content: str):
    from ops_lab.llm import ChatResult  # noqa: PLC0415

    return ChatResult(content=content, duration_ms=5.0, prompt_tokens=100, output_tokens=20)


def model_json(data: dict) -> Any:
    return model_reply(json.dumps(data))


def first_sentence(citation_id: str) -> str:
    """A verbatim sentence from a section, as a well-behaved model would quote it."""
    text = load_knowledge().lookup(citation_id)[1].clean_text
    return text.split(". ")[0].rstrip(".") + "."


def model_tool_calls(*calls: tuple[str, dict]):
    """One model turn requesting several tool calls (as real models do)."""
    from ops_lab.llm import ChatResult, ToolCallRequest  # noqa: PLC0415

    return ChatResult(content="", tool_calls=[ToolCallRequest(name, args) for name, args in calls], duration_ms=5.0,
                      prompt_tokens=100, output_tokens=10)
