"""Repeated Risk consultations on frozen inputs (mode ``risk_only``) and whole workflows (``end_to_end``).

**Freezing an input (production path).** ``freeze_input`` submits a proposal to the real
``process_change_proposal`` workflow on a scratch database, with the real Business Operations
Agent. The production Business step builds the consultation request
(``build_consultation_request``: the mandated Q-1 plus the Business Agent's questions), and the
production Risk step issues the Business knowledge grants and opens the Risk session. At that
point a capturing port stands in for the Risk Agent: it records exactly what production hands
the Risk Agent and runs no assessment. The result is a ``FrozenInput``, with the grant IDs,
their scope and their source artifact.

**A risk_only run.** The production ``OllamaRiskAgent.assess`` runs on the frozen consultation,
in a session opened by the production ``KnowledgeBase`` with either the frozen grants
(re-issued through ``issue_grants`` and refused if they no longer match) or none (the
``no_grants`` diagnostic). Afterwards the same post-checks as the production step are applied
(``classify_consultation`` and ``evidence_problems``), so a run is recorded as production would
have treated it. Differences from production, by design: no audit trail, no artifact storage
and no engine retry (each attempt is its own run).

**An end_to_end run** is the whole workflow, on its own fresh scratch database, up to the
first human checkpoint (never past it: nothing here can decide an approval).

**Integrity.**

* every model request and response is kept in a transcript (``var/``, git-ignored);
* runs are appended to ``results.jsonl`` only when finished, so an interrupted experiment
  resumes without duplicating or losing a completed run;
* a no_grants diagnostic whose frozen input has no grants would receive exactly the grants
  condition's input, so it is not run: it is recorded once in ``skipped.jsonl`` with the
  reason and the grant count, and never counted as a result;
* an experiment refuses to resume in a changed environment (code, prompts, corpus, model);
* the runner never stops, starts or loads a model. A ``cold`` run only proceeds when Ollama
  reports the model as not loaded (a person unloads it deliberately beforehand);
* this module never imports or opens the reference assessments (structural and runtime tests).
"""

from __future__ import annotations

import copy
import json
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, date, datetime, timedelta
from datetime import time as clock_time
from pathlib import Path
from typing import Any, Protocol

import httpx
import ollama

from ops_lab.agents.base import AgentLimits, AgentModelError, problem_code
from ops_lab.agents.business import OllamaBusinessAgent
from ops_lab.agents.ports import AgentPorts, ConsultationInput, RiskConsultationFailed
from ops_lab.agents.risk import OllamaRiskAgent
from ops_lab.agents.runtime import build_ollama_ports
from ops_lab.agents.telemetry import RecordingTelemetry
from ops_lab.app.runner import RunnerLock
from ops_lab.canonical import content_sha256
from ops_lab.config import PROJECT_ROOT, Settings
from ops_lab.contracts import RISK_AGENT, ProcessChangeProposal, human
from ops_lab.evaluation.records import (
    Environment,
    FreezeSource,
    FrozenGrant,
    FrozenInput,
    GrantRefusalRecord,
    RunRecord,
    SkippedRun,
    append_record,
    append_skip,
    file_sha256,
    read_records,
    read_skips,
    write_json,
)
from ops_lab.ids import iso, utc_now
from ops_lab.knowledge import KnowledgeBase, collect_citations
from ops_lab.knowledge.evidence import evidence_problems
from ops_lab.llm.client import ChatClient, ChatResult, LLMError
from ops_lab.metrics import workflow_metrics
from ops_lab.staff import StaffDirectory
from ops_lab.store import SqliteStore
from ops_lab.workflows import PROCESS_CHANGE_DEFINITION, SqliteWorkflowEngine, WorkflowService, build_steps
from ops_lab.workflows.process_change import State
from ops_lab.workflows.rules import classify_consultation

DEFAULT_ROOT = PROJECT_ROOT / "var" / "evaluation"
INFRASTRUCTURE_CODES = frozenset({"llm_unavailable", "llm_model_missing"})
EVALUATION_DATA = PROJECT_ROOT / "data" / "evaluation"


class EvaluationError(Exception):
    """A refusal by the runner (not a model failure)."""


class EnvironmentChanged(EvaluationError):
    pass


class GrantDrift(EvaluationError):
    pass


def refuse_reference_path(path: Path) -> Path:
    """The runner only ever reads proposals and frozen inputs, never reference assessments."""
    resolved = Path(path).resolve()
    if "references" in resolved.parts or resolved.name.startswith("REF-"):
        raise EvaluationError(f"{Path(path).name}: the runner never reads reference assessments")
    return resolved


# ---------------------------------------------------------------------- model access


class RecordingChatClient:
    """Wraps the real client and keeps every request delta and response (the run transcript)."""

    def __init__(self, inner: ChatClient) -> None:
        self.inner = inner
        self.model = inner.model
        self.calls: list[dict[str, Any]] = []
        self._sent = 0

    def chat(self, messages: list[dict[str, Any]], *, tools: list[dict[str, Any]] | None = None,
             response_format: dict[str, Any] | None = None) -> ChatResult:
        entry: dict[str, Any] = {
            "index": len(self.calls) + 1, "new_messages": copy.deepcopy(messages[self._sent:]),
            "message_count": len(messages), "tools": sorted(t.get("function", {}).get("name", "?") for t in tools or ()),
            "structured_output": response_format is not None,
        }
        if not self.calls:
            entry["initial_prompt_sha256"] = content_sha256(messages)
            entry["tool_schema_sha256"] = content_sha256(tools or [])
        self._sent = len(messages)
        try:
            result = self.inner.chat(messages, tools=tools, response_format=response_format)
        except LLMError as exc:
            entry["error"] = exc.code
            self.calls.append(entry)
            raise
        entry["response"] = {
            "content": result.content, "tool_calls": [{"name": c.name, "arguments": c.arguments} for c in result.tool_calls],
            "prompt_tokens": result.prompt_tokens, "output_tokens": result.output_tokens,
            "duration_ms": result.duration_ms, "server_ms": result.server_ms, "done_reason": result.done_reason,
        }
        self.calls.append(entry)
        return result

    @property
    def initial_prompt_sha256(self) -> str | None:
        return self.calls[0].get("initial_prompt_sha256") if self.calls else None

    @property
    def tool_schema_sha256(self) -> str | None:
        return self.calls[0].get("tool_schema_sha256") if self.calls else None


@dataclass(frozen=True)
class ModelDescription:
    digest: str | None
    server_version: str | None


class ModelInspector(Protocol):
    def describe(self) -> ModelDescription: ...

    def loaded(self) -> bool | None: ...


class OllamaInspector:
    """Reads model metadata from the local Ollama server. It never pulls, loads or stops a model."""

    def __init__(self, settings: Settings) -> None:
        self.host = settings.ollama_host
        self.model = settings.ollama_model
        self._client = ollama.Client(host=self.host, timeout=10.0)

    def _names(self, entry: Any) -> set[str]:
        return {str(getattr(entry, attr, "") or "") for attr in ("model", "name")}

    def describe(self) -> ModelDescription:
        version = digest = None
        try:
            version = httpx.get(f"{self.host}/api/version", timeout=5.0).json().get("version")
            for entry in self._client.list().models:
                if {self.model, f"{self.model}:latest"} & self._names(entry):
                    digest = getattr(entry, "digest", None)
        except (httpx.HTTPError, ConnectionError, ValueError, ollama.ResponseError):
            pass
        return ModelDescription(digest, version)

    def loaded(self) -> bool | None:
        try:
            return any({self.model, f"{self.model}:latest"} & self._names(m) for m in self._client.ps().models)
        except (httpx.HTTPError, ConnectionError, ollama.ResponseError):
            return None


class ShiftedClock:
    """Real elapsed time, on a fixed calendar date: the proposal date (``as_of``) stays the same
    whenever an experiment runs, so the same document versions are in force."""

    def __init__(self, as_of: date) -> None:
        self.anchor = datetime.combine(as_of, clock_time(9, 0), tzinfo=UTC)
        self.started = time.monotonic()

    def __call__(self) -> datetime:
        return self.anchor + timedelta(seconds=time.monotonic() - self.started)


# ---------------------------------------------------------------------- experiments


@dataclass
class Experiment:
    root: Path
    name: str

    @property
    def folder(self) -> Path:
        return self.root / self.name

    @property
    def results(self) -> Path:
        return self.folder / "results.jsonl"

    @property
    def skipped(self) -> Path:
        return self.folder / "skipped.jsonl"

    def input_path(self, proposal_id: str) -> Path:
        return self.folder / "inputs" / f"{proposal_id}.json"

    def transcript_path(self, run_id: str) -> Path:
        return self.folder / "transcripts" / f"{run_id}.json"

    def relative(self, path: Path) -> str:
        return path.relative_to(self.folder).as_posix()

    def lock(self) -> RunnerLock:
        return RunnerLock(self.folder / "experiment")

    def open(self, environment: Environment, *, as_of: date) -> dict[str, Any]:
        """Create the experiment, or check that the stored environment still matches."""
        meta_path = self.folder / "experiment.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            stored = Environment.model_validate(meta["environment"])
            changed = sorted(k for k, v in environment.comparable().items() if stored.comparable().get(k) != v)
            if changed:
                raise EnvironmentChanged(f"experiment {self.name} was started in a different environment "
                                         f"({', '.join(changed)}); start a new experiment instead")
            return meta
        meta = {"experiment": self.name, "created_at": iso(utc_now()), "as_of": as_of.isoformat(),
                "environment": environment.model_dump(mode="json"), "environment_sha256": environment.sha256}
        write_json(meta_path, meta)
        return meta

    def completed_run_ids(self) -> set[str]:
        return {r.run_id for r in read_records(self.results) if r.outcome != "infrastructure"}

    def load_input(self, proposal_id: str) -> FrozenInput:
        return FrozenInput.model_validate_json(self.input_path(proposal_id).read_text(encoding="utf-8"))


def proposal_id_of(path: Path) -> str:
    stem = Path(path).stem
    if not (stem.startswith("PRP-") and len(stem) == 8 and stem[4:].isdigit()):
        raise EvaluationError(f"{Path(path).name}: proposal files are named PRP-NNNN.json")
    return stem


def load_proposal(path: Path) -> ProcessChangeProposal:
    return ProcessChangeProposal.model_validate_json(refuse_reference_path(path).read_text(encoding="utf-8"))


# ---------------------------------------------------------------------- freezing


class _CaptureRiskPort:
    """Stands in for the Risk Agent during a freeze: records its input, assesses nothing."""

    def __init__(self) -> None:
        self.request: ConsultationInput | None = None
        self.grants: tuple[Any, ...] = ()
        self.refusals: tuple[Any, ...] = ()

    def assess(self, request: ConsultationInput, knowledge: Any, telemetry: Any = None) -> RiskConsultationFailed:
        record = knowledge.to_record()
        self.request = request
        self.grants = record.grants
        self.refusals = tuple(d for d in record.denials if d.code in ("not_found", "not_effective", "not_grantable"))
        return RiskConsultationFailed(reason="Captured for evaluation: no Risk assessment was run in this "
                                             "scratch database.")


def freeze_input(
    experiment: Experiment, proposal_path: Path, *, settings: Settings, kb: KnowledgeBase, staff: StaffDirectory,
    client: ChatClient, environment: Environment, as_of: date,
) -> FrozenInput:
    """Run the production Business step for one proposal and freeze what Risk would receive."""
    proposal_path = refuse_reference_path(proposal_path)
    proposal_id = proposal_id_of(proposal_path)
    proposal = load_proposal(proposal_path)
    db_path = experiment.folder / "freeze" / f"{proposal_id}.db"
    if db_path.exists():
        raise EvaluationError(f"{proposal_id} is already frozen in experiment {experiment.name}")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    recorder = RecordingChatClient(client)
    capture = _CaptureRiskPort()
    store = SqliteStore(db_path, clock=ShiftedClock(as_of))
    try:
        limits = AgentLimits.from_settings(settings)
        ports = AgentPorts(business=OllamaBusinessAgent(recorder, limits), risk=capture)
        engine = SqliteWorkflowEngine(store, PROCESS_CHANGE_DEFINITION, build_steps(ports, kb), staff,
                                      max_attempts=settings.max_step_attempts)
        workflow = WorkflowService(store, PROCESS_CHANGE_DEFINITION, staff).submit(
            proposal, actor=human(proposal.submitted_by))
        workflow = engine.run_workflow(workflow.workflow_id)
        write_json(experiment.folder / "freeze" / f"{proposal_id}.transcript.json",
                   {"proposal_id": proposal_id, "calls": recorder.calls})
        if capture.request is None:
            raise EvaluationError(f"{proposal_id}: the Business step ended in {workflow.state}; nothing to freeze")
        analyses = store.list_artifacts(workflow.workflow_id, kind="business_analysis")
        analysis = analyses[-1]
        write_json(experiment.folder / "freeze" / f"{proposal_id}.analysis.json", analysis.content.model_dump(mode="json"))
    finally:
        store.close()
    citations = tuple(collect_citations(analysis.content))
    reason = f"cited in business analysis {analysis.artifact_id}"
    frozen = FrozenInput(
        proposal_id=proposal_id, proposal_path=_display_path(proposal_path), proposal_sha256=file_sha256(proposal_path),
        as_of=as_of, consultation=capture.request, analysis_citations=citations, grant_reason=reason,
        grant_source_artifact_id=analysis.artifact_id,
        grants=tuple(FrozenGrant(citation_id=g.citation_id, reason=g.reason, source_artifact_id=g.source_artifact_id)
                     for g in capture.grants),
        grant_refusals=tuple(GrantRefusalRecord(citation_id=d.target, code=d.code, detail=d.detail)
                             for d in capture.refusals),
        source=FreezeSource(scratch_db=experiment.relative(db_path), workflow_id=workflow.workflow_id,
                            analysis_artifact_id=analysis.artifact_id, analysis_sha256=analysis.sha256,
                            analysis_produced_by=analysis.content.produced_by,
                            environment_sha256=environment.sha256, frozen_at=iso(utc_now())),
    )
    reissued = _issue(kb, frozen)[0]
    if reissued != frozen.grants:  # the capture and a fresh issue must agree
        raise GrantDrift(f"{proposal_id}: the captured grants differ from a fresh issue_grants call")
    write_json(experiment.input_path(proposal_id), frozen.model_dump(mode="json"))
    return frozen


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return path.name


def _issue(kb: KnowledgeBase, frozen: FrozenInput) -> tuple[tuple[FrozenGrant, ...], Any]:
    decision = kb.issue_grants(RISK_AGENT, frozen.analysis_citations, as_of=frozen.as_of, reason=frozen.grant_reason,
                               source_artifact_id=frozen.grant_source_artifact_id)
    return tuple(FrozenGrant(citation_id=g.citation_id, reason=g.reason, source_artifact_id=g.source_artifact_id)
                 for g in decision.grants), decision


# ---------------------------------------------------------------------- one run


@dataclass(frozen=True)
class RunSpec:
    mode: str
    condition: str
    model_state: str
    repeat: int
    proposal_id: str
    proposal_path: Path | None = None  # end_to_end only

    @property
    def run_id(self) -> str:
        return f"{self.proposal_id}.{self.condition}.{self.model_state}.r{self.repeat}"


def production_check(consultation: ConsultationInput, session: Any, result: Any) -> dict[str, Any]:
    """The production Risk step's post-checks (process_change._consult), applied to this result."""
    verdict = classify_consultation(request_message_id=consultation.request_message_id, request=consultation.request,
                                    result=result)
    problems = evidence_problems(session, verdict.assessment, check_controls=verdict.assessment is not None,
                                 guard_confidential=result)
    return {"classified_outcome": verdict.outcome, "downgrade_reasons": list(verdict.downgrade_reasons),
            "evidence_problem_codes": sorted({problem_code(p) for p in problems}),
            "step_output_rejected": bool(problems)}


def _plain(value: Any) -> Any:
    """JSON-normalised (tuples become lists), so a record equals its own saved copy."""
    return json.loads(json.dumps(value, default=str))


def _outcome(agent_outcome: str | None, check: dict[str, Any]) -> str:
    if check["step_output_rejected"]:
        return "rejected_by_step_check"
    if agent_outcome == "model":
        return "completed" if check["classified_outcome"] == "completed" else "downgraded"
    return {"model_incomplete": "model_incomplete", "fallback": "fallback"}.get(agent_outcome or "", "crash")


def run_risk_only(
    experiment: Experiment, spec: RunSpec, frozen: FrozenInput, *, kb: KnowledgeBase, client: ChatClient,
    limits: AgentLimits, environment_sha256: str, model_loaded_before: bool | None,
) -> RunRecord:
    if spec.condition == "grants":
        grants_now, decision = _issue(kb, frozen)
        if grants_now != frozen.grants:
            raise GrantDrift(f"{frozen.proposal_id}: issue_grants no longer reproduces the frozen grants")
        grants, refusals, frozen_grants = decision.grants, decision.refusals, frozen.grants
    else:
        grants, refusals, frozen_grants = (), (), ()
    consultation = frozen.consultation
    denials: list[Any] = []
    session = kb.open_session(RISK_AGENT, as_of=frozen.as_of, workflow_id=consultation.workflow_id,
                              revision=consultation.revision, step_state=State.RISK_CONSULTATION, grants=grants,
                              grant_refusals=refusals, on_denial=denials.append)
    telemetry = RecordingTelemetry()
    recorder = RecordingChatClient(client)
    agent = OllamaRiskAgent(recorder, limits)
    started_at, started = iso(utc_now()), time.perf_counter()
    result: Any = None
    error_code: str | None = None
    try:
        result = agent.assess(consultation, session, telemetry)
    except AgentModelError as exc:
        error_code = exc.code
    except Exception as exc:  # noqa: BLE001 - any other failure is recorded, and the experiment continues
        error_code = f"crash:{type(exc).__name__}"
    wall_ms = round((time.perf_counter() - started) * 1000, 1)
    summary = telemetry.runs[-1] if telemetry.runs else None
    check: dict[str, Any] = {}
    if result is not None:
        check = production_check(consultation, session, result)
        outcome = _outcome(summary.outcome if summary else None, check)
    elif error_code in INFRASTRUCTURE_CODES:
        outcome = "infrastructure"
    else:
        outcome = "crash" if (error_code or "").startswith("crash:") else "error"
    transcript = experiment.transcript_path(spec.run_id)
    write_json(transcript, {"run_id": spec.run_id, "calls": recorder.calls})
    assessment = getattr(result, "assessment", None) or getattr(result, "partial_assessment", None)
    cited = session.verify_citations(collect_citations(result)).verified if result is not None else ()
    return RunRecord(
        experiment=experiment.name, run_id=spec.run_id, mode="risk_only", condition=spec.condition,
        model_state=spec.model_state, repeat=spec.repeat, proposal_id=frozen.proposal_id, input_sha256=frozen.sha256,
        environment_sha256=environment_sha256, started_at=started_at, finished_at=iso(utc_now()), wall_ms=wall_ms,
        model_loaded_before=model_loaded_before, outcome=outcome, error_code=error_code, grants=frozen_grants,
        result=result.model_dump(mode="json") if result is not None else None,
        assessment=assessment.model_dump(mode="json") if assessment is not None else None,
        production_check=check, agent_runs=tuple(_plain(r.as_data()) for r in telemetry.runs),
        llm_calls=tuple(_plain(asdict(c)) for c in telemetry.llm_calls),
        tool_calls=tuple(_plain({"index": t.index, "name": t.name, "ok": t.ok, "code": t.code,
                                 "duration_ms": t.duration_ms, "audit": t.audit}) for t in telemetry.tool_calls),
        denials=tuple(d.model_dump(mode="json") for d in denials),
        retrieval=session.to_record(cited=cited).model_dump(mode="json"),
        initial_prompt_sha256=recorder.initial_prompt_sha256, tool_schema_sha256=recorder.tool_schema_sha256,
        transcript=experiment.relative(transcript),
    )


def run_end_to_end(
    experiment: Experiment, spec: RunSpec, *, settings: Settings, kb: KnowledgeBase, staff: StaffDirectory,
    client: ChatClient, as_of: date, environment_sha256: str, model_loaded_before: bool | None,
) -> RunRecord:
    """The whole workflow on a fresh scratch database, stopping at the first human checkpoint."""
    assert spec.proposal_path is not None
    proposal = load_proposal(spec.proposal_path)
    db_path = experiment.folder / "e2e" / f"{spec.run_id}.db"
    if db_path.exists():  # left by an interrupted attempt of this same run, which has no record
        for leftover in db_path.parent.glob(f"{db_path.name}*"):
            leftover.unlink()
    db_path.parent.mkdir(parents=True, exist_ok=True)
    recorder = RecordingChatClient(client)
    store = SqliteStore(db_path, clock=ShiftedClock(as_of))
    started_at, started = iso(utc_now()), time.perf_counter()
    error_code = None
    state = "not_submitted"
    risk_artifacts: list[Any] = []
    workflow_data: dict[str, Any] = {"state": state, "agent_runs": [], "scratch_db": experiment.relative(db_path)}
    try:
        engine = SqliteWorkflowEngine(store, PROCESS_CHANGE_DEFINITION,
                                      build_steps(build_ollama_ports(settings, client=recorder), kb), staff,
                                      max_attempts=settings.max_step_attempts)
        workflow = WorkflowService(store, PROCESS_CHANGE_DEFINITION, staff).submit(
            proposal, actor=human(proposal.submitted_by))
        try:
            workflow = engine.run_workflow(workflow.workflow_id)
        except Exception as exc:  # noqa: BLE001 - recorded; the experiment continues
            error_code = f"crash:{type(exc).__name__}"
        wid = workflow.workflow_id
        state = store.require_workflow(wid).state
        events = store.list_events(wid)
        risk_artifacts = store.list_artifacts(wid, kind="risk_assessment")
        responses = [m.envelope.payload for m in store.list_messages(wid)
                     if m.envelope.message_type == "consultation_response"]
        workflow_data.update({
            "workflow_id": wid, "state": state, "metrics": workflow_metrics(store, wid),
            "consultation_outcomes": [r.outcome for r in responses],
            "agent_runs": [e.data for e in events if e.event_type == "agent.run"],
        })
    except Exception as exc:  # noqa: BLE001 - e.g. the submission itself was refused
        error_code = error_code or f"crash:{type(exc).__name__}"
    finally:
        store.close()
    wall_ms = round((time.perf_counter() - started) * 1000, 1)
    transcript = experiment.transcript_path(spec.run_id)
    write_json(transcript, {"run_id": spec.run_id, "calls": recorder.calls})
    assessment = risk_artifacts[-1].content.model_dump(mode="json") if risk_artifacts else None
    outcome = "crash" if error_code else ("reached_review" if state == State.AWAITING_RISK_REVIEW else "workflow_failed")
    risk_runs = tuple(r for r in workflow_data["agent_runs"] if r.get("agent_id") == "risk-compliance")
    return RunRecord(
        experiment=experiment.name, run_id=spec.run_id, mode="end_to_end", condition="end_to_end",
        model_state=spec.model_state, repeat=spec.repeat, proposal_id=spec.proposal_id,
        input_sha256=file_sha256(spec.proposal_path), environment_sha256=environment_sha256, started_at=started_at,
        finished_at=iso(utc_now()), wall_ms=wall_ms, model_loaded_before=model_loaded_before, outcome=outcome,
        error_code=error_code, assessment=assessment, agent_runs=tuple(_plain(r) for r in risk_runs),
        initial_prompt_sha256=recorder.initial_prompt_sha256, tool_schema_sha256=recorder.tool_schema_sha256,
        transcript=experiment.relative(transcript), workflow=_plain(workflow_data),
    )


# ---------------------------------------------------------------------- plans


def plan_runs(proposal_ids: Sequence[str], *, mode: str, conditions: Sequence[str], repeats: int,
              model_state: str = "warm", proposal_paths: dict[str, Path] | None = None) -> list[RunSpec]:
    """Interleaved: every proposal and condition once, then again, so slow drift spreads evenly."""
    return [RunSpec(mode, condition, model_state, repeat, pid, (proposal_paths or {}).get(pid))
            for repeat in range(1, repeats + 1) for pid in proposal_ids for condition in conditions]


@dataclass
class PlanReport:
    executed: list[RunRecord] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)  # already completed (resume)
    not_applicable: list[SkippedRun] = field(default_factory=list)  # not run: could not differ (recorded once)
    stopped: str | None = None  # why the plan stopped early, if it did


def execute_plan(
    experiment: Experiment, plan: Sequence[RunSpec], *, run: Callable[[RunSpec, bool | None], RunRecord],
    inspector: ModelInspector, max_runs: int | None = None, on_record: Callable[[RunRecord], None] | None = None,
    skip: Callable[[RunSpec], SkippedRun | None] | None = None,
) -> PlanReport:
    """Run each spec not yet completed, appending each record as soon as it finishes.

    ``skip`` decides, before any model is involved, whether a spec is not applicable. A skip is
    recorded once (a resumed plan finds it again and does not repeat the line).
    """
    report = PlanReport()
    with experiment.lock():
        done = experiment.completed_run_ids()
        recorded_skips = {s.run_id: s for s in read_skips(experiment.skipped)}
        for spec in plan:
            if spec.run_id in done:
                report.skipped.append(spec.run_id)
                continue
            not_applicable = recorded_skips.get(spec.run_id) or (skip(spec) if skip is not None else None)
            if not_applicable is not None:
                if spec.run_id not in recorded_skips:
                    append_skip(experiment.skipped, not_applicable)
                    recorded_skips[spec.run_id] = not_applicable
                report.not_applicable.append(not_applicable)
                continue
            if max_runs is not None and len(report.executed) >= max_runs:
                report.stopped = "max_runs"
                break
            loaded = inspector.loaded()
            if spec.model_state == "cold" and loaded is not False:
                report.stopped = "needs_model_unloaded"  # the runner never unloads a model itself
                break
            record = run(spec, loaded)
            append_record(experiment.results, record)
            report.executed.append(record)
            if on_record is not None:
                on_record(record)
            if record.outcome == "infrastructure":
                report.stopped = "infrastructure"
                break
    return report


def risk_only_runner(experiment: Experiment, *, kb: KnowledgeBase, client: ChatClient, limits: AgentLimits,
                     environment_sha256: str) -> Callable[[RunSpec, bool | None], RunRecord]:
    def run(spec: RunSpec, loaded: bool | None) -> RunRecord:
        return run_risk_only(experiment, spec, experiment.load_input(spec.proposal_id), kb=kb, client=client,
                             limits=limits, environment_sha256=environment_sha256, model_loaded_before=loaded)

    return run


def skip_identical_no_grants(experiment: Experiment) -> Callable[[RunSpec], SkippedRun | None]:
    """No_grants runs are diagnostic only when the frozen input actually has grants to withhold."""

    def skip(spec: RunSpec) -> SkippedRun | None:
        if spec.mode != "risk_only" or spec.condition != "no_grants":
            return None
        frozen = experiment.load_input(spec.proposal_id)
        if frozen.grants:
            return None
        return SkippedRun(experiment=experiment.name, run_id=spec.run_id, mode="risk_only", condition="no_grants",
                          model_state=spec.model_state, repeat=spec.repeat, proposal_id=spec.proposal_id,
                          input_sha256=frozen.sha256, reason="no_grants_input_identical", grant_count=0,
                          recorded_at=iso(utc_now()))

    return skip


def end_to_end_runner(experiment: Experiment, *, settings: Settings, kb: KnowledgeBase, staff: StaffDirectory,
                      client: ChatClient, as_of: date, environment_sha256: str
                      ) -> Callable[[RunSpec, bool | None], RunRecord]:
    return lambda spec, loaded: run_end_to_end(experiment, spec, settings=settings, kb=kb, staff=staff, client=client,
                                               as_of=as_of, environment_sha256=environment_sha256,
                                               model_loaded_before=loaded)
