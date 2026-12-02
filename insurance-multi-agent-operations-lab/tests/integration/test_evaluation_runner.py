"""The M7 experiment runner with a scripted model: freezing, runs, resume, failures and isolation."""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pytest
from agent_scripts import ANALYSIS_DRAFT, READY, analysis_script, consolidation_script, risk_draft, risk_script
from fakes import ScriptedChatClient, load_knowledge, model_json, model_tool_calls
from git_checkout import requires_git_checkout

from ops_lab.agents.base import AgentLimits
from ops_lab.agents.risk import OllamaRiskAgent
from ops_lab.config import PROJECT_ROOT, Settings
from ops_lab.evaluation import runner as runner_module
from ops_lab.evaluation.__main__ import Dependencies, main
from ops_lab.evaluation.records import (
    CorruptResults,
    Environment,
    FrozenGrant,
    RunRecord,
    capture_environment,
    read_records,
    read_skips,
)
from ops_lab.evaluation.runner import (
    EnvironmentChanged,
    EvaluationError,
    Experiment,
    GrantDrift,
    ModelDescription,
    RecordingChatClient,
    RunSpec,
    execute_plan,
    freeze_input,
    plan_runs,
    refuse_reference_path,
    risk_only_runner,
    run_risk_only,
    skip_identical_no_grants,
)
from ops_lab.llm import LLMUnavailableError
from ops_lab.llm.client import LLMTimeoutError
from ops_lab.staff import StaffDirectory

pytestmark = pytest.mark.integration

KB = load_knowledge()
SETTINGS = Settings()
PRP_0001 = PROJECT_ROOT / "data" / "proposals" / "PRP-0001.json"
AS_OF = date(2026, 11, 12)
VENDOR = "BOP-VENDOR@2026.1#2.1"  # restricted to Business Operations: Risk can read it only through a grant
QUESTIONS = ["Q-1", "Q-2"]


def business_script() -> list[Any]:
    draft = {**ANALYSIS_DRAFT,
             "benefits": [{"statement": "Abandonment is 41 percent.", "citations": ["BOP-METRICS@2026.1#2.1"]}],
             "drawbacks": [{"statement": "Each phone lodgement has a per-call price.", "citations": [VENDOR]}]}
    return [model_tool_calls(("get_knowledge_section", {"citation_id": "BOP-METRICS@2026.1#2.1"}),
                             ("get_knowledge_section", {"citation_id": VENDOR})),
            READY, model_json(draft)]


def bad_risk_script() -> list[Any]:
    """Three drafts that each cite a section the agent never retrieved: a deterministic fallback."""
    draft = risk_draft(QUESTIONS)
    draft["findings"][0]["citations"] = ["RCS-FRAUD@2026.1#5"]
    draft["findings"][0]["evidence_quotes"] = []
    return risk_script(QUESTIONS, draft, extra_drafts=[model_json(draft), model_json(draft)])


class FakeInspector:
    def __init__(self, loaded: list[bool | None] | None = None) -> None:
        self._loaded = list(loaded or [])

    def describe(self) -> ModelDescription:
        return ModelDescription("sha256:scripted", "0.0-test")

    def loaded(self) -> bool | None:
        return self._loaded.pop(0) if self._loaded else True


def environment() -> Environment:
    return capture_environment(root=PROJECT_ROOT, settings=SETTINGS, corpus_sha256=KB.corpus_sha256,
                               model_digest="sha256:scripted", ollama_version="0.0-test")


def frozen_experiment(tmp_path: Path) -> tuple[Experiment, Any, Environment]:
    experiment = Experiment(tmp_path, "exp")
    env = environment()
    experiment.open(env, as_of=AS_OF)
    frozen = freeze_input(experiment, PRP_0001, settings=SETTINGS, kb=KB,
                          staff=StaffDirectory.from_json_file(SETTINGS.staff_path),
                          client=ScriptedChatClient(business_script()), environment=env, as_of=AS_OF)
    return experiment, frozen, env


def risk_run(experiment: Experiment, frozen: Any, env: Environment, script: list[Any], *, condition: str = "grants",
             repeat: int = 1) -> RunRecord:
    return run_risk_only(experiment, RunSpec("risk_only", condition, "warm", repeat, frozen.proposal_id), frozen, kb=KB,
                         client=ScriptedChatClient(script), limits=AgentLimits(), environment_sha256=env.sha256,
                         model_loaded_before=True)


# ---------------------------------------------------------------------- freezing


def test_freezing_captures_what_the_production_workflow_gives_the_risk_agent(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    consultation = frozen.consultation
    assert consultation.request.question_ids == ("Q-1", "Q-2")  # mandated question + the Business Agent's
    assert consultation.request.questions[0].mandated
    assert consultation.request.changes_in_scope == ("CHG-1", "CHG-2", "CHG-3", "CHG-4", "CHG-5")
    assert set(frozen.analysis_citations) == {"BOP-METRICS@2026.1#2.1", VENDOR}
    # Only the restricted Business section needs a grant; shared sections are readable anyway.
    assert frozen.grants == (FrozenGrant(citation_id=VENDOR, reason=f"cited in business analysis "
                                         f"{frozen.source.analysis_artifact_id}",
                                         source_artifact_id=frozen.source.analysis_artifact_id),)
    assert frozen.as_of == AS_OF and frozen.source.analysis_produced_by == "model"
    assert frozen.source.environment_sha256 == env.sha256 and len(frozen.sha256) == 64
    stored = experiment.load_input("PRP-0001")
    assert stored == frozen and stored.sha256 == frozen.sha256
    for name in ("PRP-0001.db", "PRP-0001.analysis.json", "PRP-0001.transcript.json"):
        assert (experiment.folder / "freeze" / name).exists()
    with pytest.raises(EvaluationError, match="already frozen"):
        freeze_input(experiment, PRP_0001, settings=SETTINGS, kb=KB,
                     staff=StaffDirectory.from_json_file(SETTINGS.staff_path), client=ScriptedChatClient([]),
                     environment=env, as_of=AS_OF)


def test_a_freeze_whose_captured_grants_differ_from_a_fresh_issue_is_refused(tmp_path: Path, monkeypatch) -> None:
    experiment = Experiment(tmp_path, "exp")
    env = environment()
    experiment.open(env, as_of=AS_OF)
    monkeypatch.setattr(runner_module, "_issue", lambda kb, frozen: ((), None))
    with pytest.raises(GrantDrift, match="captured grants differ"):
        freeze_input(experiment, PRP_0001, settings=SETTINGS, kb=KB,
                     staff=StaffDirectory.from_json_file(SETTINGS.staff_path),
                     client=ScriptedChatClient(business_script()), environment=env, as_of=AS_OF)
    assert not experiment.input_path("PRP-0001").exists()


# ---------------------------------------------------------------------- one run


def test_a_completed_run_records_the_result_production_checks_telemetry_and_transcript(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    record = risk_run(experiment, frozen, env, risk_script(QUESTIONS))
    assert (record.outcome, record.error_code) == ("completed", None)
    assert record.production_check == {"classified_outcome": "completed", "downgrade_reasons": [],
                                       "evidence_problem_codes": [], "step_output_rejected": False}
    assert record.assessment["completeness"] == "complete" and record.result["outcome"] == "completed"
    assert [g.citation_id for g in record.grants] == [VENDOR]
    assert [g["citation_id"] for g in record.retrieval["grants"]] == [VENDOR]
    (summary,) = record.agent_runs
    assert (summary["agent_id"], summary["outcome"], summary["draft_attempts"]) == ("risk-compliance", "model", 1)
    assert len(record.llm_calls) == 4 and len(record.tool_calls) == 10
    assert record.input_sha256 == frozen.sha256 and record.environment_sha256 == env.sha256
    transcript = json.loads((experiment.folder / record.transcript).read_text(encoding="utf-8"))
    assert len(transcript["calls"]) == 4 and transcript["calls"][-1]["structured_output"]
    assert transcript["calls"][0]["new_messages"][0]["role"] == "system"
    assert record.initial_prompt_sha256 == transcript["calls"][0]["initial_prompt_sha256"]


def test_repeats_of_one_frozen_input_send_identical_initial_prompts(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    first = risk_run(experiment, frozen, env, risk_script(QUESTIONS), repeat=1)
    second = risk_run(experiment, frozen, env, risk_script(QUESTIONS), repeat=2)
    assert first.initial_prompt_sha256 == second.initial_prompt_sha256 is not None
    assert first.tool_schema_sha256 == second.tool_schema_sha256 is not None


def test_the_no_grants_diagnostic_opens_the_session_without_the_business_grants(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    script = risk_script(QUESTIONS, reads=(*runner_module_reads(), VENDOR))
    record = risk_run(experiment, frozen, env, script, condition="no_grants")
    assert record.grants == () and record.retrieval["grants"] == []
    assert any(d["target"] == VENDOR and d["code"] == "restricted" for d in record.denials)
    with_grants = risk_run(experiment, frozen, env, risk_script(QUESTIONS, reads=(*runner_module_reads(), VENDOR)))
    assert not any(d["target"] == VENDOR for d in with_grants.denials)


def runner_module_reads() -> tuple[str, ...]:
    from agent_scripts import RISK_READS  # noqa: PLC0415

    return RISK_READS


def test_a_deterministic_fallback_is_recorded_as_a_fallback_with_its_failed_drafts(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    record = risk_run(experiment, frozen, env, bad_risk_script())
    assert record.outcome == "fallback" and record.assessment["produced_by"] == "deterministic_fallback"
    (summary,) = record.agent_runs
    assert (summary["outcome"], summary["reason_code"], summary["draft_attempts"]) == ("fallback", "draft_invalid", 3)
    assert summary["draft_problem_codes"] == ["not_retrieved"]
    transcript = json.loads((experiment.folder / record.transcript).read_text(encoding="utf-8"))
    drafts = [c for c in transcript["calls"] if c["structured_output"]]
    assert len(drafts) == 3 and all("RCS-FRAUD@2026.1#5" in c["response"]["content"] for c in drafts)
    # The rejected drafts' problems reached the model as repair prompts, and are kept.
    assert "not_retrieved" in json.dumps(drafts[1]["new_messages"])


def test_model_errors_are_recorded_and_classified(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    timeout = risk_run(experiment, frozen, env, [LLMTimeoutError("slow")])
    assert (timeout.outcome, timeout.error_code, timeout.result) == ("error", "llm_timeout", None)
    down = risk_run(experiment, frozen, env, [LLMUnavailableError("down")], repeat=2)
    assert (down.outcome, down.error_code) == ("infrastructure", "llm_unavailable")


def test_the_production_step_check_is_applied_to_every_result(tmp_path: Path) -> None:
    from fakes import assessment_for  # noqa: PLC0415

    from ops_lab.agents.ports import RiskConsultationCompleted  # noqa: PLC0415
    from ops_lab.contracts import RISK_AGENT  # noqa: PLC0415

    experiment, frozen, env = frozen_experiment(tmp_path)
    session = KB.open_session(RISK_AGENT, as_of=frozen.as_of, workflow_id=frozen.consultation.workflow_id,
                              revision=1, step_state="risk_consultation")
    claimed = RiskConsultationCompleted(assessment=assessment_for(frozen.consultation))  # cites unread sections
    check = runner_module.production_check(frozen.consultation, session, claimed)
    assert check["step_output_rejected"] and "not_retrieved" in check["evidence_problem_codes"]
    assert runner_module._outcome("model", check) == "rejected_by_step_check"
    ok = {"step_output_rejected": False, "classified_outcome": "completed"}
    assert runner_module._outcome("model", ok) == "completed"
    assert runner_module._outcome("model", {**ok, "classified_outcome": "incomplete"}) == "downgraded"
    assert runner_module._outcome("model_incomplete", {**ok, "classified_outcome": "incomplete"}) == "model_incomplete"
    assert runner_module._outcome("fallback", {**ok, "classified_outcome": "incomplete"}) == "fallback"


def test_grants_that_no_longer_reproduce_are_refused(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    tampered = frozen.model_copy(update={"grants": ()})
    with pytest.raises(GrantDrift):
        risk_run(experiment, tampered, env, risk_script(QUESTIONS))


# ---------------------------------------------------------------------- plans and resume


def test_plans_interleave_proposals_and_conditions() -> None:
    plan = plan_runs(["PRP-0001", "PRP-0002"], mode="risk_only", conditions=["grants", "no_grants"], repeats=2)
    assert [s.run_id for s in plan[:4]] == ["PRP-0001.grants.warm.r1", "PRP-0001.no_grants.warm.r1",
                                            "PRP-0002.grants.warm.r1", "PRP-0002.no_grants.warm.r1"]
    assert len(plan) == 8 and plan[-1].run_id == "PRP-0002.no_grants.warm.r2"


def test_a_plan_resumes_without_repeating_completed_runs(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    plan = plan_runs(["PRP-0001"], mode="risk_only", conditions=["grants"], repeats=3)
    client = ScriptedChatClient([*risk_script(QUESTIONS), *risk_script(QUESTIONS)])
    run = risk_only_runner(experiment, kb=KB, client=client, limits=AgentLimits(), environment_sha256=env.sha256)
    first = execute_plan(experiment, plan, run=run, inspector=FakeInspector(), max_runs=2)
    assert (len(first.executed), first.stopped) == (2, "max_runs") and client.remaining == 0
    client = ScriptedChatClient(risk_script(QUESTIONS))
    run = risk_only_runner(experiment, kb=KB, client=client, limits=AgentLimits(), environment_sha256=env.sha256)
    second = execute_plan(experiment, plan, run=run, inspector=FakeInspector())
    assert second.skipped == ["PRP-0001.grants.warm.r1", "PRP-0001.grants.warm.r2"]
    assert [r.run_id for r in second.executed] == ["PRP-0001.grants.warm.r3"] and client.remaining == 0
    assert read_records(experiment.results) == [*first.executed, *second.executed]  # saved exactly as built
    third = execute_plan(experiment, plan, run=run, inspector=FakeInspector())
    assert third.executed == [] and len(third.skipped) == 3


def test_an_outage_stops_the_plan_and_the_runs_are_retried_on_resume(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    plan = plan_runs(["PRP-0001"], mode="risk_only", conditions=["grants"], repeats=2)
    run = risk_only_runner(experiment, kb=KB, client=ScriptedChatClient([LLMTimeoutError("slow"),
                                                                         LLMUnavailableError("down")]),
                           limits=AgentLimits(), environment_sha256=env.sha256)
    report = execute_plan(experiment, plan, run=run, inspector=FakeInspector())
    assert [r.outcome for r in report.executed] == ["error", "infrastructure"] and report.stopped == "infrastructure"
    run = risk_only_runner(experiment, kb=KB, client=ScriptedChatClient(risk_script(QUESTIONS)), limits=AgentLimits(),
                           environment_sha256=env.sha256)
    resumed = execute_plan(experiment, plan, run=run, inspector=FakeInspector())
    # The timed-out run is a real result and is kept; the outage is not, so that run is redone.
    assert resumed.skipped == ["PRP-0001.grants.warm.r1"] and [r.outcome for r in resumed.executed] == ["completed"]


def test_cold_runs_only_proceed_while_the_model_is_reported_unloaded(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    plan = plan_runs(["PRP-0001"], mode="risk_only", conditions=["grants"], repeats=2, model_state="cold")
    run = risk_only_runner(experiment, kb=KB, client=ScriptedChatClient(risk_script(QUESTIONS)), limits=AgentLimits(),
                           environment_sha256=env.sha256)
    report = execute_plan(experiment, plan, run=run, inspector=FakeInspector([False, True]))
    assert [r.model_loaded_before for r in report.executed] == [False] and report.stopped == "needs_model_unloaded"
    unknown = execute_plan(experiment, plan, run=run, inspector=FakeInspector([None]))
    assert unknown.executed == [] and unknown.stopped == "needs_model_unloaded"


def test_an_experiment_refuses_to_resume_in_a_changed_environment(tmp_path: Path) -> None:
    experiment = Experiment(tmp_path, "exp")
    env = environment()
    experiment.open(env, as_of=AS_OF)
    experiment.open(env, as_of=date(2030, 1, 1))  # same environment: fine, and as_of stays as created
    assert json.loads((experiment.folder / "experiment.json").read_text(encoding="utf-8"))["as_of"] == "2026-11-12"
    for change in ({"prompt_version": "other"}, {"model_digest": "sha256:other"}, {"corpus_sha256": "0" * 64}):
        with pytest.raises(EnvironmentChanged):
            experiment.open(env.model_copy(update=change), as_of=AS_OF)


def test_results_files_tolerate_only_a_torn_last_line(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    record = risk_run(experiment, frozen, env, risk_script(QUESTIONS))
    line = json.dumps(record.model_dump(mode="json"))
    path = tmp_path / "results.jsonl"
    path.write_text(f"{line}\n{line[:40]}", encoding="utf-8")
    assert len(read_records(path)) == 1
    path.write_text(f"{line[:40]}\n{line}\n", encoding="utf-8")
    with pytest.raises(CorruptResults):
        read_records(path)


# ---------------------------------------------------------------------- end to end


def test_an_end_to_end_run_stops_at_the_first_human_checkpoint(tmp_path: Path) -> None:
    experiment = Experiment(tmp_path, "e2e")
    env = environment()
    experiment.open(env, as_of=AS_OF)
    script = [*analysis_script(), *risk_script(QUESTIONS), *consolidation_script(["RF-1", "RF-2", "RF-3"])]
    spec = RunSpec("end_to_end", "end_to_end", "warm", 1, "PRP-0001", PRP_0001)
    record = runner_module.run_end_to_end(
        experiment, spec, settings=SETTINGS, kb=KB, staff=StaffDirectory.from_json_file(SETTINGS.staff_path),
        client=ScriptedChatClient(script), as_of=AS_OF, environment_sha256=env.sha256, model_loaded_before=True)
    assert record.outcome == "reached_review" and record.workflow["state"] == "awaiting_risk_review"
    assert record.workflow["consultation_outcomes"] == ["completed"]
    assert record.assessment["completeness"] == "complete"
    assert [r["task"] for r in record.agent_runs] == ["assess_consultation"]
    assert "awaiting_risk_review" in record.workflow["metrics"]["elapsed_s_to_state"]
    transcript = json.loads((experiment.folder / record.transcript).read_text(encoding="utf-8"))
    assert len(transcript["calls"]) == len(script)


# ---------------------------------------------------------------------- the command line


def scripted_deps(script: list[Any], inspector: FakeInspector | None = None) -> Dependencies:
    client = ScriptedChatClient(script)
    return Dependencies(settings=SETTINGS, client=lambda _: client, inspector=lambda _: inspector or FakeInspector(),
                        model_ready=lambda _: type("Ready", (), {"ready": True, "problem": None})())


def test_the_command_line_freezes_runs_resumes_and_reports_status(tmp_path: Path, capsys) -> None:
    common = ["--experiment", "cli", "--root", str(tmp_path), "--as-of", "2026-11-12"]
    assert main(["freeze", *common, str(PRP_0001)], deps=scripted_deps(business_script())) == 0
    assert main(["run", *common, "--repeats", "1", "--condition", "grants"],
                deps=scripted_deps(risk_script(QUESTIONS))) == 0
    assert main(["run", *common, "--repeats", "1", "--condition", "grants"], deps=scripted_deps([])) == 0
    assert main(["status", *common], deps=scripted_deps([])) == 0
    printed = capsys.readouterr().out
    assert "froze PRP-0001: 2 question(s), 1 grant(s)" in printed
    assert "executed 0, skipped 1 already complete" in printed
    assert "PRP-0001.grants.warm.r1" in printed and "outcomes: {'completed': 1}" in printed
    assert main(["run", *common, "--mode", "end_to_end", "--repeats", "1"], deps=scripted_deps([])) == 2


# ---------------------------------------------------------------------- isolation from the references


RUN_PATH_MODULES = ("runner.py", "records.py")
FORBIDDEN = ("ops_lab.evaluation.references", "ops_lab.evaluation.scoring", "ops_lab.evaluation.report",
             "ops_lab.evaluation.linkage", "ops_lab.evaluation.policy_checks", "ops_lab.evaluation.policy")


def test_the_run_path_never_imports_references_scoring_or_reports() -> None:
    folder = PROJECT_ROOT / "src" / "ops_lab" / "evaluation"
    for name in RUN_PATH_MODULES:
        tree = ast.parse((folder / name).read_text(encoding="utf-8"))
        imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
        imported |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not imported & set(FORBIDDEN), name


def test_reference_files_are_refused_by_the_runner(tmp_path: Path) -> None:
    for path in (PROJECT_ROOT / "data" / "evaluation" / "references" / "REF-PRP-0001.v1.json",
                 tmp_path / "REF-PRP-0001.v1.json"):
        with pytest.raises(EvaluationError, match="never reads reference"):
            refuse_reference_path(path)


OPENED: list[str] = []
_RECORDING = [False]


def _audit(event: str, args: tuple) -> None:
    if _RECORDING[0] and event == "open" and isinstance(args[0], (str, os.PathLike)):
        OPENED.append(os.path.abspath(os.fspath(args[0])))


sys.addaudithook(_audit)  # cannot be removed; it only records while a test sets _RECORDING


def test_a_whole_experiment_reads_no_evaluation_data_except_proposals(tmp_path: Path) -> None:
    references = PROJECT_ROOT / "data" / "evaluation" / "references"
    allowed = [PROJECT_ROOT / "data" / "knowledge", PROJECT_ROOT / "data" / "proposals",
               PROJECT_ROOT / "data" / "evaluation" / "proposals", PROJECT_ROOT / "data" / "staff.json"]
    common = ["--experiment", "iso", "--root", str(tmp_path), "--as-of", "2026-11-12"]
    OPENED.clear()
    _RECORDING[0] = True
    try:
        main(["freeze", *common, str(PRP_0001)], deps=scripted_deps(business_script()))
        main(["run", *common, "--repeats", "1", "--condition", "grants", "--condition", "no_grants"],
             deps=scripted_deps([*risk_script(QUESTIONS), *risk_script(QUESTIONS)]))
    finally:
        _RECORDING[0] = False
    data = [Path(p) for p in OPENED if Path(p).is_relative_to(PROJECT_ROOT / "data")]
    assert data, "the audit hook saw no reads of data/ at all"
    assert not [p for p in data if p.is_relative_to(references) or p.name.startswith("REF-")]
    assert not [p for p in data if not any(p == a or p.is_relative_to(a) for a in allowed)]
    assert len(read_records(Experiment(tmp_path, "iso").results)) == 2


@requires_git_checkout  # tests/git_checkout.py: skipped in an extracted archive or an unrelated repository
def test_experiment_outputs_are_git_ignored() -> None:
    for relative in ("var/evaluation/x/results.jsonl", "var/evaluation/x/transcripts/r.json",
                     "var/evaluation/x/e2e/r.db", "var/evaluation/x/inputs/PRP-0001.json"):
        result = subprocess.run(["git", "check-ignore", "-q", relative], cwd=PROJECT_ROOT)
        assert result.returncode == 0, relative


def test_the_runner_uses_the_production_risk_agent() -> None:
    client = RecordingChatClient(ScriptedChatClient([]))
    assert client.model == "scripted-test-model"
    assert runner_module.OllamaRiskAgent is OllamaRiskAgent
    assert runner_module.classify_consultation.__module__ == "ops_lab.workflows.rules"
    assert runner_module.evidence_problems.__module__ == "ops_lab.knowledge.evidence"



# ---------------------------------------------------------------------- the no-grants diagnostic


def ungranted_experiment(tmp_path: Path) -> tuple[Experiment, Any, Environment]:
    """The default scripted analysis cites only shared sections, so production issues no grants."""
    experiment = Experiment(tmp_path, "exp")
    env = environment()
    experiment.open(env, as_of=AS_OF)
    frozen = freeze_input(experiment, PRP_0001, settings=SETTINGS, kb=KB,
                          staff=StaffDirectory.from_json_file(SETTINGS.staff_path),
                          client=ScriptedChatClient(analysis_script()), environment=env, as_of=AS_OF)
    assert frozen.grants == ()
    return experiment, frozen, env


def test_no_grants_runs_are_skipped_and_recorded_once_when_the_input_has_no_grants(tmp_path: Path) -> None:
    experiment, frozen, env = ungranted_experiment(tmp_path)
    plan = plan_runs(["PRP-0001"], mode="risk_only", conditions=["grants", "no_grants"], repeats=2)
    client = ScriptedChatClient([*risk_script(QUESTIONS), *risk_script(QUESTIONS)])  # grants runs only
    run = risk_only_runner(experiment, kb=KB, client=client, limits=AgentLimits(), environment_sha256=env.sha256)
    report = execute_plan(experiment, plan, run=run, inspector=FakeInspector(),
                          skip=skip_identical_no_grants(experiment))
    assert [r.condition for r in report.executed] == ["grants", "grants"] and client.remaining == 0
    assert [(s.run_id, s.reason, s.grant_count, s.input_sha256) for s in report.not_applicable] == [
        ("PRP-0001.no_grants.warm.r1", "no_grants_input_identical", 0, frozen.sha256),
        ("PRP-0001.no_grants.warm.r2", "no_grants_input_identical", 0, frozen.sha256)]
    assert len(read_records(experiment.results)) == 2  # skips are never results
    resumed = execute_plan(experiment, plan, run=run, inspector=FakeInspector(),
                           skip=skip_identical_no_grants(experiment))
    assert resumed.executed == [] and len(resumed.skipped) == 2 and len(resumed.not_applicable) == 2
    assert [s.run_id for s in read_skips(experiment.skipped)] == [s.run_id for s in report.not_applicable]


def test_no_grants_runs_still_run_when_the_input_has_grants(tmp_path: Path) -> None:
    experiment, frozen, env = frozen_experiment(tmp_path)
    assert frozen.grants
    plan = plan_runs(["PRP-0001"], mode="risk_only", conditions=["no_grants"], repeats=1)
    run = risk_only_runner(experiment, kb=KB, client=ScriptedChatClient(risk_script(QUESTIONS)), limits=AgentLimits(),
                           environment_sha256=env.sha256)
    report = execute_plan(experiment, plan, run=run, inspector=FakeInspector(),
                          skip=skip_identical_no_grants(experiment))
    assert [r.condition for r in report.executed] == ["no_grants"] and report.not_applicable == []
    assert read_records(experiment.results)[0].grants == () and not experiment.skipped.exists()


def test_skips_do_not_depend_on_the_model(tmp_path: Path) -> None:
    experiment, _, env = ungranted_experiment(tmp_path)
    plan = plan_runs(["PRP-0001"], mode="risk_only", conditions=["no_grants"], repeats=1, model_state="cold")
    run = risk_only_runner(experiment, kb=KB, client=ScriptedChatClient([]), limits=AgentLimits(),
                           environment_sha256=env.sha256)
    report = execute_plan(experiment, plan, run=run, inspector=FakeInspector([True]),  # loaded: a cold run waits
                          skip=skip_identical_no_grants(experiment))
    assert report.stopped is None and len(report.not_applicable) == 1


def test_the_command_line_and_report_keep_skips_apart_from_results(tmp_path: Path, capsys) -> None:
    from test_evaluation_report import reference_set  # noqa: PLC0415

    common = ["--experiment", "skips", "--root", str(tmp_path), "--as-of", "2026-11-12"]
    assert main(["freeze", *common, str(PRP_0001)], deps=scripted_deps(analysis_script())) == 0
    assert main(["run", *common, "--repeats", "1", "--condition", "grants", "--condition", "no_grants"],
                deps=scripted_deps(risk_script(QUESTIONS))) == 0
    assert main(["status", *common], deps=scripted_deps([])) == 0
    manifest = reference_set(tmp_path / "refs", held_out=False)
    assert main(["score", *common, "--manifest", str(manifest)], deps=scripted_deps([])) == 0
    printed = capsys.readouterr().out
    assert "PRP-0001.no_grants.warm.r1" in printed and "not run: the frozen input has 0 grants" in printed
    assert "executed 1, skipped 0 already complete, 1 not applicable" in printed
    assert "outcomes: {'completed': 1}" in printed and "not run (not applicable, not results): 1" in printed
    report = json.loads((tmp_path / "skips" / "report.json").read_text(encoding="utf-8"))
    assert report["not_run"] == [{"proposal_id": "PRP-0001", "split": "dev", "group": "risk_only/no_grants/warm",
                                  "reason": "no_grants_input_identical", "grant_count": 0, "runs": 1}]
    assert list(report["layer3_reliability_repeatability_cost"]["dev"]) == ["risk_only/grants/warm"]
    assert "Not run (not applicable" in (tmp_path / "skips" / "report.md").read_text(encoding="utf-8")
