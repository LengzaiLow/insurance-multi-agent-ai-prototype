"""What an experiment stores: frozen inputs, the environment, and one record per run.

Everything here is written under ``var/evaluation/<experiment>/`` (git-ignored):

* ``inputs/<PRP>.json``: a ``FrozenInput``, the exact consultation the production workflow
  sent to the Risk Agent, with the Business knowledge grants it issued and their provenance;
* ``experiment.json``: the ``Environment`` the experiment started in. A run refuses to resume
  in a different environment, so one experiment never mixes code, prompt, corpus or model
  versions;
* ``results.jsonl``: append-only ``RunRecord`` lines, one per finished run;
* ``skipped.jsonl``: ``SkippedRun`` lines, one per planned run that was not applicable (a
  no_grants diagnostic whose frozen input has no grants, so its input equals the grants run).
  Skips are never results: they do not enter outcome rates;
* ``transcripts/<run_id>.json``: every model request delta and response for the run.

Reference assessments are never part of any of these: scoring happens afterwards, in a
separate step, on the saved records.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from ops_lab.agents.ports import ConsultationInput
from ops_lab.canonical import canonical_json, content_sha256
from ops_lab.contracts.base import ArtifactId, CitationId, Sha256Hex

RECORD_SCHEMA = "1"
# Paths whose state changes what the Risk Agent receives or how it behaves. Reference
# assessments are deliberately not among them: the runner never looks at them.
EVALUATED_PATHS = ("src", "data/knowledge", "data/proposals", "data/evaluation/proposals", "data/staff.json",
                   "pyproject.toml")

Mode = Literal["risk_only", "end_to_end"]
Condition = Literal["grants", "no_grants", "end_to_end"]
ModelState = Literal["warm", "cold"]
Outcome = Literal["completed", "downgraded", "rejected_by_step_check", "model_incomplete", "fallback", "error",
                  "crash", "infrastructure", "reached_review", "workflow_failed"]


class _Data(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FrozenGrant(_Data):
    citation_id: CitationId
    reason: str
    source_artifact_id: ArtifactId | None = None


class GrantRefusalRecord(_Data):
    citation_id: str
    code: str
    detail: str


class FreezeSource(_Data):
    """Where a frozen input came from: one real run of the production workflow."""

    method: Literal["production_workflow"] = "production_workflow"
    scratch_db: str  # relative to the experiment folder
    workflow_id: str
    analysis_artifact_id: ArtifactId
    analysis_sha256: Sha256Hex
    analysis_produced_by: str  # model | deterministic_fallback
    environment_sha256: Sha256Hex
    frozen_at: str


class FrozenInput(_Data):
    schema_version: Literal["1"] = "1"
    proposal_id: str
    proposal_path: str
    proposal_sha256: Sha256Hex
    as_of: date
    consultation: ConsultationInput  # built by the production step: Q-1 plus the Business Agent's questions
    analysis_citations: tuple[CitationId, ...]  # the input to KnowledgeBase.issue_grants
    grant_reason: str
    grant_source_artifact_id: ArtifactId
    grants: tuple[FrozenGrant, ...]  # what production issued to the Risk Agent
    grant_refusals: tuple[GrantRefusalRecord, ...] = ()
    source: FreezeSource

    @property
    def sha256(self) -> str:
        return content_sha256(self.model_dump(mode="json"))


class Environment(_Data):
    """Everything that could change a run's behaviour, captured before an experiment starts."""

    git_sha: str
    git_dirty_paths: tuple[str, ...]
    clean: bool  # no uncommitted change under EVALUATED_PATHS: only clean experiments can be a baseline
    prompt_version: str
    risk_system_prompt_sha256: Sha256Hex
    corpus_sha256: Sha256Hex
    model: str
    model_digest: str | None
    ollama_version: str | None
    settings: dict[str, Any]
    runner_sha256: Sha256Hex  # the evaluation runner's own source
    python: str
    platform: str

    @property
    def sha256(self) -> str:
        return content_sha256(self.model_dump(mode="json"))

    def comparable(self) -> dict[str, Any]:
        """The fields that must not change while an experiment is resumed."""
        data = self.model_dump(mode="json")
        data.pop("platform")
        data.pop("python")
        return data


class RunRecord(_Data):
    schema_version: Literal["1"] = "1"
    experiment: str
    run_id: str
    mode: Mode
    condition: Condition
    model_state: ModelState
    repeat: int
    proposal_id: str
    input_sha256: Sha256Hex | None  # frozen input (risk_only) or proposal file (end_to_end)
    environment_sha256: Sha256Hex
    started_at: str
    finished_at: str
    wall_ms: float
    model_loaded_before: bool | None  # observed through Ollama, never changed by the runner
    outcome: Outcome
    error_code: str | None = None
    grants: tuple[FrozenGrant, ...] = ()
    result: dict[str, Any] | None = None  # the agent's RiskConsultation* result, as returned
    assessment: dict[str, Any] | None = None  # the (partial) assessment inside it, if any
    production_check: dict[str, Any] = {}
    agent_runs: tuple[dict[str, Any], ...] = ()  # AgentRunSummary data (metadata only)
    llm_calls: tuple[dict[str, Any], ...] = ()
    tool_calls: tuple[dict[str, Any], ...] = ()
    denials: tuple[dict[str, Any], ...] = ()
    retrieval: dict[str, Any] | None = None
    initial_prompt_sha256: Sha256Hex | None = None  # identical across repeats of the same frozen input
    tool_schema_sha256: Sha256Hex | None = None
    transcript: str | None = None  # relative to the experiment folder
    workflow: dict[str, Any] | None = None  # end_to_end only: final state, metrics, step attempts


class SkippedRun(_Data):
    """A planned run that was not run because it could not differ from another condition."""

    schema_version: Literal["1"] = "1"
    experiment: str
    run_id: str
    mode: Mode
    condition: Condition
    model_state: ModelState
    repeat: int
    proposal_id: str
    input_sha256: Sha256Hex
    reason: Literal["no_grants_input_identical"]
    grant_count: int
    recorded_at: str


# ---------------------------------------------------------------------- environment capture


def git_state(root: Path) -> tuple[str, tuple[str, ...]]:
    """(HEAD SHA, dirty paths under EVALUATED_PATHS). ``("unknown", ())`` outside a git checkout."""
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
                             check=True).stdout.strip()
        status = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all", "--", *EVALUATED_PATHS],
                                cwd=root, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return "unknown", ()
    return sha, tuple(sorted(line[3:].strip() for line in status.splitlines() if line.strip()))


def runner_sha256() -> str:
    here = Path(__file__).resolve().parent
    return content_sha256({name: (here / name).read_text(encoding="utf-8")
                           for name in ("records.py", "runner.py") if (here / name).exists()})


def capture_environment(*, root: Path, settings: Any, corpus_sha256: str, model_digest: str | None,
                        ollama_version: str | None) -> Environment:
    from ops_lab.agents.prompts import PROMPT_VERSION, RISK_SYSTEM  # noqa: PLC0415 - read at capture time

    sha, dirty = git_state(root)
    keys = ("ollama_model", "ollama_temperature", "ollama_seed", "ollama_num_ctx", "ollama_think",
            "ollama_timeout_seconds", "agent_max_rounds", "agent_max_tool_calls", "agent_time_budget_seconds",
            "agent_draft_attempts", "tool_result_max_chars", "max_step_attempts")
    return Environment(
        git_sha=sha, git_dirty_paths=dirty, clean=sha != "unknown" and not dirty, prompt_version=PROMPT_VERSION,
        risk_system_prompt_sha256=content_sha256(RISK_SYSTEM), corpus_sha256=corpus_sha256,
        model=settings.ollama_model, model_digest=model_digest, ollama_version=ollama_version,
        settings={k: getattr(settings, k) for k in keys}, runner_sha256=runner_sha256(),
        python=sys.version.split()[0], platform=platform.platform(),
    )


# ---------------------------------------------------------------------- files


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path: Path, data: Any) -> None:
    """Write via a temporary file and an atomic rename, so a crash never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=1, sort_keys=True, default=str), encoding="utf-8")
    os.replace(temporary, path)


def append_record(path: Path, record: RunRecord) -> None:
    """One line per finished run, flushed to disk before the next run starts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(canonical_json(record.model_dump(mode="json")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def append_skip(path: Path, skip: SkippedRun) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(canonical_json(skip.model_dump(mode="json")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def read_skips(path: Path) -> list[SkippedRun]:
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    skips = []
    for number, line in enumerate(lines, start=1):
        try:
            skips.append(SkippedRun.model_validate_json(line))
        except ValueError as exc:
            if number == len(lines) and not path.read_text(encoding="utf-8").endswith("\n"):
                break
            raise CorruptResults(f"{path.name} line {number} is not a valid skip record") from exc
    return skips


class CorruptResults(ValueError):
    """A results line other than the last one cannot be read: never silently skipped."""


def read_records(path: Path) -> list[RunRecord]:
    """Every record. Only a torn *last* line (the process died mid-write) is ignored."""
    if not path.exists():
        return []
    lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    records = []
    for number, line in enumerate(lines, start=1):
        try:
            records.append(RunRecord.model_validate_json(line))
        except ValueError as exc:
            if number == len(lines) and not path.read_text(encoding="utf-8").endswith("\n"):
                break
            raise CorruptResults(f"{path.name} line {number} is not a valid run record") from exc
    return records
