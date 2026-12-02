"""Application settings read from ``OPSLAB_*`` environment variables.

Every setting has a safe default, so a fresh clone runs without a ``.env`` file.

``OLLAMA_HOST`` is never read: the Ollama server uses it as its bind address, which is not a
usable client URL. The lab uses ``OPSLAB_OLLAMA_HOST``.

Inference is local only. The host must be http(s), and nothing here can point at a paid or
cloud API (there are no API keys).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# src/ops_lab/config.py -> parents[2] is the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

ENV_VARS: dict[str, str] = {
    "db_path": "OPSLAB_DB_PATH",
    "staff_path": "OPSLAB_STAFF_PATH",
    "knowledge_dir": "OPSLAB_KNOWLEDGE_DIR",
    "max_step_attempts": "OPSLAB_MAX_STEP_ATTEMPTS",
    "log_level": "OPSLAB_LOG_LEVEL",
    "ollama_host": "OPSLAB_OLLAMA_HOST",
    "ollama_model": "OPSLAB_OLLAMA_MODEL",
    "ollama_timeout_seconds": "OPSLAB_OLLAMA_TIMEOUT_SECONDS",
    "ollama_temperature": "OPSLAB_OLLAMA_TEMPERATURE",
    "ollama_seed": "OPSLAB_OLLAMA_SEED",
    "ollama_num_ctx": "OPSLAB_OLLAMA_NUM_CTX",
    "ollama_think": "OPSLAB_OLLAMA_THINK",
    "agent_max_rounds": "OPSLAB_AGENT_MAX_ROUNDS",
    "agent_max_tool_calls": "OPSLAB_AGENT_MAX_TOOL_CALLS",
    "agent_time_budget_seconds": "OPSLAB_AGENT_TIME_BUDGET_SECONDS",
    "agent_draft_attempts": "OPSLAB_AGENT_DRAFT_ATTEMPTS",
    "tool_result_max_chars": "OPSLAB_TOOL_RESULT_MAX_CHARS",
}

_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class ConfigError(ValueError):
    """An environment variable holds an unusable value."""


class Settings(BaseModel):
    """Validated, immutable settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    db_path: Path = PROJECT_ROOT / "var" / "opslab.db"
    staff_path: Path = PROJECT_ROOT / "data" / "staff.json"
    knowledge_dir: Path = PROJECT_ROOT / "data" / "knowledge"
    # How many times the runner tries an automated step (agent work) before handing the
    # workflow to a human. Crashed attempts count too.
    max_step_attempts: int = Field(default=3, ge=1, le=10)
    log_level: str = "WARNING"

    # Local inference (M3). One model serves every agent; the runner calls it sequentially.
    ollama_host: str = "http://localhost:11434"
    ollama_model: str = Field(default="qwen3:8b", min_length=1)
    ollama_timeout_seconds: float = Field(default=180.0, gt=0, le=1800)
    # Temperature 0 plus a fixed seed makes runs as repeatable as Ollama allows.
    ollama_temperature: float = Field(default=0.0, ge=0, le=2)
    ollama_seed: int = 42
    # Enough for instructions, the proposal and about ten capped tool results. Kept well
    # below qwen3:8b's 40k maximum, because context size drives memory use and latency.
    ollama_num_ctx: int = Field(default=12288, ge=2048, le=40960)
    # qwen3 "thinking" mode is slower, and the reasoning trace is not needed or stored.
    ollama_think: bool = False

    # Bounds on one agent step (M3).
    agent_max_rounds: int = Field(default=8, ge=1, le=20)  # model turns in the tool phase
    agent_max_tool_calls: int = Field(default=12, ge=1, le=40)
    agent_time_budget_seconds: float = Field(default=480.0, gt=0, le=3600)
    agent_draft_attempts: int = Field(default=3, ge=1, le=4)  # first draft plus repairs
    tool_result_max_chars: int = Field(default=6000, ge=500, le=20000)

    @field_validator("ollama_host")
    @classmethod
    def _host(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("must be a URL starting with http:// or https://")
        return value

    @field_validator("db_path", "staff_path", "knowledge_dir")
    @classmethod
    def _anchor(cls, value: Path) -> Path:
        # Relative paths are anchored to the repository root, not the current directory.
        return value if value.is_absolute() else PROJECT_ROOT / value

    @field_validator("log_level")
    @classmethod
    def _level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in _LOG_LEVELS:
            raise ValueError(f"must be one of {', '.join(_LOG_LEVELS)}")
        return level

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        source = os.environ if environ is None else environ
        values = {name: source[var].strip() for name, var in ENV_VARS.items() if source.get(var, "").strip()}
        try:
            return cls(**values)
        except ValidationError as exc:
            problems = []
            for error in exc.errors():
                name = str(error["loc"][0]) if error["loc"] else "?"
                problems.append(f"{ENV_VARS.get(name, name)}: {error['msg']}")
            raise ConfigError("; ".join(problems)) from exc
