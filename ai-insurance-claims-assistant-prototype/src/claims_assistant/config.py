"""Application settings read from environment variables.

Every setting has a safe, non-secret default so the project runs straight
after a fresh clone. Variables use a ``CLAIMS_`` prefix on purpose: the
Ollama server itself reads ``OLLAMA_HOST`` as the address it *binds* to
(for example ``0.0.0.0``), which is not a usable client URL. A separate
name keeps the two from interfering.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

# src/claims_assistant/config.py -> parents[2] is the repository root.
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Settings field name -> environment variable that sets it.
ENV_VARS: dict[str, str] = {
    "ollama_host": "CLAIMS_OLLAMA_HOST",
    "ollama_model": "CLAIMS_OLLAMA_MODEL",
    "ollama_timeout_seconds": "CLAIMS_OLLAMA_TIMEOUT_SECONDS",
    "ollama_temperature": "CLAIMS_OLLAMA_TEMPERATURE",
    "ollama_seed": "CLAIMS_OLLAMA_SEED",
    "ollama_num_ctx": "CLAIMS_OLLAMA_NUM_CTX",
    "ollama_think": "CLAIMS_OLLAMA_THINK",
    "max_tool_calls": "CLAIMS_MAX_TOOL_CALLS",
    "claims_data_path": "CLAIMS_DATA_PATH",
    "policies_dir": "CLAIMS_POLICIES_DIR",
    "audit_dir": "CLAIMS_AUDIT_DIR",
    "log_level": "CLAIMS_LOG_LEVEL",
}

_LOG_LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")


class ConfigError(ValueError):
    """An environment variable holds an unusable value."""


class Settings(BaseModel):
    """Validated, immutable application settings."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    ollama_host: str = "http://localhost:11434"
    ollama_model: str = Field(default="qwen3:8b", min_length=1)
    ollama_timeout_seconds: float = Field(default=120.0, gt=0, le=3600)
    # Temperature 0 plus a fixed seed makes runs as repeatable as Ollama allows.
    ollama_temperature: float = Field(default=0.0, ge=0, le=2)
    ollama_seed: int = 42
    # Ollama's default context window is small; tool results need more room.
    ollama_num_ctx: int = Field(default=16384, ge=2048, le=131072)
    # qwen3 "thinking" mode is slower and not needed for tool calling.
    ollama_think: bool = False
    max_tool_calls: int = Field(default=8, ge=1, le=20)
    claims_data_path: Path = PROJECT_ROOT / "data" / "claims" / "claims.json"
    policies_dir: Path = PROJECT_ROOT / "data" / "policies"
    audit_dir: Path = PROJECT_ROOT / "audit_logs"
    log_level: str = "WARNING"

    @field_validator("ollama_host")
    @classmethod
    def _check_host(cls, value: str) -> str:
        value = value.strip().rstrip("/")
        if not value.startswith(("http://", "https://")):
            raise ValueError("must be a URL starting with http:// or https://")
        return value

    @field_validator("claims_data_path", "policies_dir", "audit_dir")
    @classmethod
    def _resolve_data_path(cls, value: Path) -> Path:
        # Anchor relative paths to the repository root, not the current
        # directory, so the CLI behaves the same wherever it is launched.
        return value if value.is_absolute() else PROJECT_ROOT / value

    @field_validator("log_level")
    @classmethod
    def _check_log_level(cls, value: str) -> str:
        level = value.strip().upper()
        if level not in _LOG_LEVELS:
            raise ValueError(f"must be one of {', '.join(_LOG_LEVELS)}")
        return level

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """Build settings from environment variables (``os.environ`` by default).

        Unset or blank variables fall back to the defaults above. Passing an
        explicit mapping keeps tests independent of the real environment.
        """
        source = os.environ if environ is None else environ
        values = {
            field: source[var].strip()
            for field, var in ENV_VARS.items()
            if source.get(var, "").strip()
        }
        try:
            return cls(**values)
        except ValidationError as exc:
            # Report problems by environment variable name, which is what the
            # user actually typed, rather than by internal field name.
            problems = []
            for error in exc.errors():
                field = str(error["loc"][0]) if error["loc"] else "?"
                problems.append(f"{ENV_VARS.get(field, field)}: {error['msg']}")
            raise ConfigError("; ".join(problems)) from exc
