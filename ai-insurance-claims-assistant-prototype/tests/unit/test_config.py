"""Settings are read from CLAIMS_* environment variables with safe defaults."""

from __future__ import annotations

from pathlib import Path

import pytest

from claims_assistant.config import PROJECT_ROOT, ConfigError, Settings


def test_defaults_need_no_environment_variables() -> None:
    settings = Settings.from_env({})

    assert settings.ollama_host == "http://localhost:11434"
    assert settings.ollama_model == "qwen3:8b"
    assert settings.ollama_timeout_seconds == 120
    assert settings.log_level == "WARNING"
    assert settings.claims_data_path == PROJECT_ROOT / "data" / "claims" / "claims.json"
    assert settings.claims_data_path.is_file()


def test_environment_variables_override_defaults(tmp_path: Path) -> None:
    data_file = tmp_path / "claims.json"
    settings = Settings.from_env({
        "CLAIMS_OLLAMA_HOST": "http://127.0.0.1:11500/",
        "CLAIMS_OLLAMA_MODEL": "qwen3:4b",
        "CLAIMS_OLLAMA_TIMEOUT_SECONDS": "30",
        "CLAIMS_DATA_PATH": str(data_file),
        "CLAIMS_LOG_LEVEL": "debug",
    })

    assert settings.ollama_host == "http://127.0.0.1:11500"  # trailing slash removed
    assert settings.ollama_model == "qwen3:4b"
    assert settings.ollama_timeout_seconds == 30.0
    assert settings.claims_data_path == data_file
    assert settings.log_level == "DEBUG"


def test_blank_values_fall_back_to_defaults() -> None:
    settings = Settings.from_env({"CLAIMS_OLLAMA_MODEL": "   ", "CLAIMS_LOG_LEVEL": ""})

    assert settings.ollama_model == "qwen3:8b"
    assert settings.log_level == "WARNING"


def test_relative_data_path_is_resolved_against_the_project_root() -> None:
    settings = Settings.from_env({"CLAIMS_DATA_PATH": "data/other.json"})

    assert settings.claims_data_path == PROJECT_ROOT / "data" / "other.json"


def test_unprefixed_ollama_host_is_ignored() -> None:
    # OLLAMA_HOST belongs to the Ollama server (its bind address); the app
    # must not pick it up by accident.
    settings = Settings.from_env({"OLLAMA_HOST": "0.0.0.0:11434"})

    assert settings.ollama_host == "http://localhost:11434"


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("CLAIMS_OLLAMA_TIMEOUT_SECONDS", "abc"),
        ("CLAIMS_OLLAMA_TIMEOUT_SECONDS", "0"),
        ("CLAIMS_OLLAMA_TIMEOUT_SECONDS", "-5"),
        ("CLAIMS_OLLAMA_HOST", "localhost:11434"),
        ("CLAIMS_LOG_LEVEL", "LOUD"),
    ],
)
def test_invalid_values_raise_config_error_naming_the_variable(variable: str, value: str) -> None:
    with pytest.raises(ConfigError, match=variable):
        Settings.from_env({variable: value})
