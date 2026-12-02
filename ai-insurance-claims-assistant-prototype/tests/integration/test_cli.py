"""The command-line interface, run against the real sample dataset."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from claims_assistant.cli import (
    DISCLAIMER,
    EXIT_CLAIM_ERROR,
    EXIT_DATA_ERROR,
    EXIT_OK,
    EXIT_USAGE_ERROR,
    run,
)
from claims_assistant.config import Settings

pytestmark = pytest.mark.integration


@pytest.fixture
def settings(sample_claims_path: Path) -> Settings:
    return Settings(claims_data_path=sample_claims_path)


def test_list_shows_every_claim_with_a_disclaimer(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["list", "--as-of", "2026-11-11"], settings) == EXIT_OK

    out = capsys.readouterr().out
    for number in range(1001, 1017):
        assert f"CLM-{number}" in out
    assert DISCLAIMER in out


def test_validate_json_output_is_machine_readable(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["validate", "clm-1002", "--as-of", "2026-11-11", "--json"], settings) == EXIT_OK

    data = json.loads(capsys.readouterr().out)
    assert data["claim_id"] == "CLM-1002"
    assert data["complete"] is False
    assert data["missing_fields"] == ["police_report_number"]


def test_validate_text_output_explains_each_finding(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["validate", "CLM-1004", "--as-of", "2026-11-11"], settings) == EXIT_OK

    out = capsys.readouterr().out
    assert "INCOMPLETE" in out
    assert "third_party.name" in out
    assert "earlier than the incident date" in out
    assert DISCLAIMER in out


def test_show_prints_the_stored_record(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    assert run(["show", "CLM-1006"], settings) == EXIT_OK

    assert json.loads(capsys.readouterr().out)["claim_id"] == "CLM-1006"


@pytest.mark.parametrize("claim_id", ["CLM-9999", "not-a-claim"])
def test_unknown_or_malformed_claim_id_is_a_claim_error(
    settings: Settings, capsys: pytest.CaptureFixture[str], claim_id: str
) -> None:
    assert run(["validate", claim_id], settings) == EXIT_CLAIM_ERROR

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("Error:")


def test_unreadable_data_file_is_a_data_error(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    settings = Settings(claims_data_path=tmp_path / "missing.json")

    assert run(["list"], settings) == EXIT_DATA_ERROR
    assert "not found" in capsys.readouterr().err


def test_invalid_as_of_date_is_a_usage_error(settings: Settings, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        run(["validate", "CLM-1001", "--as-of", "11/11/2026"], settings)

    assert exit_info.value.code == EXIT_USAGE_ERROR


def test_module_entry_point_works_from_any_directory(sample_claims_path: Path, tmp_path: Path) -> None:
    # A real child process proves the installed package and `python -m`
    # entry point work, independent of the current working directory.
    env = {**os.environ, "CLAIMS_DATA_PATH": str(sample_claims_path), "CLAIMS_LOG_LEVEL": "WARNING"}
    result = subprocess.run(
        [sys.executable, "-m", "claims_assistant", "validate", "CLM-1001", "--as-of", "2026-11-11", "--json"],
        capture_output=True, text=True, env=env, cwd=tmp_path, timeout=60, check=False,
    )

    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout)["complete"] is True
