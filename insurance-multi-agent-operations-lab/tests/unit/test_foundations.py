"""Configuration, canonical hashing, IDs and the staff directory."""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime, timedelta, timezone

import pytest
from fakes import STAFF_PATH, sample_proposal

from ops_lab.canonical import canonical_json, content_sha256
from ops_lab.config import ENV_VARS, PROJECT_ROOT, ConfigError, Settings
from ops_lab.ids import format_workflow_id, iso, new_id
from ops_lab.staff import StaffDirectory, StaffDirectoryError


class TestSettings:
    def test_defaults_need_no_environment(self) -> None:
        settings = Settings.from_env({})
        assert settings.db_path == PROJECT_ROOT / "var" / "opslab.db"
        assert settings.max_step_attempts == 3

    def test_relative_paths_are_anchored_to_the_repository(self) -> None:
        assert Settings.from_env({"OPSLAB_DB_PATH": "tmp/x.db"}).db_path == PROJECT_ROOT / "tmp" / "x.db"

    def test_errors_name_the_environment_variable(self) -> None:
        with pytest.raises(ConfigError, match="OPSLAB_MAX_STEP_ATTEMPTS"):
            Settings.from_env({"OPSLAB_MAX_STEP_ATTEMPTS": "0"})

    def test_ollama_host_is_never_read(self) -> None:
        assert all(var.startswith("OPSLAB_") for var in ENV_VARS.values())
        assert Settings.from_env({"OLLAMA_HOST": "0.0.0.0"}) == Settings.from_env({})


class TestCanonicalHashing:
    def test_key_order_does_not_change_the_hash(self) -> None:
        assert canonical_json({"b": 1, "a": [1, 2]}) == canonical_json({"a": [1, 2], "b": 1}) == '{"a":[1,2],"b":1}'

    def test_nan_is_refused(self) -> None:
        with pytest.raises(ValueError):
            canonical_json({"x": math.nan})

    def test_models_hash_like_their_json(self) -> None:
        proposal = sample_proposal()
        assert content_sha256(proposal) == content_sha256(proposal.model_dump(mode="json"))
        assert content_sha256(proposal) != content_sha256(sample_proposal(title="Another title"))


class TestIds:
    def test_formats(self) -> None:
        assert format_workflow_id(7) == "WF-0007"
        assert new_id("MSG").startswith("MSG-") and len(new_id("MSG")) == 16
        with pytest.raises(ValueError):
            new_id("XYZ")

    def test_timestamps_are_utc_with_z(self) -> None:
        plus_eight = datetime(2026, 11, 12, 17, 0, tzinfo=timezone(timedelta(hours=8)))
        assert iso(plus_eight) == "2026-11-12T09:00:00Z"
        with pytest.raises(ValueError):
            iso(datetime(2026, 11, 12))
        assert iso(datetime(2026, 11, 12, tzinfo=UTC)).endswith("Z")


class TestStaffDirectory:
    def test_the_fictional_directory_loads(self, staff: StaffDirectory) -> None:
        assert len(staff.members()) == 7
        assert staff.get("STF-003").has_role("risk_reviewer")
        assert set(staff.get("STF-004").roles) == {"risk_reviewer", "business_approver"}
        assert staff.get("STF-007").active is False
        assert "STF-999" not in staff
        assert len(staff.sha256) == 64

    def _doc(self, staff: list) -> str:
        return json.dumps({"schema_version": "1", "staff": staff})

    def _member(self, **overrides) -> dict:
        return {"staff_id": "STF-001", "name": "N", "department": "D", "title": "T", "roles": ["ai_operator"],
                **overrides}

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("not json", "not valid JSON"),
            (json.dumps({"staff": []}), "schema_version"),
            (json.dumps({"schema_version": "1", "staff": []}), "non-empty"),
        ],
    )
    def test_malformed_files(self, text: str, message: str) -> None:
        with pytest.raises(StaffDirectoryError, match=message):
            StaffDirectory.from_json_text(text)

    def test_duplicates_and_invalid_roles_are_refused(self) -> None:
        with pytest.raises(StaffDirectoryError, match="duplicate"):
            StaffDirectory.from_json_text(self._doc([self._member(), self._member()]))
        with pytest.raises(StaffDirectoryError, match="invalid staff record"):
            StaffDirectory.from_json_text(self._doc([self._member(roles=["chief_approver"])]))
        with pytest.raises(StaffDirectoryError, match="invalid staff record"):
            StaffDirectory.from_json_text(self._doc([self._member(roles=["ai_operator", "ai_operator"])]))

    def test_directory_file_is_the_source_of_the_hash(self) -> None:
        assert StaffDirectory.from_json_file(STAFF_PATH).sha256 == StaffDirectory.from_json_file(STAFF_PATH).sha256
