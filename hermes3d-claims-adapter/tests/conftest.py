"""Shared fixtures.

Reports are produced with the real claims assistant in rules-only mode (no LLM), with
audit and snapshot output redirected to temporary directories, so tests never touch the
claims assistant's own audit log or the local report_snapshots folder.
"""

from __future__ import annotations

import pytest

from claims_assistant.audit import AuditLog
from claims_assistant.config import Settings
from claims_assistant.review import ReviewService

import adapter


@pytest.fixture()
def tmp_dirs(tmp_path, monkeypatch):
    snapshots = tmp_path / "snapshots"
    audit = tmp_path / "audit"
    monkeypatch.setenv("CLAIMS_REPORT_SNAPSHOT_DIR", str(snapshots))
    monkeypatch.setenv("CLAIMS_AUDIT_DIR", str(audit))
    monkeypatch.setattr(adapter, "SNAPSHOT_DIR", snapshots)
    return snapshots, audit


@pytest.fixture()
def service(tmp_dirs) -> ReviewService:
    _, audit = tmp_dirs
    settings = Settings.from_env()
    return ReviewService(settings, audit_log=AuditLog(audit))


@pytest.fixture()
def report(service):
    """A real (rules-only) report for CLM-1004, recorded in the temporary audit log."""
    return service.review("CLM-1004", mode="deterministic")
