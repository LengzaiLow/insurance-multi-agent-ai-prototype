"""Append-only audit trail of generated reviews and officer acknowledgements (JSON Lines).

Each review record captures *how* a report was produced: model and settings, prompt
version, every tool call the model made, guardrail outcomes, safety flags and a SHA-256
hash of the full report, so a report can later be matched to its audit entry.

Privacy by design: records contain identifiers, configuration and metadata only - never
claimant names, contact details, statements or the withheld injection text.
"""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from claims_assistant.claim_schema import preview
from claims_assistant.reporting.schema import ClaimReviewReport

logger = logging.getLogger(__name__)


class AuditLog:
    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.path = self.directory / "reviews.jsonl"

    def record_review(self, report: ClaimReviewReport) -> dict[str, Any]:
        g = report.generation
        entry = {
            "type": "review",
            "recorded_at": _now(),
            "report_id": report.report_id,
            "claim_id": report.claim_id,
            "status": report.status,
            "assessment_date": report.assessment_date.isoformat(),
            "requested_mode": g.requested_mode,
            "mode": g.mode,
            "fallback_reason": g.fallback_reason,
            "model": g.model,
            "prompt_version": g.prompt_version,
            "settings": {"temperature": g.temperature, "seed": g.seed, "num_ctx": g.num_ctx, "think": g.think},
            "stop_reason": g.stop_reason,
            "llm_calls": g.llm_calls,
            "llm_time_ms": g.llm_time_ms,
            "total_time_ms": g.total_time_ms,
            "tool_calls": [
                {key: (preview(value, 200) if key == "arguments" and not isinstance(value, dict) else value)
                 for key, value in call.items() if key != "injection_findings"}
                for call in g.tool_calls
            ],
            "data_complete": report.data_complete,
            "missing_fields": [issue.field_path for issue in report.missing_information],
            "invalid_fields": [issue.field_path for issue in report.invalid_information],
            "policy_extracts": [extract.citation_id for extract in report.policy_extracts],
            "observation_citations": sorted({c for o in report.observations for c in o.citations}),
            "safety_flags": [{"kind": flag.kind, "location": flag.location} for flag in report.safety_flags],
            "guardrails": g.guardrails.model_dump(),
            "report_sha256": hashlib.sha256(report.model_dump_json().encode("utf-8")).hexdigest(),
        }
        self._append(entry)
        return entry

    def record_officer_review(
        self, *, report_id: str, claim_id: str, reviewer: str, notes: str, acknowledged: bool
    ) -> dict[str, Any]:
        """Record that a human read the report. This is not a claim decision."""
        if not reviewer.strip():
            raise ValueError("reviewer name is required")
        entry = {
            "type": "officer_review",
            "recorded_at": _now(),
            "report_id": report_id,
            "claim_id": claim_id,
            "reviewer": preview(reviewer, 80),
            "acknowledged_preliminary_only": acknowledged,
            "notes": notes.strip()[:2000],
        }
        self._append(entry)
        return entry

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as handle:
            return [json.loads(line) for line in handle if line.strip()]

    def _append(self, entry: dict[str, Any]) -> None:
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False) + "\n")
        logger.info("Audit record written: %s %s", entry["type"], entry["report_id"])


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")
