"""Loading proposal files for submission and resubmission.

Proposal files are untrusted input. They are size-limited, parsed as strict JSON and
validated against ``ProcessChangeProposal``. Validation problems are reported as field
locations and rules only, never the rejected values, the same rule the audit log follows.
"""

from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from ops_lab.agents.base import sanitise_proposal
from ops_lab.agents.telemetry import NullTelemetry
from ops_lab.app.errors import InputError, NotFoundError
from ops_lab.config import PROJECT_ROOT
from ops_lab.contracts import ProcessChangeProposal

MAX_PROPOSAL_BYTES = 64_000
SAMPLE_DIR = PROJECT_ROOT / "data" / "proposals"


def resolve_path(path: str | Path) -> Path:
    """A path as given (relative to the current folder), or else relative to the project root."""
    candidate = Path(path)
    if candidate.exists() or candidate.is_absolute():
        return candidate
    fallback = PROJECT_ROOT / candidate
    return fallback if fallback.exists() else candidate


def load_proposal(path: str | Path, *, submitted_by: str | None = None) -> ProcessChangeProposal:
    """Read and validate a proposal file. ``submitted_by`` fills the field when the file leaves it out."""
    file = resolve_path(path)
    if not file.is_file():
        raise NotFoundError(f"proposal file not found: {path}",
                            hint=f"sample proposals are in {SAMPLE_DIR.relative_to(PROJECT_ROOT)}")
    size = file.stat().st_size
    if size > MAX_PROPOSAL_BYTES:
        raise InputError(f"{file.name} is {size} bytes; a proposal file may be at most {MAX_PROPOSAL_BYTES} bytes")
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise InputError(f"{file.name} is not UTF-8 text") from exc
    except json.JSONDecodeError as exc:
        raise InputError(f"{file.name} is not valid JSON (line {exc.lineno}, column {exc.colno}: {exc.msg})") from exc
    if not isinstance(data, dict):
        raise InputError(f"{file.name} must contain one JSON object")
    return parse_proposal(data, submitted_by=submitted_by, source=file.name)


def parse_proposal(data: dict, *, submitted_by: str | None = None, source: str = "the proposal") -> ProcessChangeProposal:
    """Validate proposal data from a file or a form. Problems are reported without their values."""
    data = dict(data)
    data.setdefault("artifact_kind", "proposal")
    if submitted_by and not data.get("submitted_by"):
        data["submitted_by"] = submitted_by
    try:
        return ProcessChangeProposal.model_validate(data)
    except ValidationError as exc:
        problems = [f"{'.'.join(str(p) for p in error['loc']) or 'document'}: {error['msg']}"
                    for error in exc.errors(include_input=False, include_url=False)]
        raise InputError(f"{source} is not a valid proposal: " + "; ".join(problems[:10]),
                         hint="compare it with data/proposals/PRP-0002.json") from exc


def sample_proposals() -> dict[str, ProcessChangeProposal]:
    """The demonstration proposals shipped in data/proposals (PRP-0001, PRP-0002, ...)."""
    return {path.stem: load_proposal(path) for path in sorted(SAMPLE_DIR.glob("PRP-*.json"))}


def withheld_text_notes(proposal: ProcessChangeProposal) -> list[str]:
    """Where the safety filter will withhold proposal text from the agents (instruction-like text)."""
    _, notes = sanitise_proposal(proposal, NullTelemetry())
    return notes
