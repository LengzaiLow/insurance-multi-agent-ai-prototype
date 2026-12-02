"""Identifier formats and generation.

Workflow IDs are sequential and human-friendly (``WF-0001``) because people quote them.
Every other ID is a prefix plus 12 random upper-case hex digits (``MSG-3F9A0C1B2D4E``).
"""

from __future__ import annotations

import secrets
from datetime import UTC, datetime

ID_PREFIXES = ("MSG", "ART", "APR", "EVT", "RUN")


def new_id(prefix: str) -> str:
    if prefix not in ID_PREFIXES:
        raise ValueError(f"unknown ID prefix {prefix!r}")
    return f"{prefix}-{secrets.token_hex(6).upper()}"


def format_workflow_id(number: int) -> str:
    if number < 1:
        raise ValueError("workflow numbers start at 1")
    return f"WF-{number:04d}"


def utc_now() -> datetime:
    return datetime.now(UTC)


def iso(moment: datetime) -> str:
    """ISO-8601 in UTC with a trailing ``Z``, the format stored in the database."""
    if moment.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware")
    return moment.astimezone(UTC).isoformat().replace("+00:00", "Z")
