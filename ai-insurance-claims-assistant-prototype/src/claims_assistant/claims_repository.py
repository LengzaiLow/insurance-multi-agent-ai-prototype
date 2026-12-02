"""Load fictional claim records from JSON and retrieve them by claim ID.

Two levels of strictness:

* The **file** must be readable, strictly valid JSON and shaped like
  ``{"claims": [...]}``. Otherwise ``ClaimsDataError`` is raised, because
  silently serving an empty or partial dataset is worse than failing loudly.
* Individual **records** are handled forgivingly. A record that is not an
  object, or has no usable ``claim_id``, is skipped and reported as a
  ``LoadIssue``, so one bad record does not take down the whole dataset.

Records are returned exactly as stored (plain dicts) because the validator
needs to see the difference between absent, null and empty values.
"""

from __future__ import annotations

import copy
import json
import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict

from claims_assistant.claim_schema import CLAIM_ID_PATTERN, preview

logger = logging.getLogger(__name__)


class ClaimsDataError(Exception):
    """The claims file is missing, unreadable or structurally invalid."""


class InvalidClaimIdError(ValueError):
    """A claim ID does not have the expected ``CLM-1234`` format."""


class ClaimNotFoundError(LookupError):
    """No usable claim exists for a well-formed claim ID."""


class LoadIssue(BaseModel):
    """A record that was skipped while loading, and why."""

    model_config = ConfigDict(frozen=True)

    record_index: int
    claim_id: str | None
    message: str


def normalise_claim_id(raw: Any) -> str:
    """Return ``raw`` as a canonical claim ID, e.g. ``" clm-1001 "`` -> ``"CLM-1001"``.

    Claim IDs will arrive from people and, from Milestone 3, from LLM tool
    calls, so they are checked against a strict pattern before use.
    """
    if not isinstance(raw, str):
        raise InvalidClaimIdError(f"claim ID must be text, got {type(raw).__name__}")
    claim_id = raw.strip().upper()
    if CLAIM_ID_PATTERN.fullmatch(claim_id) is None:
        raise InvalidClaimIdError(
            f"'{preview(raw)}' is not a valid claim ID (expected a format like CLM-1001)"
        )
    return claim_id


class ClaimsRepository:
    """In-memory, read-only collection of claim records keyed by claim ID."""

    def __init__(
        self,
        records: dict[str, dict[str, Any]],
        issues: Sequence[LoadIssue] = (),
        unavailable: dict[str, str] | None = None,
    ) -> None:
        self._records = records
        self._issues = list(issues)
        # Claim IDs that exist in the data but must not be served, with reason.
        self._unavailable = dict(unavailable or {})

    @classmethod
    def from_json_file(cls, path: Path | str) -> ClaimsRepository:
        """Load ``{"claims": [...]}`` from a UTF-8 JSON file."""
        path = Path(path)
        try:
            # utf-8-sig also accepts a leading byte-order mark, which some
            # Windows editors add when saving UTF-8 files.
            text = path.read_text(encoding="utf-8-sig")
        except FileNotFoundError as exc:
            raise ClaimsDataError(f"claims file not found: {path}") from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ClaimsDataError(f"could not read claims file {path}: {exc}") from exc

        try:
            payload = json.loads(
                text,
                object_pairs_hook=_reject_duplicate_keys,
                parse_constant=_reject_non_standard_constant,
            )
        except json.JSONDecodeError as exc:
            raise ClaimsDataError(
                f"claims file {path} is not valid JSON "
                f"(line {exc.lineno}, column {exc.colno}): {exc.msg}"
            ) from exc
        except ValueError as exc:  # raised by the two hooks above
            raise ClaimsDataError(f"claims file {path} is not valid JSON: {exc}") from exc

        if not isinstance(payload, dict) or not isinstance(payload.get("claims"), list):
            raise ClaimsDataError(
                f"claims file {path} must contain a JSON object with a 'claims' list"
            )

        repository = cls.from_records(payload["claims"])
        logger.info(
            "Loaded %d claim(s) from %s with %d load issue(s)",
            len(repository), path, len(repository.issues),
        )
        return repository

    @classmethod
    def from_records(cls, raw_records: Sequence[Any]) -> ClaimsRepository:
        """Index raw records by claim ID, skipping and reporting unusable ones."""
        issues: list[LoadIssue] = []
        grouped: dict[str, list[tuple[int, dict[str, Any]]]] = {}

        for index, raw in enumerate(raw_records):
            if not isinstance(raw, dict):
                issues.append(LoadIssue(
                    record_index=index, claim_id=None,
                    message=f"record is {type(raw).__name__}, not an object; skipped",
                ))
                continue
            raw_id = raw.get("claim_id")
            try:
                claim_id = normalise_claim_id(raw_id)
            except InvalidClaimIdError as exc:
                issues.append(LoadIssue(
                    record_index=index,
                    claim_id=raw_id if isinstance(raw_id, str) else None,
                    message=f"unusable claim_id ({exc}); skipped",
                ))
                continue
            grouped.setdefault(claim_id, []).append((index, raw))

        records: dict[str, dict[str, Any]] = {}
        unavailable: dict[str, str] = {}
        for claim_id, entries in grouped.items():
            if len(entries) == 1:
                records[claim_id] = entries[0][1]
                continue
            # Two records with one ID: picking either could show a claims
            # officer the wrong claim, so neither is served.
            indexes = [index for index, _ in entries]
            reason = (
                f"claim_id appears {len(entries)} times (records {indexes}); "
                "every copy was excluded so the wrong record is never returned"
            )
            unavailable[claim_id] = reason
            issues.append(LoadIssue(record_index=indexes[0], claim_id=claim_id, message=reason))

        issues.sort(key=lambda issue: issue.record_index)
        for issue in issues:
            logger.warning("Claims data issue at record %d: %s", issue.record_index, issue.message)
        return cls(records, issues, unavailable)

    def get(self, claim_id: str) -> dict[str, Any]:
        """Return a copy of the record for ``claim_id``.

        Raises ``InvalidClaimIdError`` for a malformed ID and
        ``ClaimNotFoundError`` for an unknown or unavailable one.
        """
        key = normalise_claim_id(claim_id)
        if key in self._unavailable:
            raise ClaimNotFoundError(f"claim {key} is unavailable: {self._unavailable[key]}")
        if key not in self._records:
            raise ClaimNotFoundError(f"no claim with ID {key}")
        # A deep copy means callers can never change the stored data.
        return copy.deepcopy(self._records[key])

    def claim_ids(self) -> list[str]:
        return sorted(self._records)

    @property
    def issues(self) -> list[LoadIssue]:
        return list(self._issues)

    def __len__(self) -> int:
        return len(self._records)

    def __contains__(self, claim_id: object) -> bool:
        try:
            return normalise_claim_id(claim_id) in self._records
        except InvalidClaimIdError:
            return False


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    # json.loads normally keeps the *last* value of a repeated key and drops
    # the rest without warning. Treat that as a data error instead.
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key '{key}' in one JSON object")
        result[key] = value
    return result


def _reject_non_standard_constant(name: str) -> Any:
    # Python's json module accepts NaN and Infinity by default. They are not
    # valid JSON and would slip past ordinary numeric comparisons.
    raise ValueError(f"non-standard JSON value {name}")
