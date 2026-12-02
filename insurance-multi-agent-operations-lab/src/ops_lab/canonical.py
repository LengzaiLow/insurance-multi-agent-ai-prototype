"""Canonical JSON and SHA-256 helpers.

Everything the lab hashes (artifacts, message payloads, audit events) is first turned into
*canonical* JSON: sorted keys, no insignificant whitespace, no NaN. The same content
therefore always produces the same hash, which is what lets a human's approval be bound
to the exact package they reviewed.

Stored hashes are always recomputed from the stored *text*, never from a re-serialised
model, so a parse/serialise round trip can never change a hash.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel


def to_jsonable(value: Any) -> Any:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value


def canonical_json(value: Any) -> str:
    return json.dumps(
        to_jsonable(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False
    )


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_sha256(value: Any) -> str:
    """SHA-256 of the canonical JSON of ``value`` (a Pydantic model or JSON-like data)."""
    return sha256_text(canonical_json(value))
