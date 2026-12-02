"""Fictional staff directory: who exists, and which roles they hold.

Identity is **simulated**. A portal (M5) asks who is acting, and the approval service
checks that person's roles here. This demonstrates the authorisation model. It is not
authentication, and a real deployment would take identity from an identity provider.

The directory's SHA-256 is recorded with every approval, so an audit can tell which
version of the role assignments a decision was checked against.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from pathlib import Path

from pydantic import Field, ValidationError, field_validator

from ops_lab.canonical import sha256_text
from ops_lab.contracts.base import Contract, Role, ShortText, StaffId


class StaffDirectoryError(Exception):
    """The staff directory file is missing or malformed."""


class StaffMember(Contract):
    staff_id: StaffId
    name: ShortText
    department: ShortText
    title: ShortText
    roles: tuple[Role, ...] = Field(min_length=1)
    active: bool = True

    @field_validator("roles")
    @classmethod
    def _unique_roles(cls, roles: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(roles)) != len(roles):
            raise ValueError("roles must not repeat")
        return roles

    def has_role(self, role: str) -> bool:
        return role in self.roles


class StaffDirectory:
    def __init__(self, members: Iterable[StaffMember], *, sha256: str) -> None:
        self._members: dict[str, StaffMember] = {}
        for member in members:
            if member.staff_id in self._members:
                raise StaffDirectoryError(f"duplicate staff ID {member.staff_id}")
            self._members[member.staff_id] = member
        self.sha256 = sha256

    @classmethod
    def from_json_file(cls, path: Path) -> StaffDirectory:
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as exc:
            raise StaffDirectoryError(f"cannot read staff directory {path}: {exc}") from exc
        return cls.from_json_text(text, source=str(path))

    @classmethod
    def from_json_text(cls, text: str, *, source: str = "<text>") -> StaffDirectory:
        try:
            document = json.loads(text)
        except json.JSONDecodeError as exc:
            raise StaffDirectoryError(f"{source} is not valid JSON: {exc}") from exc
        if not isinstance(document, dict) or document.get("schema_version") != "1":
            raise StaffDirectoryError(f"{source} must be an object with schema_version \"1\"")
        records = document.get("staff")
        if not isinstance(records, list) or not records:
            raise StaffDirectoryError(f"{source} must contain a non-empty 'staff' list")
        try:
            members = [StaffMember.model_validate(record) for record in records]
        except ValidationError as exc:
            raise StaffDirectoryError(f"{source} has an invalid staff record: {exc}") from exc
        return cls(members, sha256=sha256_text(text))

    def get(self, staff_id: str) -> StaffMember | None:
        return self._members.get(staff_id)

    def members(self) -> list[StaffMember]:
        return list(self._members.values())

    def __contains__(self, staff_id: object) -> bool:
        return staff_id in self._members
