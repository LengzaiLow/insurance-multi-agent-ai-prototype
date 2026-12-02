"""Simulated identity: "acting as" a fictional member of staff.

The CLI's ``--as STF-003`` (and, in M5, a portal's "acting as" selector) names a person from
``data/staff.json``. **Nothing verifies that the user is that person.** The point is to
demonstrate the authorisation rules (roles, segregation of duties, submitter-only actions),
which the workflow and approval services enforce on whoever is named. A real deployment
would take identity from an identity provider, never from a command-line flag.

A well-formed ID that is not in the directory is still passed to the services, which
refuse it and record the refusal in the audit log. Only malformed IDs are rejected here,
as typos.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from ops_lab.app.errors import InputError
from ops_lab.contracts import HumanPrincipal, human
from ops_lab.staff import StaffDirectory, StaffMember

IDENTITY_NOTICE = (
    "Simulated identity: --as selects a fictional staff member from data/staff.json. Nothing checks that you "
    "are that person. It demonstrates the authorisation rules; it is not authentication."
)

STAFF_ID_RE = re.compile(r"^STF-[0-9]{3}$")


@dataclass(frozen=True)
class ActingAs:
    staff_id: str
    member: StaffMember | None  # None: well-formed, but not in the directory

    @property
    def principal(self) -> HumanPrincipal:
        return human(self.staff_id)

    def describe(self) -> str:
        if self.member is None:
            return f"{self.staff_id} (not in the staff directory)"
        status = "" if self.member.active else ", INACTIVE"
        return (f"{self.staff_id} {self.member.name} ({self.member.title}, {self.member.department}; "
                f"roles: {', '.join(self.member.roles)}{status})")


def acting_as(staff: StaffDirectory, staff_id: str | None) -> ActingAs:
    if not staff_id:
        raise InputError("this command needs --as STF-xxx (the fictional staff member you are acting as)",
                         hint="run 'opslab staff' to see who is who")
    value = staff_id.strip().upper()
    if not STAFF_ID_RE.fullmatch(value):
        raise InputError(f"{staff_id!r} is not a staff ID; staff IDs look like STF-003",
                         hint="run 'opslab staff' to see who is who")
    return ActingAs(value, staff.get(value))


def staff_name(staff: StaffDirectory, staff_id: str) -> str:
    member = staff.get(staff_id)
    return f"{staff_id} {member.name}" if member else staff_id
