"""Which knowledge base sections are linked to which control, derived mechanically from the corpus.

A section is linked to a control when it **defines** the control (``defined_in`` in the control
catalogue) or **names** it (the control ID appears in the section text). Nothing else counts:
there is no keyword matching and no judgement.

This answers one narrow question: "does a finding cite anything about the control it names?"
It does **not** answer whether the control applies to the change. A finding can cite the
control's own definition and still be wrong, because the change does not affect that control
(applicability is measured against the reference assessments, not here).
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

CONTROL_IN_TEXT = re.compile(r"CTL-[A-Z]{2,10}-[0-9]{2,3}")


@dataclass(frozen=True)
class ControlLinks:
    by_control: dict[str, frozenset[str]]  # control ID -> citation IDs that define or name it

    def sections(self, control_id: str) -> frozenset[str]:
        return self.by_control.get(control_id, frozenset())

    def linked(self, control_id: str, citation_ids: Iterable[str]) -> bool:
        return not self.sections(control_id).isdisjoint(citation_ids)


def build_control_links(kb: Any) -> ControlLinks:
    """Links for every catalogued control, from an in-memory ``KnowledgeBase`` (no file access)."""
    links: dict[str, set[str]] = {control_id: set() for control_id in kb.controls}
    for control_id, entry in kb.controls.items():
        if entry.defined_in:
            links[control_id].add(entry.defined_in)
    for document in kb.documents():
        for section in document.sections:
            for control_id in set(CONTROL_IN_TEXT.findall(section.text)):
                links.setdefault(control_id, set()).add(section.citation_id)
    return ControlLinks({control_id: frozenset(found) for control_id, found in links.items()})
