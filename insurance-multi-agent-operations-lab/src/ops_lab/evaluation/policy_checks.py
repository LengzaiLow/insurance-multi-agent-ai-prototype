"""Deterministic consistency flags on one assessment, without any reference assessment.

These flags show where an assessment contradicts the written policy *on its face*. They are
signals for a reviewer, not proof of an error, and a clean assessment is not proof of a
correct one:

* ``key_control_rated_low``: a finding names a key control but is rated low. Under
  RMP-POLICY 5.1, low means existing controls are adequate, while any weakening of a key
  control is at least medium.
* ``critical_without_key_control``: critical needs a key control removed or bypassed, or a
  likely breach of law. A breach of law cannot be detected mechanically, so this is a flag
  for a person to check.
* ``pair_severity_conflict``: the same (change, control) pair carries different severities in
  different findings.
* ``control_citation_unlinked``: none of the finding's citations defines or names one of its
  controls (``linkage``). A linked citation still does not show that the control applies.
* ``question_unanswered`` and ``change_not_covered``: RMP-POLICY 4.2 and the coverage rule.
  The production workflow already refuses complete assessments with these gaps, so they
  appear only on incomplete assessments.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from ops_lab.evaluation.linkage import ControlLinks


@dataclass(frozen=True)
class PolicyFlag:
    code: str
    where: str  # finding ID, "change_id/control_id", question ID or change ID
    detail: str

    def as_data(self) -> dict[str, str]:
        return asdict(self)


def policy_flags(
    assessment: Any,
    *,
    controls: Mapping[str, Any],
    links: ControlLinks,
    question_ids: Iterable[str],
    changes_in_scope: Iterable[str],
) -> list[PolicyFlag]:
    flags: list[PolicyFlag] = []
    pair_severities: dict[tuple[str, str], set[str]] = {}
    for finding in assessment.findings:
        key = [c for c in finding.control_ids if getattr(controls.get(c), "key_control", False)]
        if key and finding.severity == "low":
            flags.append(PolicyFlag("key_control_rated_low", finding.finding_id,
                                    f"names key control(s) {', '.join(key)} but is rated low"))
        if finding.severity == "critical" and not key:
            flags.append(PolicyFlag("critical_without_key_control", finding.finding_id,
                                    "critical without a key control: valid only for a likely breach of law"))
        for control_id in finding.control_ids:
            if not links.linked(control_id, finding.citations):
                flags.append(PolicyFlag("control_citation_unlinked", finding.finding_id,
                                        f"no citation defines or names {control_id}"))
            for change_id in finding.affected_change_ids:
                pair_severities.setdefault((change_id, control_id), set()).add(finding.severity)
    for (change_id, control_id), severities in sorted(pair_severities.items()):
        if len(severities) > 1:
            flags.append(PolicyFlag("pair_severity_conflict", f"{change_id}/{control_id}",
                                    f"rated {', '.join(sorted(severities))} in different findings"))
    answered = {r.question_id for r in assessment.question_responses}
    flags.extend(PolicyFlag("question_unanswered", q, "no answer in the assessment")
                 for q in question_ids if q not in answered)
    covered = ({c for f in assessment.findings for c in f.affected_change_ids}
               | {n.change_id for n in assessment.no_finding_changes})
    flags.extend(PolicyFlag("change_not_covered", c, "no finding and no no-finding conclusion")
                 for c in changes_in_scope if c not in covered)
    return flags
