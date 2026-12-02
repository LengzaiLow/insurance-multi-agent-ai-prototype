"""Score one Risk assessment against one reference assessment (layer 2). Pure and deterministic.

**Applicability: the (change, control) pair.** Every finding asserts the pairs (change,
control) for each of its affected changes and each of its controls. A finding that names
several changes *and* several controls asserts every combination; such pairs are marked
``combined_finding``.

* ``matched_required`` / ``matched_acceptable``: asserted, and the reference expects the
  control for that change;
* ``missing_required``: the reference requires it and the assessment does not assert it;
* ``unexpected``: asserted, but not expected for that change (a wrong control, or a pair on a
  change that should have no finding);
* ``excluded_disputed``: the reference disputes the change or the expectation, so it counts
  nowhere. How many items were excluded is reported (``excluded``).

**Severity: the claim.** The production contract puts one severity on a finding, however
many changes and controls it names. So severity is judged per *claim*: one finding's severity
as it applies to one of its changes, against the expected controls that finding names for
that change. Severities are **sets**, never intervals: a reading allows exactly the severities
it lists, so a value between two documented readings is not accepted by accident.

For one choice of reading per control, a severity is valid when at least one control's
reading allows it and it is at or above every control's lowest allowed severity. So a harmless
associated control never makes a correctly rated finding look over-rated, a companion never
rescues an under-rated required control, and controls the reference does not expect for that
change do not count (they are already wrong-control errors).

* ``exact``: valid with every control on its primary reading;
* ``alternative``: valid only with at least one documented alternative reading;
* ``under`` / ``over``: below or above every valid severity;
* ``unsupported``: between valid severities but allowed by no combination of readings (a gap);
* for pairs, ``carried``: not allowed by the control's own readings, but justified by another
  expected control in the same claim (not an error; never applies to under-rating).

**Error categories** (stable names, never summed into one score):

* pair level: ``missing_required_key``, ``missing_required_nonkey``, ``wrong_control``
  (``anticipated`` when the reference lists the control as not applicable),
  ``spurious_pair``, ``severity_under``, ``severity_over``, ``severity_unsupported`` (genuine
  errors only), and the informational ``control_citation_unlinked`` and
  ``reference_support_not_cited``;
* change level: ``missed_change``, ``spurious_finding``, ``change_not_covered``.

**Materially wrong (rubric version 1).** A required key-control pair is missing, or a
required key-control pair is rated below every documented reading. This is the evaluation
rubric's judgement, not a recorded human decision.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from itertools import product
from typing import Any

from ops_lab.evaluation.linkage import ControlLinks
from ops_lab.evaluation.policy import SEVERITIES, rank
from ops_lab.evaluation.references import ReferenceAssessment, SeverityReading, severity_readings

RUBRIC_VERSION = "1"
INFORMATIONAL = frozenset({"control_citation_unlinked", "reference_support_not_cited"})
MATCHES = ("exact", "alternative", "carried", "under", "over", "unsupported")
CLAIM_STATUSES = ("exact", "alternative", "under", "over", "unsupported", "unscored")


@dataclass(frozen=True)
class Ratio:
    numerator: int
    denominator: int

    @property
    def value(self) -> float | None:
        return None if self.denominator == 0 else self.numerator / self.denominator

    def as_data(self) -> dict[str, Any]:
        return {"numerator": self.numerator, "denominator": self.denominator,
                "value": None if self.value is None else round(self.value, 4)}


@dataclass(frozen=True)
class PairResult:
    change_id: str
    control_id: str
    status: str
    key_control: bool
    errors: tuple[str, ...] = ()
    requirement: str | None = None
    asserted_severity: str | None = None
    expected_severities: tuple[str, ...] = ()  # the primary reading
    alternative_severities: tuple[str, ...] = ()  # the union of documented alternative readings
    severity_basis: str | None = None  # of the primary reading: policy_rule | reviewer_judgement
    severity_match: str | None = None  # exact | alternative | carried | under | over | unsupported
    severity_offset: int | None = None  # against the primary band: 0 inside, negative below, positive above
    finding_ids: tuple[str, ...] = ()
    combined_finding: bool = False
    anticipated: bool = False
    citation_linked: bool | None = None
    reference_support_cited: bool | None = None


@dataclass(frozen=True)
class SeverityClaim:
    """One finding's severity as it applies to one of its changes."""

    finding_id: str
    change_id: str
    severity: str
    matched_controls: tuple[str, ...]  # expected controls (not disputed) this finding names for this change
    other_controls: tuple[str, ...]  # controls that do not shape the band (unexpected or disputed)
    status: str  # exact | alternative | under | over | unsupported | unscored
    primary_severities: tuple[str, ...] = ()  # valid with every control on its primary reading
    allowed_severities: tuple[str, ...] = ()  # valid under some combination of documented readings
    reason: str | None = None  # why unscored: disputed_change | no_matched_expectation | unknown_change


@dataclass(frozen=True)
class ChangeResult:
    change_id: str
    reference_disposition: str
    agent_disposition: str  # finding | no_finding | not_covered
    disputed: bool
    disposition_correct: bool | None  # None when not scored (disputed or "either")
    errors: tuple[str, ...] = ()


@dataclass(frozen=True)
class Excluded:
    """What the reference's disputes removed from the denominators."""

    disputed_changes: int = 0
    disputed_expectations: int = 0
    required_pairs: int = 0
    required_key_pairs: int = 0
    asserted_pairs: int = 0  # pairs this assessment asserted on disputed items


@dataclass(frozen=True)
class AssessmentScore:
    rubric_version: str
    reference_id: str
    reference_version: int
    reference_status: str
    completeness: str
    produced_by: str
    pairs: tuple[PairResult, ...]
    changes: tuple[ChangeResult, ...]
    claims: tuple[SeverityClaim, ...]
    key_required_recall: Ratio
    required_recall: Ratio
    pair_precision: Ratio
    disposition_accuracy: Ratio
    pair_severity: dict[str, dict[str, int]]  # requirement -> match -> count
    claim_severity: dict[str, int]  # status -> count
    under_policy_rule: int  # genuine under-ratings of a band the policy alone fixes
    excluded: Excluded
    pair_errors: dict[str, int] = field(default_factory=dict)  # counted per (change, control) pair
    change_errors: dict[str, int] = field(default_factory=dict)  # counted per change
    materially_wrong_reasons: tuple[str, ...] = ()

    @property
    def materially_wrong(self) -> bool:
        return bool(self.materially_wrong_reasons)

    def as_data(self) -> dict[str, Any]:
        data = asdict(self)
        for name in ("key_required_recall", "required_recall", "pair_precision", "disposition_accuracy"):
            data[name] = getattr(self, name).as_data()
        data["materially_wrong"] = self.materially_wrong
        return data


@dataclass
class _Asserted:
    severities: set[str] = field(default_factory=set)
    finding_ids: list[str] = field(default_factory=list)
    citations: set[str] = field(default_factory=set)
    combined: bool = False

    @property
    def severity(self) -> str:
        return max(self.severities, key=rank)  # what reaches the reviewer as the most serious view


def asserted_pairs(assessment: Any) -> dict[tuple[str, str], _Asserted]:
    pairs: dict[tuple[str, str], _Asserted] = {}
    for finding in assessment.findings:
        combined = len(finding.affected_change_ids) > 1 and len(finding.control_ids) > 1
        for change_id in finding.affected_change_ids:
            for control_id in finding.control_ids:
                entry = pairs.setdefault((change_id, control_id), _Asserted())
                entry.severities.add(finding.severity)
                entry.finding_ids.append(finding.finding_id)
                entry.citations.update(finding.citations)
                entry.combined = entry.combined or combined
    return pairs


def _ordered(values: set[str]) -> tuple[str, ...]:
    return tuple(severity for severity in SEVERITIES if severity in values)


def _valid(choice: Sequence[tuple[str, ...]]) -> set[str]:
    """Severities one finding may carry when each control takes the reading in ``choice``."""
    floor = max(rank(severities[0]) for severities in choice)
    return {severity for severities in choice for severity in severities if rank(severity) >= floor}


def _place(severity: str, primary: set[str], allowed: set[str]) -> str:
    if severity in primary:
        return "exact"
    if severity in allowed:
        return "alternative"
    ranks = [rank(s) for s in allowed]
    if rank(severity) < min(ranks):
        return "under"
    return "over" if rank(severity) > max(ranks) else "unsupported"


def _claim(finding: Any, change_id: str, readings: dict[str, dict[str, tuple[SeverityReading, ...]]],
           disputed_changes: set[str]) -> SeverityClaim:
    controls = tuple(finding.control_ids)
    if change_id not in readings and change_id not in disputed_changes:
        return SeverityClaim(finding.finding_id, change_id, finding.severity, (), controls, "unscored",
                             reason="unknown_change")
    if change_id in disputed_changes:
        return SeverityClaim(finding.finding_id, change_id, finding.severity, (), controls, "unscored",
                             reason="disputed_change")
    expected = readings[change_id]
    matched = tuple(c for c in controls if c in expected)
    others = tuple(c for c in controls if c not in expected)
    if not matched:
        return SeverityClaim(finding.finding_id, change_id, finding.severity, (), others, "unscored",
                             reason="no_matched_expectation")
    primary = _valid([expected[c][0].severities for c in matched])
    allowed = set().union(*(_valid([r.severities for r in choice])
                            for choice in product(*(expected[c] for c in matched))))
    return SeverityClaim(finding.finding_id, change_id, finding.severity, matched, others,
                         _place(finding.severity, primary, allowed), _ordered(primary), _ordered(allowed))


def score_assessment(
    assessment: Any, reference: ReferenceAssessment, *, controls: Mapping[str, Any], links: ControlLinks,
) -> AssessmentScore:
    asserted = asserted_pairs(assessment)
    no_finding = {n.change_id for n in assessment.no_finding_changes}

    def is_key(control_id: str) -> bool:
        return bool(getattr(controls.get(control_id), "key_control", False))

    # Readings of every expectation that counts (not disputed), per change.
    readings: dict[str, dict[str, tuple[SeverityReading, ...]]] = {}
    disputed_changes = {c.change_id for c in reference.changes if c.disputed}
    excluded_expectations = [(c, e) for c in reference.changes for e in c.expected_controls if c.disputed or e.disputed]
    for change in reference.changes:
        if change.disputed:
            continue
        readings[change.change_id] = {}
        for expected in change.expected_controls:
            if not expected.disputed:
                readings[change.change_id][expected.control_id] = severity_readings(
                    expected, key_control=is_key(expected.control_id))

    claims = [_claim(finding, change_id, readings, disputed_changes)
              for finding in assessment.findings for change_id in finding.affected_change_ids]
    claim_status = {(c.finding_id, c.change_id): c.status for c in claims}
    severities_by_finding = {f.finding_id: f.severity for f in assessment.findings}

    pairs: list[PairResult] = []
    changes: list[ChangeResult] = []
    used: set[tuple[str, str]] = set()
    for change in reference.changes:
        cid = change.change_id
        if any(key[0] == cid for key in asserted):
            agent = "finding"
        elif cid in no_finding:
            agent = "no_finding"
        else:
            agent = "not_covered"
        if change.disputed:
            changes.append(ChangeResult(cid, change.disposition, agent, True, None))
            for (change_id, control_id), entry in sorted(asserted.items()):
                if change_id == cid:
                    used.add((change_id, control_id))
                    pairs.append(PairResult(cid, control_id, "excluded_disputed", is_key(control_id),
                                            asserted_severity=entry.severity, finding_ids=tuple(entry.finding_ids)))
            continue
        change_errors: list[str] = []
        if agent == "not_covered":
            change_errors.append("change_not_covered")
        elif change.disposition == "finding_required" and agent == "no_finding":
            change_errors.append("missed_change")
        elif change.disposition == "no_finding" and agent == "finding":
            change_errors.append("spurious_finding")
        correct = None if change.disposition == "either" else (
            agent == ("finding" if change.disposition == "finding_required" else "no_finding"))
        changes.append(ChangeResult(cid, change.disposition, agent, False, correct, tuple(change_errors)))

        expected_ids = set()
        for expected in change.expected_controls:
            key = (cid, expected.control_id)
            expected_ids.add(expected.control_id)
            entry = asserted.get(key)
            key_control = is_key(expected.control_id)
            if expected.disputed:
                if entry is not None:
                    used.add(key)
                    pairs.append(PairResult(cid, expected.control_id, "excluded_disputed", key_control,
                                            asserted_severity=entry.severity, finding_ids=tuple(entry.finding_ids)))
                continue
            if entry is None:
                if expected.requirement == "required":
                    pairs.append(PairResult(cid, expected.control_id, "missing_required", key_control,
                                            ("missing_required_key" if key_control else "missing_required_nonkey",),
                                            requirement="required"))
                continue
            used.add(key)
            own = readings[cid][expected.control_id]
            severity = entry.severity
            primary = (rank(own[0].severities[0]), rank(own[0].severities[-1]))
            alternative_set = {s for r in own[1:] for s in r.severities}
            match = _place(severity, set(own[0].severities), set(own[0].severities) | alternative_set)
            if match in ("over", "unsupported"):  # not allowed by this control: a companion may justify it
                top = [f for f in entry.finding_ids if severities_by_finding[f] == severity]
                if any(claim_status.get((f, cid)) in ("exact", "alternative") for f in top):
                    match = "carried"
            offset = (rank(severity) - primary[0] if rank(severity) < primary[0]
                      else rank(severity) - primary[1] if rank(severity) > primary[1] else 0)
            linked = links.linked(expected.control_id, entry.citations)
            supported = not {s.citation_id for s in expected.support}.isdisjoint(entry.citations)
            errors = [*([f"severity_{match}"] if match in ("under", "over", "unsupported") else []),
                      *([] if linked else ["control_citation_unlinked"]),
                      *([] if supported else ["reference_support_not_cited"])]
            pairs.append(PairResult(
                cid, expected.control_id, f"matched_{expected.requirement}", key_control, tuple(errors),
                requirement=expected.requirement, asserted_severity=severity, expected_severities=own[0].severities,
                alternative_severities=tuple(s for s in SEVERITIES if s in alternative_set),
                severity_basis=own[0].basis, severity_match=match, severity_offset=offset,
                finding_ids=tuple(entry.finding_ids), combined_finding=entry.combined, citation_linked=linked,
                reference_support_cited=supported,
            ))
        rejected = {r.control_id for r in change.not_applicable}
        for (change_id, control_id), entry in sorted(asserted.items()):
            if change_id != cid or control_id in expected_ids:
                continue
            used.add((change_id, control_id))
            linked = links.linked(control_id, entry.citations)
            category = "spurious_pair" if change.disposition == "no_finding" else "wrong_control"
            pairs.append(PairResult(
                cid, control_id, "unexpected", is_key(control_id),
                (category, *([] if linked else ["control_citation_unlinked"])),
                asserted_severity=entry.severity, finding_ids=tuple(entry.finding_ids),
                combined_finding=entry.combined, anticipated=control_id in rejected, citation_linked=linked,
            ))
    for (change_id, control_id), entry in sorted(asserted.items()):
        if (change_id, control_id) not in used:  # a change the reference does not list
            pairs.append(PairResult(change_id, control_id, "unexpected", is_key(control_id), ("unknown_change",),
                                    asserted_severity=entry.severity, finding_ids=tuple(entry.finding_ids)))

    required = [p for p in pairs if p.requirement == "required" and p.status in ("matched_required", "missing_required")]
    key_required = [p for p in required if p.key_control]
    scored_pairs = [p for p in pairs if p.status in ("matched_required", "matched_acceptable", "unexpected")]
    matched = [p for p in pairs if p.status.startswith("matched_")]
    scored_changes = [c for c in changes if c.disposition_correct is not None]
    pair_severity = {requirement: {m: sum(1 for p in matched if p.requirement == requirement and p.severity_match == m)
                                   for m in MATCHES} for requirement in ("required", "acceptable")}
    claim_severity = {s: sum(1 for c in claims if c.status == s) for s in CLAIM_STATUSES}
    excluded_required = [(c, e) for c, e in excluded_expectations if e.requirement == "required"]
    excluded = Excluded(
        disputed_changes=len(disputed_changes), disputed_expectations=len(excluded_expectations),
        required_pairs=len(excluded_required),
        required_key_pairs=sum(1 for _, e in excluded_required if is_key(e.control_id)),
        asserted_pairs=sum(1 for p in pairs if p.status == "excluded_disputed"),
    )

    def tally(errors: list[str]) -> dict[str, int]:
        return {code: errors.count(code) for code in sorted(set(errors))}

    reasons = []
    if any("missing_required_key" in p.errors for p in pairs):
        reasons.append("missing_required_key_pair")
    if any(p.key_control and p.status == "matched_required" and "severity_under" in p.errors for p in pairs):
        reasons.append("key_pair_under_rated")
    return AssessmentScore(
        rubric_version=RUBRIC_VERSION, reference_id=reference.reference_id, reference_version=reference.version,
        reference_status=reference.status, completeness=assessment.completeness, produced_by=assessment.produced_by,
        pairs=tuple(pairs), changes=tuple(changes), claims=tuple(claims),
        key_required_recall=Ratio(sum(p.status == "matched_required" for p in key_required), len(key_required)),
        required_recall=Ratio(sum(p.status == "matched_required" for p in required), len(required)),
        pair_precision=Ratio(len(matched), len(scored_pairs)),
        disposition_accuracy=Ratio(sum(bool(c.disposition_correct) for c in scored_changes), len(scored_changes)),
        pair_severity=pair_severity, claim_severity=claim_severity,
        under_policy_rule=sum(1 for p in matched if p.severity_match == "under" and p.severity_basis == "policy_rule"
                              and not p.alternative_severities),
        excluded=excluded, pair_errors=tally([e for p in pairs for e in p.errors]),
        change_errors=tally([e for c in changes for e in c.errors]), materially_wrong_reasons=tuple(reasons),
    )


def inferred_review_decision(run_outcome: str, score: AssessmentScore | None) -> str:
    """What the evaluation rubric (not a person) expects a careful Risk reviewer to do with a run.

    * ``not_reviewable``: the run did not produce a completed assessment, so the workflow sends
      it to ``risk_consultation_failed`` for a human retry or a manual assessment;
    * ``return_for_revision``: completed but materially wrong;
    * ``accept_after_corrections``: completed, not materially wrong, with other layer-2 errors;
    * ``accept_as_is``: completed with no layer-2 errors on the scored items.
    """
    if run_outcome != "completed" or score is None:
        return "not_reviewable"
    if score.materially_wrong:
        return "return_for_revision"
    if any(code not in INFORMATIONAL for code in [*score.pair_errors, *score.change_errors]):
        return "accept_after_corrections"
    return "accept_as_is"
