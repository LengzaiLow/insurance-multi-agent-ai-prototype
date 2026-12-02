"""Versioned reference assessments and the evaluation manifest.

A reference assessment says, for each change in one proposal, what a careful Risk reviewer
should conclude: whether a finding is required, which controls are affected and how, what
severity RMP-POLICY 5.1 then allows, and the source sections and quotations that justify it.

**Where references come from.** They are drafted from the fictional policy corpus, never from
model output, and reviewed by the project owner. That approval is a project review, not a
professional insurance or regulatory validation. A reference stays ``draft`` until approved,
and results scored against a draft are labelled provisional.

**What a reference does not claim.**

* An item the reviewer disputes is marked ``disputed`` and is left out of the scores. It is
  never silently treated as ground truth.
* Severity is not free text. ``acceptable_severities`` must lie inside the range RMP-POLICY 5.1
  gives the stated effect (``policy.policy_severity``). Where the policy leaves a choice, the
  narrowing is recorded as a reviewer judgement.
* The control *effect* is marked ``stated_in_source`` only when a cited section says it
  outright; otherwise it is ``reviewer_judgement``.
* Where the written policy supports more than one reading, an expectation may list
  **alternative readings**, each with its own effect, severity band, rationale and source
  support. Scores report exact matches and alternative matches separately. An effect stated
  outright in the source admits no alternative, and the readings together may never accept
  every severity.

**Date and policy versions.** A reference is written for one evaluation date (``as_of``) and
records the version of every document in force on it (``policy_versions``). Runs are scored
against it only when the same versions were in force on their own date; the corpus has
approved future versions (RCS-IDV 2027.1 from 1 January 2027) that would change the answer.

**Isolation.** References live in ``data/evaluation/``, outside ``data/knowledge/``, so the
knowledge base (and so every agent) can never load them. The experiment runner never imports
this module (a structural test).

Problems are reported with stable codes (``ReferenceProblem.code``); tests assert on codes.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PositiveInt, StringConstraints, ValidationError

from ops_lab.contracts.artifacts import ProcessChangeProposal, Severity
from ops_lab.contracts.base import ChangeId, CitationId, ControlId, Sha256Hex
from ops_lab.errors import ControlledError
from ops_lab.evaluation.policy import SEVERITIES as SEVERITY_LEVELS
from ops_lab.evaluation.policy import Effect, SeverityRange, policy_severity, rank
from ops_lab.knowledge.evidence import normalise_for_quote

SCHEMA_VERSION = "1"

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Quote = Annotated[str, StringConstraints(strip_whitespace=True, min_length=12, max_length=600)]
ProposalId = Annotated[str, StringConstraints(pattern=r"^PRP-[0-9]{4}$")]
ReferenceId = Annotated[str, StringConstraints(pattern=r"^REF-PRP-[0-9]{4}$")]


class _Data(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SourceSupport(_Data):
    """A section relied on, with a verbatim quotation (none for confidential sections)."""

    citation_id: CitationId
    quote: Quote | None = None


class AlternativeReading(_Data):
    """Another defensible reading of the same control's effect, justified on its own."""

    effect: Effect
    likely_breach_of_law: bool = False
    breach_support: tuple[SourceSupport, ...] = ()
    acceptable_severities: tuple[Severity, ...] | None = None  # None: the whole RMP 5.1 range for the effect
    support: tuple[SourceSupport, ...] = Field(min_length=1, max_length=6)
    rationale: Text


class ExpectedControl(_Data):
    control_id: ControlId
    requirement: Literal["required", "acceptable"]  # acceptable: citing it is not an error, omitting it is not either
    effect: Effect
    effect_basis: Literal["stated_in_source", "reviewer_judgement"]
    likely_breach_of_law: bool = False
    breach_support: tuple[SourceSupport, ...] = ()
    acceptable_severities: tuple[Severity, ...] | None = None  # None: the whole RMP 5.1 range for the effect
    support: tuple[SourceSupport, ...] = Field(min_length=1, max_length=6)
    rationale: Text
    alternatives: tuple[AlternativeReading, ...] = Field(default=(), max_length=3)
    disputed: bool = False
    note: Text | None = None  # uncertainty a human should weigh


class RejectedControl(_Data):
    """A superficially related control that does not apply to the change, and why."""

    control_id: ControlId
    reason: Text
    support: tuple[SourceSupport, ...] = ()


class ChangeExpectation(_Data):
    change_id: ChangeId
    business_implication: Text
    disposition: Literal["finding_required", "no_finding", "either"]  # either: excluded from disposition scores
    expected_controls: tuple[ExpectedControl, ...] = ()
    not_applicable: tuple[RejectedControl, ...] = ()
    no_finding_support: tuple[SourceSupport, ...] = ()
    rationale: Text
    uncertainty: Text | None = None
    disputed: bool = False


class ChangelogEntry(_Data):
    version: PositiveInt
    on: date
    note: Text


class ReferenceAssessment(_Data):
    schema_version: Literal["1"]
    reference_id: ReferenceId
    version: PositiveInt
    proposal_id: ProposalId
    proposal_sha256: Sha256Hex
    as_of: date
    corpus_sha256: Sha256Hex
    status: Literal["draft", "approved"]
    authored_by: Text
    authoring_basis: Text
    reviewed_by: Text | None = None
    approved_on: date | None = None
    approval_scope: Text | None = None
    # Document ID -> version in force on as_of: what the expectations were written against.
    policy_versions: dict[str, str] | None = None
    changelog: tuple[ChangelogEntry, ...] = Field(min_length=1)
    changes: tuple[ChangeExpectation, ...] = Field(min_length=1, max_length=10)

    def change(self, change_id: str) -> ChangeExpectation | None:
        return next((c for c in self.changes if c.change_id == change_id), None)


# ---------------------------------------------------------------------- problems


@dataclass(frozen=True)
class ReferenceProblem:
    code: str
    where: str
    detail: str

    def __str__(self) -> str:
        return f"{self.where}: {self.code} ({self.detail})"


class ReferenceInvalid(ControlledError):
    def __init__(self, source: str, problems: Iterable[ReferenceProblem]) -> None:
        self.problems = tuple(problems)
        codes = ", ".join(sorted({p.code for p in self.problems}))
        super().__init__(f"{source} is not a valid reference ({codes})")


def policy_versions_in_force(kb: Any, as_of: date) -> dict[str, str]:
    """Document ID -> the version in force on ``as_of`` (documents not yet in force are absent)."""
    return {document.doc_id: document.version for document in kb.effective_documents(as_of)}


def policy_version_differences(found: dict[str, str], expected: dict[str, str]) -> list[str]:
    return [f"{doc_id} {found.get(doc_id, 'not in force')} instead of {expected.get(doc_id, 'not in force')}"
            for doc_id in sorted(set(found) | set(expected)) if found.get(doc_id) != expected.get(doc_id)]


def control_severity_range(control: ExpectedControl, *, key_control: bool) -> SeverityRange:
    """The RMP 5.1 range for this expectation, before any reviewer narrowing."""
    return policy_severity(control.effect, key_control=key_control, likely_breach_of_law=control.likely_breach_of_law)


@dataclass(frozen=True)
class ExpectedSeverity:
    severities: tuple[str, ...]  # acceptable ratings, contiguous, low to high
    policy: SeverityRange
    basis: Literal["policy_rule", "reviewer_judgement"]  # did the policy alone fix this band?

    @property
    def minimum(self) -> str:
        return self.severities[0]

    @property
    def maximum(self) -> str:
        return self.severities[-1]


def expected_severity(control: ExpectedControl, *, key_control: bool) -> ExpectedSeverity:
    policy = control_severity_range(control, key_control=key_control)
    chosen = tuple(sorted(control.acceptable_severities or policy.severities, key=rank))
    basis = "policy_rule" if policy.fixed is not None and chosen == policy.severities else "reviewer_judgement"
    return ExpectedSeverity(chosen, policy, basis)


@dataclass(frozen=True)
class SeverityReading:
    """One way of reading an expectation: its effect and the severities it allows."""

    kind: Literal["primary", "alternative"]
    effect: str
    severities: tuple[str, ...]
    policy: SeverityRange
    basis: Literal["policy_rule", "reviewer_judgement"]


def severity_readings(control: ExpectedControl, *, key_control: bool) -> tuple[SeverityReading, ...]:
    """The primary reading first, then each documented alternative."""
    primary = expected_severity(control, key_control=key_control)
    readings = [SeverityReading("primary", control.effect, primary.severities, primary.policy, primary.basis)]
    for alternative in control.alternatives:
        policy = policy_severity(alternative.effect, key_control=key_control,
                                 likely_breach_of_law=alternative.likely_breach_of_law)
        chosen = tuple(sorted(alternative.acceptable_severities or policy.severities, key=rank))
        readings.append(SeverityReading("alternative", alternative.effect, chosen, policy, "reviewer_judgement"))
    return tuple(readings)


def _support_items(reference: ReferenceAssessment) -> list[tuple[str, SourceSupport]]:
    items: list[tuple[str, SourceSupport]] = []
    for change in reference.changes:
        for control in change.expected_controls:
            where = f"{change.change_id}.{control.control_id}"
            items += [(where, s) for s in control.support] + [(f"{where}.breach", s) for s in control.breach_support]
            for number, alternative in enumerate(control.alternatives, start=1):
                items += [(f"{where}.alt{number}", s) for s in alternative.support]
                items += [(f"{where}.alt{number}.breach", s) for s in alternative.breach_support]
        for rejected in change.not_applicable:
            items += [(f"{change.change_id}.not_applicable.{rejected.control_id}", s) for s in rejected.support]
        items += [(f"{change.change_id}.no_finding_support", s) for s in change.no_finding_support]
    return items


def reference_problems(
    reference: ReferenceAssessment,
    *,
    controls: dict[str, Any],
    kb: Any | None = None,
    proposal: ProcessChangeProposal | None = None,
    proposal_sha256: str | None = None,
) -> list[ReferenceProblem]:
    """Every rule a reference breaks. ``controls`` maps control ID to a catalogue entry.

    With ``kb`` (a ``KnowledgeBase``) the cited sections, quotations and corpus hash are
    checked; with ``proposal`` the change IDs are checked against the proposal.
    """
    problems: list[ReferenceProblem] = []

    def add(code: str, where: str, detail: str) -> None:
        problems.append(ReferenceProblem(code, where, detail))

    def check_band(where: str, policy: SeverityRange, chosen: tuple[str, ...] | None) -> None:
        if chosen is None:
            return
        ranks = sorted(rank(s) for s in chosen)
        if not chosen or len(set(ranks)) != len(ranks) or ranks != list(range(ranks[0], ranks[0] + len(ranks))):
            add("severity_not_contiguous", where, "acceptable severities must be distinct and adjacent")
        if any(not policy.contains(s) for s in chosen):
            add("severity_outside_policy", where,
                f"RMP-POLICY 5.1 allows {'-'.join((policy.minimum, policy.maximum))} for this effect")

    if reference.status == "approved" and not (reference.reviewed_by and reference.approved_on
                                               and reference.approval_scope):
        add("approval_incomplete", "header", "an approved reference needs reviewed_by, approved_on and approval_scope")
    if reference.reference_id != f"REF-{reference.proposal_id}":
        add("reference_id_mismatch", "header", "reference_id must be REF-<proposal_id>")
    if max(entry.version for entry in reference.changelog) != reference.version:
        add("changelog_version", "header", "the changelog must record the current version")

    seen_changes: set[str] = set()
    for change in reference.changes:
        cid = change.change_id
        if cid in seen_changes:
            add("duplicate_change", cid, "each change appears once")
        seen_changes.add(cid)
        listed = [c.control_id for c in change.expected_controls] + [c.control_id for c in change.not_applicable]
        for control_id in sorted({c for c in listed if listed.count(c) > 1}):
            add("control_listed_twice", f"{cid}.{control_id}", "a control is expected or not applicable, once")
        for control_id in listed:
            entry = controls.get(control_id)
            if entry is None:
                add("unknown_control", f"{cid}.{control_id}", "not in the control catalogue")
            elif entry.status != "active":
                add("retired_control", f"{cid}.{control_id}", "a retired control cannot be expected or rejected")
        required = [c for c in change.expected_controls if c.requirement == "required"]
        if change.disposition == "finding_required" and not required:
            add("disposition_requires_control", cid, "finding_required needs at least one required control")
        if change.disposition == "no_finding":
            if change.expected_controls:
                add("no_finding_has_controls", cid, "a no_finding change expects no controls")
            if not change.no_finding_support:
                add("no_finding_without_support", cid, "a no_finding conclusion needs cited support")
        if change.disposition == "either" and required:
            add("either_has_required_control", cid, "an 'either' change can only list acceptable controls")
        if (change.disputed or change.disposition == "either") and not change.uncertainty:
            add("uncertainty_missing", cid, "disputed and 'either' changes must explain the uncertainty")
        for control in change.expected_controls:
            where = f"{cid}.{control.control_id}"
            if control.disputed and not control.note:
                add("disputed_without_note", where, "a disputed expectation must say what is disputed")
            if control.requirement == "required" and control.effect == "not_weakened":
                add("required_not_weakened", where, "a required control must be affected by the change")
            if control.likely_breach_of_law and not control.breach_support:
                add("breach_without_support", where, "a likely breach of law must cite its source")
            if control.alternatives and control.effect_basis == "stated_in_source":
                add("alternative_on_source_effect", where, "a cited section states the effect; no alternative applies")
            entry = controls.get(control.control_id)
            if entry is None or entry.status != "active":
                continue
            check_band(where, control_severity_range(control, key_control=entry.key_control),
                       control.acceptable_severities)
            readings = severity_readings(control, key_control=entry.key_control)
            for number, alternative in enumerate(control.alternatives, start=1):
                alt_where = f"{where}.alt{number}"
                if alternative.likely_breach_of_law and not alternative.breach_support:
                    add("breach_without_support", alt_where, "a likely breach of law must cite its source")
                check_band(alt_where, readings[number].policy, alternative.acceptable_severities)
                if readings[number].severities == readings[0].severities:
                    add("alternative_duplicates_primary", alt_where, "an alternative must allow different severities")
            if len({s for r in readings for s in r.severities}) == len(SEVERITY_LEVELS):
                add("alternatives_accept_everything", where, "the readings together may not accept every severity")

    if proposal is not None:
        proposal_ids = set(proposal.change_ids)
        for cid in sorted(seen_changes - proposal_ids):
            add("change_not_in_proposal", cid, "the proposal has no such change")
        for cid in sorted(proposal_ids - seen_changes):
            add("change_missing", cid, "every proposed change needs an expectation")
    if proposal_sha256 is not None and proposal_sha256 != reference.proposal_sha256:
        add("proposal_sha_mismatch", "header", "the proposal file changed since the reference was written")

    if kb is not None:
        if kb.corpus_sha256 != reference.corpus_sha256:
            add("corpus_changed", "header", "the knowledge base changed; the reference must be re-reviewed")
        in_force = policy_versions_in_force(kb, reference.as_of)
        if reference.policy_versions is None:
            add("policy_versions_missing", "header", f"record the document versions in force on {reference.as_of}")
        elif reference.policy_versions != in_force:
            add("policy_versions_mismatch", "header",
                "; ".join(policy_version_differences(reference.policy_versions, in_force))[:300])
        for where, support in _support_items(reference):
            found = kb.lookup(support.citation_id)
            if found is None:
                add("unknown_section", where, f"{support.citation_id} is not a section of the knowledge base")
                continue
            document, section = found
            if not document.is_effective(reference.as_of):
                add("section_not_in_force", where, f"{support.citation_id} is not in force on {reference.as_of}")
            confidential = document.entry.classification == "confidential"
            if support.quote is None:
                if not confidential:
                    add("quote_missing", where, f"quote the section relied on in {support.citation_id}")
            elif confidential:
                add("confidential_quote", where, f"{support.citation_id} is confidential; cite it without quoting")
            elif normalise_for_quote(support.quote) not in normalise_for_quote(section.text):
                add("quote_not_in_section", where, f"the quotation is not verbatim text of {support.citation_id}")
    return problems


# ---------------------------------------------------------------------- loading


def file_sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _schema_problems(exc: ValidationError) -> list[ReferenceProblem]:
    return [ReferenceProblem("schema", ".".join(str(p) for p in e["loc"]) or "document", e["msg"])
            for e in exc.errors(include_input=False, include_url=False)][:20]


def parse_reference(text: str, *, source: str = "reference") -> ReferenceAssessment:
    try:
        return ReferenceAssessment.model_validate_json(text)
    except ValidationError as exc:
        raise ReferenceInvalid(source, _schema_problems(exc)) from None


@dataclass(frozen=True)
class LoadedReference:
    reference: ReferenceAssessment
    path: Path
    sha256: str  # of the file bytes: results record it, and compare only within one reference version


def load_reference(
    path: Path, *, controls: dict[str, Any], kb: Any | None = None, proposal_path: Path | None = None,
) -> LoadedReference:
    """Parse and check a reference file; raise ``ReferenceInvalid`` listing every problem."""
    path = Path(path)
    reference = parse_reference(path.read_text(encoding="utf-8"), source=path.name)
    proposal = proposal_sha = None
    if proposal_path is not None:
        proposal = ProcessChangeProposal.model_validate_json(Path(proposal_path).read_text(encoding="utf-8"))
        proposal_sha = file_sha256(proposal_path)
    problems = reference_problems(reference, controls=controls, kb=kb, proposal=proposal, proposal_sha256=proposal_sha)
    if problems:
        raise ReferenceInvalid(path.name, problems)
    return LoadedReference(reference, path, file_sha256(path))


# ---------------------------------------------------------------------- manifest


class ManifestCase(_Data):
    proposal_id: ProposalId
    proposal_path: Text  # relative to the manifest's folder
    proposal_sha256: Sha256Hex
    reference_path: Text
    reference_sha256: Sha256Hex
    purpose: Text  # what the case is meant to exercise


class SplitManifest(_Data):
    """One split, versioned on its own. Held-out cases are frozen before any agent change."""

    version: PositiveInt
    frozen_on: date | None = None
    note: Text
    cases: tuple[ManifestCase, ...] = ()


class EvaluationManifest(_Data):
    schema_version: Literal["1"]
    dev: SplitManifest
    held_out: SplitManifest
    changelog: tuple[ChangelogEntry, ...] = Field(min_length=1)

    def cases(self) -> list[tuple[str, ManifestCase]]:
        return [("dev", c) for c in self.dev.cases] + [("held_out", c) for c in self.held_out.cases]


def manifest_problems(manifest: EvaluationManifest, *, root: Path | None = None) -> list[ReferenceProblem]:
    """Split and integrity rules. With ``root`` (the manifest's folder) file hashes are checked."""
    problems: list[ReferenceProblem] = []
    dev_ids = [c.proposal_id for c in manifest.dev.cases]
    held_ids = [c.proposal_id for c in manifest.held_out.cases]
    for pid in sorted(set(dev_ids) & set(held_ids)):
        problems.append(ReferenceProblem("case_in_both_splits", pid, "a proposal belongs to one split only"))
    for ids in (dev_ids, held_ids):
        for pid in sorted({p for p in ids if ids.count(p) > 1}):
            problems.append(ReferenceProblem("duplicate_case", pid, "a proposal is listed once per split"))
    if manifest.held_out.cases and manifest.held_out.frozen_on is None:
        problems.append(ReferenceProblem("held_out_not_frozen", "held_out", "held-out cases need a frozen_on date"))
    if root is not None:
        for split, case in manifest.cases():
            for label, relative, expected in (("proposal", case.proposal_path, case.proposal_sha256),
                                              ("reference", case.reference_path, case.reference_sha256)):
                path = (root / relative).resolve()
                if not path.is_file():
                    problems.append(ReferenceProblem("manifest_file_missing", f"{split}.{case.proposal_id}.{label}",
                                                     f"{relative} does not exist"))
                elif file_sha256(path) != expected:
                    problems.append(ReferenceProblem("manifest_hash_mismatch", f"{split}.{case.proposal_id}.{label}",
                                                     f"{relative} changed since the manifest was written"))
    return problems


def load_manifest(path: Path, *, verify_files: bool = True) -> EvaluationManifest:
    path = Path(path)
    try:
        manifest = EvaluationManifest.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except ValidationError as exc:
        raise ReferenceInvalid(path.name, _schema_problems(exc)) from None
    problems = manifest_problems(manifest, root=path.parent if verify_files else None)
    if problems:
        raise ReferenceInvalid(path.name, problems)
    return manifest
