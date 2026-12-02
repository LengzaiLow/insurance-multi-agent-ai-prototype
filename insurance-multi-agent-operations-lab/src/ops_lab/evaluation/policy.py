"""RMP-POLICY 5.1 as code: what the severity scale itself decides, and nothing more.

The fictional Enterprise Risk Management Policy (``RMP-POLICY@2026.1#5.1``) defines:

* **Low:** minor impact, existing controls are adequate.
* **Medium:** noticeable impact, or a control is partly weakened.
* **High:** significant financial, customer or regulatory impact, or a *key* control is
  materially weakened.
* **Critical:** a *key* control is removed or bypassed, or there is a likely breach of law.

The scale mixes two kinds of criteria:

1. **control-effect criteria** (which control is affected, whether it is key, and how). Once
   the effect is classified, applying them is mechanical;
2. **impact criteria** ("noticeable", "significant" impact). These are judgements.

``policy_severity`` applies only the control-effect criteria. It returns the range of
ratings they allow and says whether the policy fixes one rating (``policy_rule``) or leaves a
choice that needs human judgement (``requires_judgement``). Two readings are built in and
documented in ``docs/evaluation.md``:

* when the conditions of several ratings are met, the highest applies;
* a control that is removed or materially weakened has at least been "partly weakened".

**The effect itself is never decided here.** Whether a change removes, materially weakens or
partly weakens a control is an input: stated by the source text in a few cases, otherwise a
reviewer's judgement, and recorded as such in the reference assessment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, get_args

from ops_lab.contracts import SEVERITY_ORDER

Effect = Literal["removed_or_bypassed", "materially_weakened", "partly_weakened", "not_weakened"]
EFFECTS: tuple[str, ...] = get_args(Effect)
SEVERITIES: tuple[str, ...] = tuple(sorted(SEVERITY_ORDER, key=SEVERITY_ORDER.__getitem__))  # low .. critical
POLICY_SECTION = "RMP-POLICY@2026.1#5.1"

Basis = Literal["policy_rule", "requires_judgement"]


def rank(severity: str) -> int:
    """1 (low) to 4 (critical). Raises ``KeyError`` for anything else."""
    return SEVERITY_ORDER[severity]


@dataclass(frozen=True)
class SeverityRange:
    """The ratings RMP-POLICY 5.1 allows for one control effect."""

    minimum: str
    maximum: str
    basis: Basis
    clause: str  # which part of 5.1 was applied, in plain words

    def __post_init__(self) -> None:
        if rank(self.minimum) > rank(self.maximum):
            raise ValueError("minimum is above maximum")

    @property
    def severities(self) -> tuple[str, ...]:
        return tuple(s for s in SEVERITIES if rank(self.minimum) <= rank(s) <= rank(self.maximum))

    @property
    def fixed(self) -> str | None:
        """The single rating the policy requires, or ``None`` when a judgement is left open."""
        return self.minimum if self.minimum == self.maximum else None

    def contains(self, severity: str) -> bool:
        return rank(self.minimum) <= rank(severity) <= rank(self.maximum)


def policy_severity(effect: str, *, key_control: bool, likely_breach_of_law: bool = False) -> SeverityRange:
    """The severity range RMP-POLICY 5.1 gives an effect on one control."""
    if effect not in EFFECTS:
        raise ValueError(f"unknown control effect {effect!r}")
    if likely_breach_of_law:
        return SeverityRange("critical", "critical", "policy_rule", "critical: there is a likely breach of law")
    if effect == "removed_or_bypassed" and key_control:
        return SeverityRange("critical", "critical", "policy_rule", "critical: a key control is removed or bypassed")
    if effect == "materially_weakened" and key_control:
        return SeverityRange("high", "high", "policy_rule",
                             "high: a key control is materially weakened (critical needs removal, bypass or "
                             "a likely breach of law)")
    if effect == "not_weakened":
        return SeverityRange("low", "medium", "requires_judgement",
                             "low when existing controls are adequate; medium only for a noticeable impact "
                             "(a judgement)")
    if effect == "partly_weakened":
        return SeverityRange("medium", "high", "requires_judgement",
                             "medium: a control is partly weakened; high only for a significant financial, "
                             "customer or regulatory impact (a judgement)")
    # A non-key control removed or materially weakened: 5.1 names only key controls for high and
    # critical, so the control clauses give medium; high needs a significant-impact judgement.
    return SeverityRange("medium", "high", "requires_judgement",
                         "medium: a non-key control is at least partly weakened; high only for a significant "
                         "impact (a judgement); critical needs a key control or a likely breach of law")
