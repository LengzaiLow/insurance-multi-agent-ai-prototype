"""Stable finding keys in Risk drafts, and a conservative identity guard across repair drafts (M7).

The model gives every draft finding a short key (``F1``, ``F2``, ...). Answers cite those keys,
never list positions, so removing, adding or reordering findings cannot silently re-target an
answer. Code maps keys to the stored ``RF-n`` identifiers in draft order.

Within one Risk run a key must keep meaning the same finding across repair drafts. Code cannot
prove that two drafts describe the same risk, so the guard is conservative. A key that reappears
is accepted only when the finding:

* still concerns at least one of the same changes (necessary; never sufficient on its own,
  because one change can have several different findings); and
* keeps a similar title (Jaccard word similarity of at least 0.5); or, when the title was
  reworded more than that, keeps both a similar description and at least one of its controls.

Controls alone never establish identity, because two different risks on one change often share
a control. Similarity uses Jaccard (shared words over all words), which is stricter than an
overlap ratio: generic wording ("may weaken fraud detection for theft claims", "poor customer
experience") is shared by different findings. A finding that changes its subject must take a new
key, and answers must cite the new key. The guard compares each key with the last draft in which
it passed, so gradual corrections across repairs are allowed. The thresholds are heuristics,
checked against the recorded dev repair drafts, not proof of identity.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass

KEY_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,15}")
SIMILAR = 0.5  # Jaccard word similarity for "a similar title" or "a similar description"
_STOP = frozenset({
    "about", "after", "also", "been", "before", "being", "between", "could", "does", "each", "from", "have",
    "into", "less", "more", "only", "other", "over", "should", "such", "than", "that", "their", "them", "then",
    "there", "these", "they", "this", "those", "under", "when", "where", "which", "while", "will", "with",
    "without", "would", "claim", "claims", "change", "changes", "control", "controls", "finding", "findings",
    "risk", "risks", "proposal", "proposed",
})


# Repair messages that ask the model to split, remove or re-key findings end with a key ledger:
# what each key means so far, and an unused key for a new finding. Problem codes are computed
# from the text before this marker, so the ledger (model titles included) never changes a code.
LEDGER_MARKER = "Keys in use:"
_LEDGER_ENTRIES = 12


def valid_key(key: str) -> bool:
    return bool(KEY_PATTERN.fullmatch(key))


def _words(text: str) -> frozenset[str]:
    return frozenset(w for w in re.findall(r"[a-z]{4,}", text.lower()) if w not in _STOP)


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


@dataclass(frozen=True)
class FindingSignature:
    """What a key meant in a draft: enough to recognise the same finding after a correction."""

    title: str
    changes: frozenset[str]
    controls: frozenset[str]
    title_words: frozenset[str]
    description_words: frozenset[str]

    def describe(self) -> str:
        return (f"'{self.title[:60]}' on {', '.join(sorted(self.changes)) or 'no change'}"
                f" with {', '.join(sorted(self.controls)) or 'no control'}")


def signature(title: str, description: str, changes: Iterable[str], controls: Iterable[str]) -> FindingSignature:
    return FindingSignature(title=title, changes=frozenset(changes), controls=frozenset(controls),
                            title_words=_words(title), description_words=_words(description))


def key_ledger(history: dict[str, FindingSignature], draft_keys: Iterable[str],
               screen: Callable[[str], str] = lambda title: title, retire: dict[str, str] | None = None,
               current: Iterable[str] | None = None) -> str:
    """The concrete mapping a repair should preserve, built from the run's key history (never examples).

    ``screen`` decides whether a title (untrusted model text from any earlier draft) may be repeated.
    ``current`` names the keys whose finding in this draft still has its history meaning (every draft key
    when omitted), and ``retire`` the keys whose findings this repair asks to remove ("remove") or to
    correct or remove ("pending"). Only current keys that are not retiring are listed as keys to keep;
    every other key in the history (a finding no longer in this draft, or a key this draft gave to a
    different finding) is listed as reserved for its earlier finding. So the ledger never asks the model
    to keep a finding that a repair asks it to remove, in this repair or a later one.
    """
    retire = retire or {}
    draft_keys = list(draft_keys)
    current = set(draft_keys if current is None else current)
    kept = [key for key in history if key in current and key not in retire][:_LEDGER_ENTRIES]
    reserved = [key for key in history if key not in current and key not in retire][:_LEDGER_ENTRIES - len(kept)]
    used = set(history) | set(draft_keys)
    number = 1
    while f"F{number}" in used:
        number += 1

    def entries(keys: list[str]) -> str:
        return "; ".join(f"{key} = '{screen(history[key].title)[:40].rstrip()}' ({', '.join(sorted(history[key].changes))})"
                         for key in keys)

    if kept:
        text = (f"{LEDGER_MARKER} {entries(kept)}. Keep each of these keys with its finding (the continuing part of a "
                f"split keeps its key), give each new finding an unused key such as F{number}, and never renumber")
    else:
        text = f"{LEDGER_MARKER} no key to keep. Give each new finding an unused key such as F{number}"
    removed = sorted(key for key, kind in retire.items() if kind == "remove")
    pending = sorted(key for key, kind in retire.items() if kind == "pending")
    if removed:
        text += f". Retire {_listed(removed)}: never reuse {_them(removed)} for another finding"
    if pending:
        verb = "stays" if len(pending) == 1 else "stay"
        text += f". {_listed(pending)} {verb} only if corrected as asked above; if removed, never reuse {_them(pending)}"
    if reserved:
        text += f". Reserved for earlier findings, never to be reused for another finding: {entries(reserved)}"
    return text


def _listed(keys: list[str]) -> str:
    return ", ".join(keys)


def _them(keys: list[str]) -> str:
    return "it" if len(keys) == 1 else "them"


def same_finding(before: FindingSignature, after: FindingSignature) -> bool:
    """Whether ``after`` can be a correction of ``before`` (conservative; never proof of identity)."""
    if not before.changes & after.changes:
        return False
    if _jaccard(before.title_words, after.title_words) >= SIMILAR:
        return True
    return (_jaccard(before.description_words, after.description_words) >= SIMILAR
            and bool(before.controls & after.controls))
