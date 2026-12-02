"""Evidence rules for agent outputs, shared by the agents and the workflow.

The same function serves two callers:

* the **agent** calls it on its own draft, before returning, and feeds the problems back to
  the model as a repair turn;
* the **workflow step** calls it again on whatever the agent returned
  (``workflows.evidence.check_output_evidence``) and rejects the output if any problem
  remains. The agent's self-check is a convenience; the step's check is the control.

Problems are short strings composed by our code from IDs and fixed wording. They are safe
to show the model and safe to log, because they never repeat document text.
"""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel

from ops_lab.knowledge.citations import collect_citations, collect_control_ids, collect_prose, collect_text
from ops_lab.knowledge.session import KnowledgeSession

_WORDS = re.compile(r"[a-z0-9]+")


def normalise_for_quote(text: str) -> str:
    return " ".join(_WORDS.findall(text.lower()))


def collect_quotes(value: Any) -> list[tuple[str, str]]:
    """``(citation_id, quote)`` for every ``EvidenceQuote`` inside a contract."""
    found: list[tuple[str, str]] = []
    if isinstance(value, BaseModel):
        if type(value).__name__ == "EvidenceQuote":
            found.append((value.citation_id, value.quote))  # type: ignore[attr-defined]
        else:
            for name in type(value).model_fields:
                found.extend(collect_quotes(getattr(value, name)))
    elif isinstance(value, (tuple, list)):
        for item in value:
            found.extend(collect_quotes(item))
    return found


def evidence_problems(
    session: KnowledgeSession,
    output: Any,
    *,
    check_controls: bool = False,
    guard_confidential: Any | None = None,
) -> list[str]:
    """Every evidence problem in ``output``. An empty list means it may be accepted."""
    problems: list[str] = []
    report = session.verify_citations(collect_citations(output))
    problems.extend(f"{p.citation_id}: {p.code} ({p.detail})" for p in report.problems)
    if check_controls:
        problems.extend(f"{p.citation_id}: {p.code} ({p.detail})"
                        for p in session.verify_controls(collect_control_ids(output)))
    verified = set(report.verified)
    for citation_id, quote in collect_quotes(output):
        if citation_id not in verified:
            continue  # already reported above
        passage = session.retrieved[citation_id]
        if guard_confidential is not None and passage.classification == "confidential":
            problems.append(f"{citation_id}: confidential_quote (quotes from confidential sections may not be "
                            "shared with another department; cite the section without quoting it)")
        elif len(normalise_for_quote(quote).split()) < 3 or normalise_for_quote(quote) not in normalise_for_quote(
                passage.text):
            problems.append(f"{citation_id}: quote_not_found (the evidence quote is not verbatim text of this "
                            "section; copy a sentence exactly or remove the quote)")
    if guard_confidential is not None:
        texts = list(collect_text(guard_confidential))
        quoted = {citation_id for citation_id, _ in session.confidential_leaks(texts)}
        problems.extend(f"{citation_id}: confidential_disclosure (the output quotes this confidential section "
                        "verbatim; text not repeated here)" for citation_id in sorted(quoted))
        problems.extend(f"{citation_id}: confidential_disclosure (the output repeats a figure that appears only in "
                        "this confidential section; describe the control without the figure)"
                        for citation_id in session.confidential_figures(collect_prose(guard_confidential))
                        if citation_id not in quoted)
    return problems
