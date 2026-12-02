"""Evidence rules applied by the workflow steps to every agent output (M2).

Agents work through a ``KnowledgeSession``. After an agent returns, trusted step code
calls ``check_output_evidence``:

1. every citation must be verified by the session: it exists, is in force, the agent may
   read it, and it was retrieved in *this* step;
2. for risk assessments, every control ID must be an active control in the catalogue;
3. for anything the Risk Agent sends to the Business Agent, no confidential passage may be
   quoted verbatim.

Any problem rejects the output (``StepOutputError``). The engine then records
``step.output_rejected`` and retries within the attempt budget, exactly as for any other
invalid output. Error messages name the citation and the rule, but **never** repeat
confidential text, because they end up in the audit log.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from ops_lab.knowledge import KnowledgeSession, collect_citations
from ops_lab.knowledge.evidence import evidence_problems
from ops_lab.workflows.errors import StepOutputError


def as_of_for(proposal_artifact: Any) -> date:
    """Guidance is applied as it stood when this revision of the proposal was submitted.

    Using the proposal's own timestamp (not "now") keeps all three steps of a revision on the
    same document versions, even if they run on different days or after a restart.
    """
    return date.fromisoformat(str(proposal_artifact.created_at)[:10])


def check_output_evidence(
    session: KnowledgeSession,
    output: Any,
    *,
    check_controls: bool = False,
    guard_confidential: Any | None = None,
) -> tuple[str, ...]:
    """Return the verified citations of ``output``, or raise ``StepOutputError``.

    ``guard_confidential`` is the object whose text leaves the department (usually the whole
    agent result), checked for verbatim quotes of confidential passages. Evidence quotes
    (M3) must be verbatim text of their cited section.
    """
    problems = evidence_problems(session, output, check_controls=check_controls,
                                 guard_confidential=guard_confidential)
    if problems:
        raise StepOutputError("evidence check failed: " + "; ".join(problems))
    return session.verify_citations(collect_citations(output)).verified
