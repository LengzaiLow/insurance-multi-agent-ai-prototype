"""Plain-English explanations of every refusal code, for people learning the system.

The services refuse with a stable ``code`` (see ``docs/workflow-engine.md``). Front ends show
the code, the service's own message, and the explanation below: what the rule is, why it
exists, and what the person can do next. A unit test checks that every code raised anywhere
in ``ops_lab`` has an entry here.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Explanation:
    rule: str  # what was checked
    why: str  # why the lab has this rule
    next_step: str  # what the person can do


_E = Explanation

EXPLANATIONS: dict[str, Explanation] = {
    # ------------------------------------------------------------------ approval service
    "invalid_checkpoint": _E(
        "The checkpoint name is not part of this workflow.",
        "Only the two human checkpoints in the workflow definition can be decided.",
        "Use --checkpoint risk_review or --checkpoint business_decision.",
    ),
    "not_human": _E(
        "Only a human member of staff can make an approval decision.",
        "Agents write content; they never approve, accept risk or decide.",
        "Act as a person from 'opslab staff'.",
    ),
    "unknown_staff": _E(
        "The staff ID is not in the fictional staff directory.",
        "Decisions are checked against the roles recorded in data/staff.json.",
        "Run 'opslab staff' and pick an existing person.",
    ),
    "inactive_staff": _E(
        "This person is marked inactive (for example on leave).",
        "Only active staff may act on workflows.",
        "Act as an active person with the right role.",
    ),
    "unknown_workflow": _E(
        "No workflow has this ID.",
        "Actions always name an existing workflow.",
        "Run 'opslab list' to see the workflow IDs.",
    ),
    "integrity_failure": _E(
        "The workflow failed integrity verification (audit chain, hashes or state replay).",
        "Nobody may act on records that may have been tampered with.",
        "Run 'opslab verify <workflow>' to see the problems. Restore the database from a trusted copy.",
    ),
    "already_decided": _E(
        "This checkpoint has already been decided for the current revision.",
        "Each checkpoint takes exactly one decision per revision, and decisions are never edited.",
        "Run 'opslab show <workflow>' to see the recorded decision.",
    ),
    "wrong_state": _E(
        "The workflow is not waiting at this checkpoint right now.",
        "A decision is only valid while the workflow waits for it, and the business decision needs a "
        "risk acceptance first.",
        "Run 'opslab show <workflow>' to see where it is and who acts next.",
    ),
    "missing_role": _E(
        "The person you are acting as does not hold the role this action needs.",
        "Each department is accountable for its own decisions: Risk Reviewers review risk, Business "
        "Approvers make the business decision, Business Managers submit.",
        "Run 'opslab staff' and act as someone with the required role.",
    ),
    "submitter_conflict": _E(
        "The person who submitted the proposal cannot decide on it.",
        "Segregation of duties: nobody approves their own proposal.",
        "Act as a different person with the required role.",
    ),
    "same_reviewer_conflict": _E(
        "The Risk Officer who signed off cannot also make the business decision.",
        "Segregation of duties: the two checkpoints need two different people, even if one person holds "
        "both roles.",
        "Act as a different Business Approver.",
    ),
    "invalid_decision": _E(
        "That decision is not available at this checkpoint.",
        "Risk review: accept, accept_with_conditions, return_for_revision. Business decision: approve, "
        "reject, return_for_revision.",
        "Choose one of the decisions listed for the checkpoint.",
    ),
    "missing_rationale": _E(
        "A rationale of at least 10 characters is required.",
        "Every human decision records why it was made, for the audit trail.",
        "Add --rationale \"...\" explaining the decision.",
    ),
    "missing_conditions": _E(
        "accept_with_conditions needs at least one condition.",
        "Conditions are recorded and passed to the Business Approver with the package.",
        "Add one or more --condition \"...\" options.",
    ),
    "unexpected_conditions": _E(
        "Conditions can only be recorded with accept_with_conditions.",
        "A plain accept, approve, reject or return has no conditions, so none are silently dropped.",
        "Remove the --condition options or use --decision accept_with_conditions.",
    ),
    "no_open_request": _E(
        "No approval request is open for this checkpoint.",
        "A human can only decide on a package that the workflow has sent for review.",
        "Run 'opslab show <workflow>' to see the current state.",
    ),
    "stale_package": _E(
        "The package hash you gave is not the package now awaiting this decision.",
        "A decision is tied to the exact SHA-256 of what the person reviewed. If anything changed (a new "
        "revision, a new consultation) the old review no longer counts.",
        "Run 'opslab review <workflow>' again, read the current package, and use the hash it shows.",
    ),
    "consultation_not_completed": _E(
        "The risk review package does not rest on a completed risk consultation with a complete assessment.",
        "An incomplete or failed consultation can never be accepted as if it were complete.",
        "Run 'opslab findings <workflow>' to see what is missing. A Risk Reviewer or AI Operator can retry "
        "the consultation from risk_consultation_failed.",
    ),
    "evidence_not_verified": _E(
        "The risk assessment cites passages that its own retrieval record does not contain.",
        "Every citation must be a passage the Risk Agent actually retrieved in that step.",
        "Run 'opslab evidence <workflow>' and 'opslab verify <workflow>'.",
    ),
    "package_mismatch": _E(
        "The decision package does not carry this revision's risk acceptance.",
        "The Business Approver must see exactly the risk decision that was recorded.",
        "Run 'opslab verify <workflow>'.",
    ),
    # ------------------------------------------------------------------ workflow service
    "transition_not_defined": _E(
        "That action is not possible from the workflow's current state.",
        "Workflows only move along the transitions in their definition.",
        "Run 'opslab show <workflow>' to see the actions available now.",
    ),
    "agent_cannot_change_state": _E(
        "Agents may never change a workflow's state.",
        "The LLM writes content; code and humans decide where the workflow goes.",
        "Act as a human member of staff.",
    ),
    "system_only": _E(
        "Only the orchestrator (the runner) takes this transition.",
        "Automated steps advance from their outcome, never on request.",
        "Run 'opslab run'.",
    ),
    "human_only": _E(
        "This action needs a human member of staff.",
        "Humans retry, resubmit, withdraw and decide.",
        "Act as a person from 'opslab staff'.",
    ),
    "submitter_only": _E(
        "Only the person who submitted the proposal may do this.",
        "Submitting, resubmitting and withdrawing belong to the proposal's owner.",
        "Act as the submitter shown by 'opslab show <workflow>'.",
    ),
    "approval_required": _E(
        "This transition needs a recorded human approval.",
        "Gates are only passed through the Approval Service.",
        "Use 'opslab decide'.",
    ),
    "approval_mismatch": _E(
        "The recorded approval does not authorise this transition.",
        "A gate transition must match its approval's checkpoint, decision, revision and decider.",
        "Run 'opslab verify <workflow>'.",
    ),
    "submitter_mismatch": _E(
        "A revised proposal must name the original submitter.",
        "A resubmission continues the same proposal; it cannot change its owner.",
        "Set submitted_by in the file to the original submitter, or leave it out.",
    ),
}

_GENERIC = Explanation(
    "The service refused the action.",
    "Every refusal is recorded in the audit log.",
    "Run 'opslab show <workflow>' and 'opslab audit <workflow>' for details.",
)


def explain(code: str) -> Explanation:
    return EXPLANATIONS.get(code, _GENERIC)


# ---------------------------------------------------------------------- workflow states (M5)

STATE_EXPLANATIONS: dict[str, str] = {
    "business_analysis": "The Business Operations Agent analyses the proposal when the runner runs. No human action "
                         "is needed yet.",
    "risk_consultation": "The mandatory Risk consultation: the Risk & Compliance Agent assesses every proposed change "
                         "against the control guidance when the runner runs.",
    "business_consolidation": "The Business Operations Agent revises its recommendation in the light of every Risk "
                              "finding when the runner runs.",
    "awaiting_risk_review": "Waiting for a human Risk Reviewer to review the package (not the submitter). No agent "
                            "can move it on.",
    "awaiting_business_decision": "The Risk Reviewer has accepted. Waiting for a human Business Approver, who must be "
                                  "neither the submitter nor the Risk Reviewer.",
    "returned_for_revision": "A human returned the proposal. Its submitter may resubmit a revised version (a new "
                             "revision, analysed from the start) or withdraw it.",
    "business_analysis_failed": "The Business analysis failed after every attempt. An AI Operator may retry it, or the "
                                "submitter may withdraw.",
    "risk_consultation_failed": "The Risk consultation failed or was incomplete, so it can never be packaged for "
                                "approval. A Risk Reviewer or AI Operator may retry it, or the submitter may withdraw.",
    "business_consolidation_failed": "The consolidation failed after every attempt. An AI Operator may retry it, or "
                                     "the submitter may withdraw.",
    "approved_for_planning": "Closed: approved for planning by a human Business Approver after a human risk "
                             "acceptance. Nothing is implemented automatically.",
    "rejected": "Closed: rejected by a human Business Approver.",
    "withdrawn": "Closed: withdrawn by its submitter.",
}


def explain_state(state: str) -> str:
    return STATE_EXPLANATIONS.get(state, "An unknown state: run 'opslab verify' on this workflow.")
