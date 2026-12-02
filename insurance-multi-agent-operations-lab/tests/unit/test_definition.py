"""Structural safety properties of the process_change_proposal workflow definition."""

from __future__ import annotations

from collections import deque
from dataclasses import replace

import pytest
from fakes import (
    AI_OPERATOR,
    APPROVER,
    INACTIVE_RISK,
    RISK_OFFICER,
    SUBMITTER,
    ScriptedBusinessAgent,
    ScriptedRiskAgent,
    load_knowledge,
)

from ops_lab.agents.ports import AgentPorts
from ops_lab.contracts import AGENT_IDS, APPROVAL_SERVICE, ORCHESTRATOR, AgentPrincipal, human
from ops_lab.store import ApprovalRecord
from ops_lab.workflows import PROCESS_CHANGE_DEFINITION as D
from ops_lab.workflows import DefinitionError, State, TransitionRefused, build_steps
from ops_lab.workflows.model import CheckpointSpec, Transition, WorkflowDefinition, authorise_transition

S = State


def reachable(start: str, *, without: set[str] = frozenset()) -> set[str]:
    seen, queue = {start}, deque([start])
    while queue:
        state = queue.popleft()
        for transition in D.transitions_from(state):
            if transition.target not in seen and transition.target not in without:
                seen.add(transition.target)
                queue.append(transition.target)
    return seen


class TestGraphSafety:
    def test_every_state_is_categorised_exactly_once(self) -> None:
        assert D.states == set(S)
        assert D.gate_states == {S.AWAITING_RISK_REVIEW, S.AWAITING_BUSINESS_DECISION}

    def test_no_final_outcome_is_reachable_without_both_human_gates(self) -> None:
        assert S.APPROVED_FOR_PLANNING in reachable(S.BUSINESS_ANALYSIS)
        for gate in D.gate_states:
            cut = reachable(S.BUSINESS_ANALYSIS, without={gate})
            assert S.APPROVED_FOR_PLANNING not in cut, f"approval reachable while skipping {gate}"
            assert S.REJECTED not in cut

    def test_final_outcomes_are_entered_only_by_checkpoint_decisions(self) -> None:
        for transition in D.transitions:
            if transition.target in (S.APPROVED_FOR_PLANNING, S.REJECTED, S.AWAITING_BUSINESS_DECISION):
                assert transition.actor == "human" and transition.checkpoint is not None, transition

    def test_risk_review_happens_before_the_business_decision(self) -> None:
        sources = {t.source for t in D.transitions if t.target == S.AWAITING_BUSINESS_DECISION}
        assert sources == {S.AWAITING_RISK_REVIEW}

    def test_consolidation_is_entered_only_from_a_completed_consultation(self) -> None:
        entries = [(t.source, t.action) for t in D.transitions if t.target == S.BUSINESS_CONSOLIDATION]
        assert set(entries) == {(S.RISK_CONSULTATION, "consultation_completed"),
                                (S.BUSINESS_CONSOLIDATION_FAILED, "retry")}

    def test_a_failed_consultation_can_only_be_retried_or_withdrawn(self) -> None:
        exits = {(t.action, t.target) for t in D.transitions_from(S.RISK_CONSULTATION_FAILED)}
        assert exits == {("retry", S.RISK_CONSULTATION), ("withdraw", S.WITHDRAWN)}
        assert S.AWAITING_RISK_REVIEW not in reachable(S.RISK_CONSULTATION_FAILED, without={S.RISK_CONSULTATION})

    def test_unsuccessful_consultation_outcomes_never_lead_forward(self) -> None:
        for action in ("consultation_incomplete", "consultation_failed", "consultation_exhausted"):
            assert D.find(S.RISK_CONSULTATION, action).target == S.RISK_CONSULTATION_FAILED

    def test_terminal_states_have_no_exits(self) -> None:
        for state in D.terminal_states:
            assert D.transitions_from(state) == []

    def test_no_transition_is_ever_taken_by_an_agent(self) -> None:
        assert {t.actor for t in D.transitions} == {"system", "human"}


class TestAuthorisation:
    def test_agents_are_refused_every_transition(self, staff) -> None:
        for transition in D.transitions:
            for agent_id in AGENT_IDS:
                with pytest.raises(TransitionRefused) as refusal:
                    authorise_transition(
                        D, source=transition.source, action=transition.action, actor=AgentPrincipal(agent_id=agent_id),
                        staff=staff, submitted_by=SUBMITTER,
                    )
                assert refusal.value.code == "agent_cannot_change_state"

    def test_undefined_transitions_are_refused(self, staff) -> None:
        with pytest.raises(TransitionRefused) as refusal:
            authorise_transition(D, source=S.BUSINESS_ANALYSIS, action="approve", actor=ORCHESTRATOR,
                                 staff=staff, submitted_by=SUBMITTER)
        assert refusal.value.code == "transition_not_defined"

    def test_system_transitions_need_the_orchestrator(self, staff) -> None:
        for actor, code in ((human(RISK_OFFICER), "system_only"), (APPROVAL_SERVICE, "system_only")):
            with pytest.raises(TransitionRefused) as refusal:
                authorise_transition(D, source=S.RISK_CONSULTATION, action="consultation_completed", actor=actor,
                                     staff=staff, submitted_by=SUBMITTER)
            assert refusal.value.code == code

    def test_the_system_cannot_take_a_human_decision(self, staff) -> None:
        with pytest.raises(TransitionRefused) as refusal:
            authorise_transition(D, source=S.AWAITING_BUSINESS_DECISION, action="business_approve",
                                 actor=ORCHESTRATOR, staff=staff, submitted_by=SUBMITTER)
        assert refusal.value.code == "human_only"

    @pytest.mark.parametrize(
        ("staff_id", "code"),
        [("STF-999", "unknown_staff"), (INACTIVE_RISK, "inactive_staff"), (AI_OPERATOR, "missing_role")],
    )
    def test_human_checks(self, staff, staff_id, code) -> None:
        with pytest.raises(TransitionRefused) as refusal:
            authorise_transition(D, source=S.AWAITING_RISK_REVIEW, action="risk_accept", actor=human(staff_id),
                                 staff=staff, submitted_by=SUBMITTER)
        assert refusal.value.code == code

    def test_checkpoint_transitions_need_a_matching_recorded_approval(self, staff) -> None:
        kwargs = dict(source=S.AWAITING_RISK_REVIEW, action="risk_accept", actor=human(RISK_OFFICER), staff=staff,
                      submitted_by=SUBMITTER, revision=1)
        with pytest.raises(TransitionRefused) as refusal:
            authorise_transition(D, **kwargs)
        assert refusal.value.code == "approval_required"
        approval = ApprovalRecord(
            approval_id="APR-00000000000C", workflow_id="WF-0001", revision=1, checkpoint="risk_review",
            decision="accept", decider_id=RISK_OFFICER, decider_roles=("risk_reviewer",), rationale="r",
            conditions=(), request_message_id="MSG-00000000000A", reviewed_artifact_id="ART-00000000000A",
            reviewed_artifact_sha256="a" * 64, staff_directory_sha256="b" * 64, decided_at="2026-11-12T09:00:00Z",
        )
        assert authorise_transition(D, approval=approval, **kwargs).target == S.AWAITING_BUSINESS_DECISION
        for mismatch in (dict(decision="return_for_revision"), dict(decider_id="STF-004"), dict(revision=2),
                         dict(checkpoint="business_decision")):
            with pytest.raises(TransitionRefused) as refusal:
                authorise_transition(D, approval=replace(approval, **mismatch), **kwargs)
            assert refusal.value.code == "approval_mismatch"

    def test_submitter_only_actions(self, staff) -> None:
        with pytest.raises(TransitionRefused) as refusal:
            authorise_transition(D, source=S.RETURNED_FOR_REVISION, action="resubmit", actor=human("STF-006"),
                                 staff=staff, submitted_by=SUBMITTER)
        assert refusal.value.code == "submitter_only"
        assert authorise_transition(D, source=S.RETURNED_FOR_REVISION, action="resubmit", actor=human(SUBMITTER),
                                    staff=staff, submitted_by=SUBMITTER)

    def test_submission_requires_the_business_manager_role(self, staff) -> None:
        with pytest.raises(TransitionRefused) as refusal:
            authorise_transition(D, source=None, action="submit", actor=human(APPROVER), staff=staff,
                                 submitted_by=APPROVER)
        assert refusal.value.code == "missing_role"


class TestUnsafeDefinitionsAreRejected:
    def _with(self, *transitions: Transition, checkpoints=None) -> WorkflowDefinition:
        return WorkflowDefinition(
            workflow_type="t", automated_states=frozenset({"step_one"}), attention_states=frozenset(),
            terminal_states=frozenset({"done"}),
            checkpoints=checkpoints if checkpoints is not None else {
                "gate": CheckpointSpec("gate", "awaiting_gate", "risk_reviewer", {"accept": "accept"})},
            transitions=(
                Transition("awaiting_gate", "accept", "done", "human", frozenset({"risk_reviewer"}), checkpoint="gate"),
                *transitions,
            ),
        )

    def test_a_safe_definition_is_accepted(self) -> None:
        self._with(Transition("step_one", "finished", "awaiting_gate", "system"))

    @pytest.mark.parametrize(
        ("transition", "message"),
        [
            (Transition("awaiting_gate", "auto", "done", "system"), "only humans may leave gate"),
            (Transition("step_one", "skip", "done", "human", frozenset({"ai_operator"})), "left by the runner only"),
            (Transition("done", "reopen", "step_one", "human", frozenset({"ai_operator"})), "terminal state"),
            (Transition("step_one", "x", "nowhere", "system"), "unknown target"),
            (Transition("step_one", "y", "done", "human"), "must name roles"),
            (Transition("step_one", "z", "done", "system", frozenset({"ai_operator"})), "cannot carry human authority"),
        ],
    )
    def test_unsafe_transitions(self, transition, message) -> None:
        with pytest.raises(DefinitionError, match=message):
            self._with(transition)

    def test_checkpoint_transition_must_require_the_checkpoint_role(self) -> None:
        with pytest.raises(DefinitionError, match="must require"):
            WorkflowDefinition(
                workflow_type="t", automated_states=frozenset(), attention_states=frozenset(),
                terminal_states=frozenset({"done"}),
                checkpoints={"gate": CheckpointSpec("gate", "awaiting_gate", "risk_reviewer", {"accept": "accept"})},
                transitions=(Transition("awaiting_gate", "accept", "done", "human", frozenset({"ai_operator"}),
                                        checkpoint="gate"),),
            )

    def test_duplicate_transitions(self) -> None:
        duplicate = Transition("awaiting_gate", "accept", "done", "human", frozenset({"risk_reviewer"}), checkpoint="gate")
        with pytest.raises(DefinitionError, match="duplicate"):
            self._with(duplicate)


class TestSteps:
    def test_steps_cover_exactly_the_automated_states(self) -> None:
        steps = build_steps(AgentPorts(business=ScriptedBusinessAgent(), risk=ScriptedRiskAgent()), load_knowledge())
        assert set(steps) == set(D.automated_states)
        assert not set(steps) & (D.gate_states | D.attention_states | D.terminal_states)

    def test_every_step_outcome_maps_to_a_system_transition(self) -> None:
        steps = build_steps(AgentPorts(business=ScriptedBusinessAgent(), risk=ScriptedRiskAgent()), load_knowledge())
        for state, spec in steps.items():
            assert "exhausted" in spec.outcome_actions
            for action in spec.outcome_actions.values():
                assert D.find(state, action).actor == "system"
            assert "approval_decision" not in spec.allowed_message_types
