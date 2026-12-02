"""Engine-agnostic workflow primitives.

This module is deliberately independent of SQLite and of any particular engine. A
``WorkflowDefinition`` is plain data:

* the states, split into automated, gate, attention and terminal states;
* the allowed transitions, each saying *who* may take it (``system`` or ``human``), which
  roles, whether only the submitter may take it, and which approval checkpoint backs it;
* the human checkpoints.

``authorise_transition`` is the single function that decides whether an actor may take a
transition. The SQLite engine uses it today. A LangGraph engine (roadmap M8) would call
the same function from its nodes, so no business rule has to be rewritten.

A step is a function ``(StepContext) -> StepOutcome``, the same shape as a LangGraph node.
It reads persisted inputs through the context and returns new artifacts, messages and an
outcome *label*. It never chooses the next state: the definition maps
``(state, label) -> transition``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

from pydantic import BaseModel

from ops_lab.canonical import content_sha256
from ops_lab.contracts import (
    AgentPrincipal,
    ArtifactRef,
    HumanPrincipal,
    SystemPrincipal,
    principal_key,
)
from ops_lab.staff import StaffDirectory
from ops_lab.workflows.errors import DefinitionError, TransitionRefused

ActorKind = Literal["system", "human"]


@dataclass(frozen=True)
class Transition:
    source: str | None  # None = workflow creation
    action: str
    target: str
    actor: ActorKind
    roles: frozenset[str] = frozenset()  # human transitions: any one of these roles
    submitter_only: bool = False  # only the person who submitted the proposal
    checkpoint: str | None = None  # backed by a recorded human approval at this checkpoint
    system_component: str = "orchestrator"  # system transitions: which component may take it


@dataclass(frozen=True)
class CheckpointSpec:
    name: str
    state: str
    required_role: str
    decision_actions: Mapping[str, str]  # decision -> transition action


@dataclass(frozen=True)
class WorkflowDefinition:
    workflow_type: str
    automated_states: frozenset[str]
    attention_states: frozenset[str]
    terminal_states: frozenset[str]
    checkpoints: Mapping[str, CheckpointSpec]
    transitions: tuple[Transition, ...]
    _index: dict[tuple[str | None, str], Transition] = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        index: dict[tuple[str | None, str], Transition] = {}
        for transition in self.transitions:
            key = (transition.source, transition.action)
            if key in index:
                raise DefinitionError(f"duplicate transition {key}")
            index[key] = transition
        object.__setattr__(self, "_index", index)
        self._validate()

    # ------------------------------------------------------------------ queries

    @property
    def gate_states(self) -> frozenset[str]:
        return frozenset(spec.state for spec in self.checkpoints.values())

    @property
    def states(self) -> frozenset[str]:
        return self.automated_states | self.attention_states | self.terminal_states | self.gate_states

    def find(self, source: str | None, action: str) -> Transition | None:
        return self._index.get((source, action))

    def transitions_from(self, source: str | None) -> list[Transition]:
        return [t for t in self.transitions if t.source == source]

    def checkpoint_at(self, state: str) -> CheckpointSpec | None:
        for spec in self.checkpoints.values():
            if spec.state == state:
                return spec
        return None

    # ------------------------------------------------------------------ safety validation

    def _validate(self) -> None:
        groups = [self.automated_states, self.attention_states, self.terminal_states, self.gate_states]
        for i, first in enumerate(groups):
            for second in groups[i + 1:]:
                if first & second:
                    raise DefinitionError(f"states appear in two categories: {sorted(first & second)}")
        states = self.states
        for t in self.transitions:
            if t.source is not None and t.source not in states:
                raise DefinitionError(f"unknown source state {t.source!r}")
            if t.target not in states:
                raise DefinitionError(f"unknown target state {t.target!r}")
            if t.source in self.terminal_states:
                raise DefinitionError(f"terminal state {t.source!r} cannot have outgoing transitions")
            if t.actor == "human" and not (t.roles or t.submitter_only):
                raise DefinitionError(f"human transition {t.action!r} must name roles or be submitter-only")
            if t.actor == "system" and (t.roles or t.submitter_only or t.checkpoint):
                raise DefinitionError(f"system transition {t.action!r} cannot carry human authority")
            if t.source in self.gate_states and t.actor != "human":
                raise DefinitionError(f"only humans may leave gate state {t.source!r}")
            if t.source in self.automated_states and t.actor != "system":
                raise DefinitionError(f"automated state {t.source!r} is left by the runner only")
            if t.source in self.attention_states and t.actor != "human":
                raise DefinitionError(f"attention state {t.source!r} needs a human to move it")
            if t.checkpoint is not None:
                spec = self.checkpoints.get(t.checkpoint)
                if spec is None or spec.state != t.source or t.action not in spec.decision_actions.values():
                    raise DefinitionError(f"transition {t.action!r} does not match checkpoint {t.checkpoint!r}")
                if spec.required_role not in t.roles:
                    raise DefinitionError(f"checkpoint transition {t.action!r} must require {spec.required_role}")
        for spec in self.checkpoints.values():
            for decision, action in spec.decision_actions.items():
                transition = self.find(spec.state, action)
                if transition is None or transition.checkpoint != spec.name:
                    raise DefinitionError(f"checkpoint {spec.name} decision {decision!r} has no matching transition")


# ---------------------------------------------------------------------- authorisation


def authorise_transition(
    definition: WorkflowDefinition,
    *,
    source: str | None,
    action: str,
    actor: object,
    staff: StaffDirectory,
    submitted_by: str,
    approval: Any | None = None,
    revision: int | None = None,
) -> Transition:
    """Return the transition if ``actor`` may take ``action`` from ``source``; otherwise raise.

    Rules, in order:

    1. the transition must exist in the definition (no ad-hoc state changes);
    2. agents may never change workflow state;
    3. system transitions need the named system component;
    4. human transitions need an active member of staff with one of the roles, and
       submitter-only transitions need the submitter;
    5. checkpoint transitions need a recorded approval for this checkpoint, revision,
       decision and decider.
    """
    transition = definition.find(source, action)
    if transition is None:
        raise TransitionRefused("transition_not_defined", f"{action!r} is not allowed from state {source!r}")
    if isinstance(actor, AgentPrincipal):
        raise TransitionRefused("agent_cannot_change_state", f"{principal_key(actor)} may not change workflow state")
    if transition.actor == "system":
        if not (isinstance(actor, SystemPrincipal) and actor.component == transition.system_component):
            raise TransitionRefused("system_only", f"{action!r} is taken by system:{transition.system_component} only")
        return transition
    if not isinstance(actor, HumanPrincipal):
        raise TransitionRefused("human_only", f"{action!r} requires a human member of staff")
    member = staff.get(actor.staff_id)
    if member is None:
        raise TransitionRefused("unknown_staff", f"{actor.staff_id} is not in the staff directory")
    if not member.active:
        raise TransitionRefused("inactive_staff", f"{actor.staff_id} is not an active member of staff")
    if transition.roles and not (set(member.roles) & transition.roles):
        raise TransitionRefused(
            "missing_role", f"{actor.staff_id} needs one of {sorted(transition.roles)} to {action!r}"
        )
    if transition.submitter_only and actor.staff_id != submitted_by:
        raise TransitionRefused("submitter_only", f"only the submitter ({submitted_by}) may {action!r}")
    if transition.checkpoint is not None:
        spec = definition.checkpoints[transition.checkpoint]
        if approval is None:
            raise TransitionRefused("approval_required", f"{action!r} requires a recorded human approval")
        if (
            approval.checkpoint != transition.checkpoint
            or spec.decision_actions.get(approval.decision) != action
            or approval.decider_id != actor.staff_id
            or (revision is not None and approval.revision != revision)
        ):
            raise TransitionRefused("approval_mismatch", f"the recorded approval does not authorise {action!r}")
    return transition


# ---------------------------------------------------------------------- steps


class ArtifactView(Protocol):
    """What a step sees of a stored artifact (``ops_lab.store.StoredArtifact`` satisfies it)."""

    artifact_id: str
    artifact_kind: str
    sha256: str
    created_at: str
    content: Any

    @property
    def ref(self) -> ArtifactRef: ...


class StepContext(Protocol):
    """Read-only view a step gets of its workflow. Steps never get write access."""

    @property
    def workflow_id(self) -> str: ...

    @property
    def revision(self) -> int: ...

    @property
    def submitted_by(self) -> str: ...

    def current_proposal(self) -> ArtifactView: ...

    def artifact(self, ref: ArtifactRef) -> ArtifactView: ...

    def latest_message(self, message_type: str) -> Any | None: ...

    def new_artifact(self, content: BaseModel, producer: object) -> NewArtifact: ...

    def record_access_denial(self, agent: object, denial: Any) -> None:
        """Append a ``knowledge.access_denied`` audit event now, in its own transaction (M2).

        This is the only write a step can make outside the engine's commit. It is
        append-only and limited to one event type, so refused access attempts are preserved
        even when the step's output is later rejected or the process stops.
        """
        ...

    def record_agent_event(self, agent: object, event_type: str, data: dict[str, Any]) -> None:
        """Append one ``agent.*`` telemetry event now (M3): metadata only, size-limited."""
        ...


@dataclass(frozen=True)
class NewArtifact:
    artifact_id: str
    content: Any  # an artifact contract (ops_lab.contracts.ArtifactContent)
    producer: object
    sha256: str

    @classmethod
    def create(cls, artifact_id: str, content: Any, producer: object) -> NewArtifact:
        return cls(artifact_id, content, producer, content_sha256(content))

    @property
    def ref(self) -> ArtifactRef:
        return ArtifactRef(artifact_id=self.artifact_id, artifact_kind=self.content.artifact_kind, sha256=self.sha256)


@dataclass(frozen=True)
class NewMessage:
    payload: Any  # a message payload contract
    sender: object
    recipient: object
    correlation_id: str | None = None


@dataclass(frozen=True)
class StepOutcome:
    label: str
    artifacts: tuple[NewArtifact, ...] = ()
    messages: tuple[NewMessage, ...] = ()
    events: tuple[tuple[str, dict[str, Any]], ...] = ()


StepFunction = Callable[[StepContext], StepOutcome]
ExhaustedFunction = Callable[[StepContext, str], StepOutcome]


@dataclass(frozen=True)
class StepSpec:
    """One automated step: which agent does it, and how its outcomes map to transitions."""

    state: str
    agent: AgentPrincipal
    task: str
    run: StepFunction
    on_exhausted: ExhaustedFunction
    outcome_actions: Mapping[str, str]  # label -> transition action; must include "exhausted"
    allowed_message_types: frozenset[str]
    allowed_artifact_kinds: frozenset[str]


def iter_artifact_refs(value: Any) -> Iterator[ArtifactRef]:
    """Every ``ArtifactRef`` inside a contract, at any depth."""
    if isinstance(value, ArtifactRef):
        yield value
    elif isinstance(value, BaseModel):
        for name in type(value).model_fields:
            yield from iter_artifact_refs(getattr(value, name))
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from iter_artifact_refs(item)
