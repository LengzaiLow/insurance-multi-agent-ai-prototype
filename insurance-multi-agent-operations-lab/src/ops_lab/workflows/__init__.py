"""Workflow definitions, rules, engine and human services.

Layering (top depends on bottom; nothing below knows about anything above)::

    engine.py / service.py / approvals.py   SQLite-backed runtime (replaceable engine)
    transitions.py, integrity.py            persistence-aware helpers
    process_change.py                       the process_change_proposal workflow + steps
    rules.py, model.py                      pure rules and engine-agnostic primitives
"""

from ops_lab.workflows.approvals import ApprovalService, DecisionResult, OpenCheckpoint
from ops_lab.workflows.engine import SqliteWorkflowEngine, WorkflowEngine
from ops_lab.workflows.errors import (
    ApprovalRefused,
    DefinitionError,
    IntegrityViolation,
    Refusal,
    StepOutputError,
    TransitionRefused,
    WorkflowError,
)
from ops_lab.workflows.integrity import IntegrityReport, verify_workflow
from ops_lab.workflows.process_change import PROCESS_CHANGE_DEFINITION, State, build_steps
from ops_lab.workflows.service import WorkflowService

__all__ = [
    "PROCESS_CHANGE_DEFINITION",
    "ApprovalRefused",
    "ApprovalService",
    "DecisionResult",
    "DefinitionError",
    "IntegrityReport",
    "IntegrityViolation",
    "OpenCheckpoint",
    "Refusal",
    "SqliteWorkflowEngine",
    "State",
    "StepOutputError",
    "TransitionRefused",
    "WorkflowEngine",
    "WorkflowError",
    "WorkflowService",
    "build_steps",
    "verify_workflow",
]
