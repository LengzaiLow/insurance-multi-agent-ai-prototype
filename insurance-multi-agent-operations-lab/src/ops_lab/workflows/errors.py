"""Workflow-layer errors. Each refusal carries a stable machine-readable ``code``."""

from __future__ import annotations

from ops_lab.errors import ControlledError


class WorkflowError(ControlledError):
    pass


class DefinitionError(WorkflowError):
    """A workflow definition is structurally unsafe or inconsistent."""


class Refusal(WorkflowError):
    """An action was refused. ``code`` is stable for tests, UIs and the audit log."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


class TransitionRefused(Refusal):
    pass


class ApprovalRefused(Refusal):
    pass


class IntegrityViolation(WorkflowError):
    """Stored workflow data is inconsistent with its audit trail; nothing may act on it."""

    def __init__(self, workflow_id: str, problems: list[str]) -> None:
        super().__init__(f"{workflow_id} failed integrity verification: " + "; ".join(problems))
        self.workflow_id = workflow_id
        self.problems = problems


class StepOutputError(WorkflowError):
    """An agent or step produced output that breaks a workflow rule."""
