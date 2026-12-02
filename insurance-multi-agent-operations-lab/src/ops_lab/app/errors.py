"""Errors raised by the application layer. Their messages are written by our code and are safe to show."""

from __future__ import annotations

from ops_lab.errors import ControlledError


class AppError(ControlledError):
    """Base class. ``hint`` says what the user can do about it."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint


class InputError(AppError):
    """The user's input is malformed (a typo, a bad file). Nothing was attempted or recorded."""


class NotFoundError(AppError):
    """The workflow, artifact or file asked for does not exist."""


class RunnerBusyError(AppError):
    """Another runner process is already working on this database."""


class ModelUnavailableError(AppError):
    """The local model is not ready, so no agent step was started."""
