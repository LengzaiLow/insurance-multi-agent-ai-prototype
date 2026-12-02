"""The application layer shared by every front end (the M4 CLI now, the M5 portals next).

* ``context.LabApp``: opens the store, staff directory, knowledge base and services.
* ``queries``: read-only views of workflows, agent outputs, evidence, messages and audit.
* ``actions``: human actions, always through ``WorkflowService`` and ``ApprovalService``.
* ``runner``: agent work through the engine, one runner per database, model checked first.
* ``identity``: simulated "acting as" identity (not authentication).
* ``access``: what a person may read from the knowledge base.
* ``explain``: plain-English explanations of refusal codes.

Front ends format and display. They do not decide anything, and they never write to the
database except through these services.
"""

from ops_lab.app.context import LabApp
from ops_lab.app.errors import AppError, InputError, ModelUnavailableError, NotFoundError, RunnerBusyError
from ops_lab.app.identity import IDENTITY_NOTICE, ActingAs, acting_as

__all__ = [
    "IDENTITY_NOTICE",
    "ActingAs",
    "AppError",
    "InputError",
    "LabApp",
    "ModelUnavailableError",
    "NotFoundError",
    "RunnerBusyError",
    "acting_as",
]
