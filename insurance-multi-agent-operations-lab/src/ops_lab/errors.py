"""Exceptions whose messages are safe to write to the audit log.

The audit log is read by AI-operations staff (and summarised in Hermes3D from M6). It must
never contain model output or document text from a department the reader may not see.

* A ``ControlledError`` message is composed by **our** code, from fixed wording plus IDs and
  codes. It may be logged as is.
* Any other exception (from the Ollama SDK, the OS, a library, or text an agent put into
  ``RuntimeError(...)``) is logged by **type name only**. See
  ``ops_lab.workflows.engine.describe_error``.
"""

from __future__ import annotations


class ControlledError(Exception):
    """Base class for exceptions with audit-safe messages."""
