"""Logging setup for application entry points.

Library modules only ever call ``logging.getLogger(__name__)``. Configuration
happens once, at the edge of the application (the CLI today, Streamlit
later). Log records go to stderr so stdout stays clean for data such as
``--json`` output that another program might parse.
"""

from __future__ import annotations

import logging
import sys

LOG_FORMAT = "%(asctime)s %(levelname)-8s %(name)s: %(message)s"


def configure_logging(level: str = "WARNING") -> None:
    """Send log records at ``level`` and above to stderr."""
    logging.basicConfig(level=level, format=LOG_FORMAT, stream=sys.stderr)
