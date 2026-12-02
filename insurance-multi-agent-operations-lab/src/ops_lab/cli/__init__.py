"""``opslab``: the operational command line (M4). See ``docs/cli.md``.

The CLI is a thin front end over ``ops_lab.app``: it parses arguments, calls the application
layer, and prints the results. The M5 portals will reuse the same application layer.
"""

from ops_lab.cli.main import CliEnvironment, main

__all__ = ["CliEnvironment", "main"]
