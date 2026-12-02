"""``python -m ops_lab``: the same as the ``opslab`` command."""

import sys

from ops_lab.cli import main

if __name__ == "__main__":
    sys.exit(main())
