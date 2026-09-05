"""``python -m review_cli`` entry point shim.

Imports the CLI implementation from the ``cli`` package so the top-level
module name requested in the spec works.
"""

from __future__ import annotations

import sys

from cli.__main__ import main

if __name__ == "__main__":
    sys.exit(main())