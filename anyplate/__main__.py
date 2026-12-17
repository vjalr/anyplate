"""Lets `python3 -m anyplate` work.

The installed `anyplate` command is put wherever pip keeps scripts, and on
macOS that folder is often not on PATH, so the command appears not to exist
even though the package installed perfectly well. Running the module instead
always works, because it only needs the Python that installed it.
"""

import sys

from .cli import main

if __name__ == "__main__":
    sys.exit(main())
