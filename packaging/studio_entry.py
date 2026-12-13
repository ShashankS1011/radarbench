"""Entry point frozen by PyInstaller into the Studio desktop app.

PyInstaller needs a plain script to start from; this one just calls the same
``main()`` that the ``radarforge-studio`` command runs, so the installed app and
the pip-installed command behave identically.
"""

import multiprocessing
import sys

from radarforge.studio.__main__ import main

if __name__ == "__main__":
    # Needed on Windows/macOS so a frozen app does not re-launch itself if any
    # library starts a worker process.
    multiprocessing.freeze_support()
    sys.exit(main())
