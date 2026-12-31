"""Scratch directories for tests, outside the synced repository.

Eight test modules wrote their scratch output into ``<repo>/work``. On a
OneDrive-synced checkout that is not a neutral location: the sync client opens
handles on files it is uploading, and an atomic ``os.replace`` onto a file it is
holding raises ``PermissionError: [WinError 5]``.

The effect was measured rather than assumed.
``test_scaling.test_interrupted_summary_only_screen_resumes_without_reanalysis``
failed three times out of three inside the repository and passed three times out
of three when the same code and the same command were run from a copy outside
OneDrive. Every release in this project is gated on the suite passing twice, so
for as long as tests wrote into the synced tree that gate was measuring sync
timing as much as it was measuring the code.

``work_root()`` returns a process-wide scratch root under the system temporary
directory, created once and removed at interpreter exit. Call sites keep their
own ``addCleanup(shutil.rmtree, ...)`` for the subdirectory they create, so
per-test isolation is unchanged and only the location moves.
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
from pathlib import Path


_ROOT: Path | None = None


def work_root() -> Path:
    """A scratch root that no file-sync client is watching."""

    global _ROOT
    if _ROOT is None:
        _ROOT = Path(tempfile.mkdtemp(prefix="protein-audit-tests-"))
        atexit.register(shutil.rmtree, _ROOT, ignore_errors=True)
    return _ROOT
