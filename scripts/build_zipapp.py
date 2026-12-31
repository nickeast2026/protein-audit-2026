"""Build the whole tool as one file anybody can run.

A wheel needs pip, and pip needs a decision about which environment to install
into. That is a small obstacle, but it is the obstacle between "here is the tool"
and "I ran the tool", and it falls on exactly the people least likely to push
through it - a collaborator who wants to look at a plate, not adopt a package.

Two properties of this package make a zipapp work where it usually would not.
The runtime imports nothing outside the standard library, so there are no
dependencies to vendor. And every model is read through importlib.resources
rather than a filesystem path, so the six gzipped models are read straight out of
the archive without being unpacked.

The result runs the command line and the local web interface identically to an
installed copy, on any Python 3.11 or newer, with nothing installed:

    python protein-audit.pyz screen candidates.fasta --output run
    python protein-audit.pyz serve

Nothing here is a substitute for the wheel. The wheel is what a project depends
on; this is what you attach to an email.

Run with::

    PYTHONPATH=src python scripts/build_zipapp.py [--output DIR]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import zipapp
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "protein_audit"
# The same 150 MB ceiling the wheel answers to, from STORAGE_POLICY.md.
BUDGET = 150 * 1024 * 1024
ENTRY_POINT = """import sys

from protein_audit.cli import main

sys.exit(main())
"""


def log(message: str) -> None:
    print(message, flush=True)


def _stage(directory: Path) -> None:
    shutil.copytree(
        PACKAGE, directory / "protein_audit",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    (directory / "__main__.py").write_text(ENTRY_POINT, encoding="utf-8")


def _verify(archive: Path) -> None:
    """Prove it runs before claiming it was built.

    A zipapp that imports cleanly can still fail on the first model load, because
    reading package data out of a zip is the part that has no equivalent in a
    normal checkout. So this checks the archive's contents and then actually
    executes it.
    """

    with zipfile.ZipFile(archive) as bundle:
        models = [n for n in bundle.namelist() if "model_data/" in n and n.endswith(".gz")]
        if not models:
            raise SystemExit("the archive carries no model data")
        if not any(n.endswith("protein_audit/web.py") for n in bundle.namelist()):
            raise SystemExit("the archive carries no web interface")
    log(f"  {len(models)} models and the web interface are inside the archive")

    result = subprocess.run(
        [sys.executable, str(archive), "--version"],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode != 0:
        raise SystemExit(f"the archive does not run: {result.stderr.strip()}")
    log(f"  runs: {result.stdout.strip()}")

    # The real test: a screen exercises model loading from inside the zip.
    with tempfile.TemporaryDirectory() as scratch:
        output = Path(scratch) / "run"
        result = subprocess.run(
            [sys.executable, str(archive), "screen",
             str(ROOT / "examples" / "functional-candidates.fasta"),
             "--output", str(output)],
            capture_output=True, text=True, timeout=600,
        )
        if result.returncode != 0:
            raise SystemExit(
                f"screening from the archive failed: {result.stderr.strip()[-400:]}"
            )
        if not (output / "plate-96.csv").is_file():
            raise SystemExit("the screen produced no plate")
    log("  screened the example library and wrote a plate")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--output", type=Path, default=ROOT / "dist",
        help="directory to write protein-audit.pyz into (default: dist/)",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    archive = args.output / "protein-audit.pyz"

    with tempfile.TemporaryDirectory() as scratch:
        staging = Path(scratch) / "app"
        _stage(staging)
        zipapp.create_archive(
            staging, target=archive, interpreter="/usr/bin/env python3", compressed=True
        )
    size = archive.stat().st_size
    log(f"built {archive}")
    log(f"  {size:,} bytes ({size / BUDGET:.1%} of the 150 MB budget)")
    if size > BUDGET:
        raise SystemExit("the archive exceeds the artifact budget")

    _verify(archive)
    log("")
    log("share the single file; the recipient needs only Python 3.11 or newer:")
    log(f"  python {archive.name} screen candidates.fasta --output run")
    log(f"  python {archive.name} serve")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
