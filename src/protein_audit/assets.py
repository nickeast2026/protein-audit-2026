"""Local scientific-asset planning, validation and explicit preparation."""

from __future__ import annotations

import gzip
import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Any


PFAM_ASSET_PLAN = {
    "source": "EMBL-EBI Pfam current release",
    "release_checked": "2026-01-22",
    "download_page": "https://ftp.ebi.ac.uk/pub/databases/Pfam/current_release/",
    "required": [
        {
            "name": "Pfam-A.hmm.gz",
            "compressed_size_bytes": 399 * 1024 * 1024,
            "size_is_approximate": True,
            "purpose": "profile HMM library",
            "download_automatically": False,
        },
        {
            "name": "Pfam-A.hmm.dat.gz",
            "compressed_size_bytes": 782046,
            "purpose": "family type, clan, length and description metadata",
            "download_automatically": False,
        },
    ],
    "optional": [
        {
            "name": "active_site.dat.gz",
            "compressed_size_bytes": 13156,
            "purpose": "future alignment-aware Pfam active-site support; not consumed in 0.7",
            "download_automatically": False,
        }
    ],
    "explicitly_not_required": ["Pfam-A.fasta.gz", "Pfam-A.full.gz", "Pfam-A.regions.tsv.gz"],
    "notes": (
        "Preparing Pfam-A.hmm with hmmpress creates additional local index files. "
        "No asset is downloaded by Protein Audit during analysis."
    ),
}


def _resolve_executable(explicit: str | None, name: str) -> str | None:
    if explicit:
        path = Path(explicit)
        return str(path) if path.is_file() else None
    return shutil.which(name)


def pfam_asset_status(
    pfam_hmm_path: str | None,
    *,
    hmmscan_path: str | None = None,
    hmmpress_path: str | None = None,
) -> dict[str, Any]:
    hmm = Path(pfam_hmm_path) if pfam_hmm_path else None
    index_suffixes = (".h3f", ".h3i", ".h3m", ".h3p")
    indices = {
        suffix: bool(hmm and Path(str(hmm) + suffix).is_file())
        for suffix in index_suffixes
    }
    hmmscan = _resolve_executable(hmmscan_path, "hmmscan")
    hmmpress = _resolve_executable(hmmpress_path, "hmmpress")
    return {
        "pfam_hmm_path": str(hmm.resolve()) if hmm and hmm.exists() else str(hmm) if hmm else None,
        "hmm_present": bool(hmm and hmm.is_file()),
        "hmm_size_bytes": hmm.stat().st_size if hmm and hmm.is_file() else None,
        "indices": indices,
        "hmmscan_path": hmmscan,
        "hmmscan_present": hmmscan is not None,
        "hmmpress_path": hmmpress,
        "hmmpress_present": hmmpress is not None,
        "ready_for_scan": bool(hmm and hmm.is_file() and hmmscan and all(indices.values())),
        "network_required_at_runtime": False,
    }


def prepare_pfam_archive(
    archive_path: str | Path,
    output_dir: str | Path,
    *,
    hmmpress_path: str | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Expand a user-supplied Pfam archive and build HMMER indexes locally."""
    archive = Path(archive_path)
    if not archive.is_file():
        raise ValueError(f"Pfam archive does not exist: {archive}")
    if expected_sha256:
        digest = hashlib.sha256()
        with archive.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest().lower() != expected_sha256.lower():
            raise ValueError("Pfam archive SHA-256 does not match --sha256")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    hmm_path = destination / "Pfam-A.hmm"
    if hmm_path.exists() or any(Path(str(hmm_path) + suffix).exists() for suffix in (".h3f", ".h3i", ".h3m", ".h3p")):
        raise ValueError("Pfam output already exists; choose an empty output directory")
    executable = _resolve_executable(hmmpress_path, "hmmpress")
    if not executable:
        raise RuntimeError("preparing Pfam requires a local hmmpress executable; pass --hmmpress")
    try:
        with gzip.open(archive, "rb") as source, hmm_path.open("xb") as target:
            shutil.copyfileobj(source, target, length=1024 * 1024)
        completed = subprocess.run(
            [executable, str(hmm_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip() or "unknown hmmpress error"
            raise RuntimeError(f"local hmmpress failed: {message}")
    except Exception:
        if hmm_path.exists():
            hmm_path.unlink()
        for suffix in (".h3f", ".h3i", ".h3m", ".h3p"):
            index = Path(str(hmm_path) + suffix)
            if index.exists():
                index.unlink()
        raise
    return pfam_asset_status(str(hmm_path), hmmpress_path=executable)
