"""Complete the truncated ProteinGym zero-shot score archive, by resuming it.

The head-to-head comparison - the source of "fourth of 97" and "eleventh of 97" -
rests on 16 assays. Its own limits section says why: the official score archive
was truncated mid-download, and 16 is simply which files finished first. That is
an alphabetical prefix, not a sample, and it is the weakest foundation under any
headline number in this project.

The archive is 1.91 GB and the server supports byte ranges, so the 337 MB already
on disk does not have to be refetched. This resumes from wherever the local file
stops and validates the result: a zip whose central directory parses is complete,
and one that does not is discarded rather than half-trusted, which is exactly the
state that produced the 16-assay comparison.

Development data under STORAGE_POLICY's 10 GB workspace budget, not package data
and not a release artifact.

Run with::

    python scripts/fetch_proteingym_scores_0_25.py
"""

from __future__ import annotations

import hashlib
import json
import time
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).parents[1]
ARCHIVE = (
    ROOT / "validation" / "major-upgrade-0.23" / "comparators"
    / "zero_shot_substitutions_scores.zip"
)
URL = (
    "https://marks.hms.harvard.edu/proteingym/ProteinGym_v1.3/"
    "zero_shot_substitutions_scores.zip"
)
CHUNK = 4 * 1024 * 1024


def log(message: str) -> None:
    print(message, flush=True)


def remote_size() -> int:
    request = urllib.request.Request(URL, method="HEAD")
    with urllib.request.urlopen(request, timeout=120) as response:
        return int(response.headers["Content-Length"])


def resume(total: int) -> None:
    have = ARCHIVE.stat().st_size if ARCHIVE.is_file() else 0
    if have >= total:
        log(f"local file is already {have:,} bytes; nothing to fetch")
        return
    log(f"resuming from byte {have:,} of {total:,} ({(total - have) / 1e6:,.0f} MB to go)")
    request = urllib.request.Request(URL, headers={"Range": f"bytes={have}-"})
    started = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as response:
        if response.status != 206:
            raise SystemExit(
                f"server ignored the range request (status {response.status}); "
                f"delete the partial file and re-run to fetch it whole"
            )
        ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
        with ARCHIVE.open("ab") as handle:
            while True:
                block = response.read(CHUNK)
                if not block:
                    break
                handle.write(block)
                have += len(block)
                if have % (64 * 1024 * 1024) < CHUNK:
                    elapsed = time.perf_counter() - started
                    log(f"  {have / 1e6:,.0f} MB of {total / 1e6:,.0f} "
                        f"({have / total:.0%}) at {(have) / 1e6 / max(elapsed, 1):,.1f} MB/s")


def main() -> int:
    total = remote_size()
    log(f"{URL}\n  {total:,} bytes")
    resume(total)
    size = ARCHIVE.stat().st_size
    log(f"local archive is {size:,} bytes")
    if size != total:
        raise SystemExit(f"incomplete: {size:,} of {total:,}")
    try:
        with zipfile.ZipFile(ARCHIVE) as archive:
            members = archive.namelist()
            bad = archive.testzip()
    except zipfile.BadZipFile as exc:
        raise SystemExit(
            f"the completed file is not a valid zip ({exc}). The partial bytes on "
            f"disk probably came from a different build of the archive; delete it "
            f"and re-run to fetch the whole thing."
        ) from exc
    if bad:
        raise SystemExit(f"corrupt member in the archive: {bad}")
    digest = hashlib.sha256()
    with ARCHIVE.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    payload = {
        "schema_version": "protein-audit-proteingym-scores-fetch/1.0",
        "url": URL,
        "bytes": size,
        "sha256": digest.hexdigest(),
        "members": len(members),
        "csv_members": sum(1 for name in members if name.endswith(".csv")),
        "central_directory_intact": True,
    }
    note = ARCHIVE.parent / "ARCHIVE.json"
    note.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"valid zip: {len(members):,} members, "
        f"{payload['csv_members']:,} score files")
    log(f"sha256 {payload['sha256']}")
    log(f"wrote {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
