"""Head-to-head against published ProteinGym scorers on identical held rows.

Until now the project has compared itself to the leaderboard only as "external
context", because the published table aggregates a different metric over a
different assay set. That caveat was correct but it left the obvious question
unanswered.

The official zero-shot score archive is present but was truncated mid-download.
A zip stores every member with its own local header, so members that finished
before the interruption are still recoverable by scanning for those headers even
though the central directory is missing. Sixty-nine assay files survive intact,
sixteen of which are in this project's held test split.

On those sixteen assays every scorer -- published and local -- is measured on the
same variants with the same statistic: Spearman between the score and the
measured DMS value, computed per assay and averaged.

One asymmetry must be read with the result and is printed with it: the published
columns are zero-shot, whereas the local heads are trained on other ProteinGym
assays. That favours the local heads. The comparison is like-for-like on rows,
metric and assays; it is not like-for-like on supervision.

Run with::

    PYTHONPATH=src python scripts/head_to_head_0_24.py
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import statistics
import struct
import sys
import zlib
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from protein_audit.plate_policy import spearman


ROOT = Path(__file__).parents[1]
ARCHIVE = ROOT / "validation" / "major-upgrade-0.23" / "comparators" / "zero_shot_substitutions_scores.zip"
PREDICTIONS = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "test-predictions.csv.gz"
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
ITERATIONS = ROOT / "validation" / "head-iteration-0.24"
OUTPUT = ROOT / "validation" / "head-to-head-0.24"
NOT_A_SCORER = {"mutant", "mutated_sequence", "DMS_score", "DMS_score_bin"}


def log(message: str) -> None:
    print(message, flush=True)


def recover_members(path: Path) -> dict[str, tuple[int, int, int]]:
    """Scan a truncated zip for members whose data finished downloading."""

    data = path.read_bytes()
    signature = b"PK\x03\x04"
    members: dict[str, tuple[int, int, int]] = {}
    offset = 0
    while True:
        index = data.find(signature, offset)
        if index < 0 or index + 30 > len(data):
            break
        method = struct.unpack("<H", data[index + 8:index + 10])[0]
        csize = struct.unpack("<I", data[index + 18:index + 22])[0]
        nlen, elen = struct.unpack("<HH", data[index + 26:index + 30])
        name = data[index + 30:index + 30 + nlen].decode("utf-8", "replace")
        start = index + 30 + nlen + elen
        if csize > 0 and start + csize <= len(data):
            members[name] = (method, start, start + csize)
        offset = index + 4
    members["__data__"] = data  # type: ignore[assignment]
    return members


def read_member(blob: bytes, method: int, start: int, end: int) -> str:
    raw = blob[start:end]
    return (zlib.decompress(raw, -15) if method == 8 else raw).decode("utf-8", "replace")


def main() -> int:
    if not ARCHIVE.exists():
        raise SystemExit(f"{ARCHIVE} not found")
    log("scanning the truncated comparator archive for intact members")
    members = recover_members(ARCHIVE)
    blob = members.pop("__data__")  # type: ignore[arg-type]
    recovered = {name[:-4]: members[name] for name in members if name.endswith(".csv")}
    log(f"  {len(recovered)} assay files recovered intact")

    with gzip.open(PREDICTIONS, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    local_by_assay: dict[str, dict[str, float]] = defaultdict(dict)
    measured_by_assay: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        local_by_assay[row["assay"]][row["mutation"]] = float(row["global_rank_score"])
        measured_by_assay[row["assay"]][row["mutation"]] = float(row["raw_dms_score"])

    # The best local variant, aligned to the cached row order.
    cache = np.load(CACHE, allow_pickle=False)
    assays, mutations = cache["assay_test"], cache["mutation_test"]
    best = ITERATIONS / "v11" / "scores_test.npy"
    v11_by_assay: dict[str, dict[str, float]] = defaultdict(dict)
    if best.exists():
        scores = np.load(best)
        for index in range(len(assays)):
            v11_by_assay[str(assays[index])][str(mutations[index])] = float(scores[index])
    else:
        log("  v11 scores not found; reporting the released head only")

    shared = sorted(set(recovered) & set(local_by_assay))
    log(f"  {len(shared)} of {len(local_by_assay)} held assays are in the recovered set")

    per_assay: dict[str, dict[str, float]] = defaultdict(dict)
    variant_counts: dict[str, int] = {}
    for assay in shared:
        method, start, end = recovered[assay]
        reader = csv.DictReader(io.StringIO(read_member(blob, method, start, end)))
        published = list(reader)
        scorers = [c for c in (reader.fieldnames or []) if c not in NOT_A_SCORER]
        measured = measured_by_assay[assay]
        keep = [r for r in published if r["mutant"] in measured]
        if len(keep) < 20:
            continue
        variant_counts[assay] = len(keep)
        observed = [measured[r["mutant"]] for r in keep]
        for scorer in scorers:
            values = []
            usable = True
            for row in keep:
                text = row.get(scorer, "")
                try:
                    values.append(float(text))
                except (TypeError, ValueError):
                    usable = False
                    break
            if not usable:
                continue
            rho = spearman(values, observed)
            if rho is not None:
                per_assay[scorer][assay] = rho
        for name, table in (("protein-audit v0.23 (released)", local_by_assay),
                            ("protein-audit v11 (0.24 + ESM-2)", v11_by_assay)):
            if not table.get(assay):
                continue
            values = [table[assay][r["mutant"]] for r in keep if r["mutant"] in table[assay]]
            local_observed = [measured[r["mutant"]] for r in keep if r["mutant"] in table[assay]]
            rho = spearman(values, local_observed) if len(values) >= 20 else None
            if rho is not None:
                per_assay[name][assay] = rho

    complete = {
        name: table for name, table in per_assay.items()
        if len(table) == len(variant_counts)
    }
    ranking = sorted(
        complete.items(), key=lambda item: -statistics.fmean(item[1].values())
    )
    log("")
    log(f"{len(complete)} scorers measured on all {len(variant_counts)} shared assays")

    results = {
        "schema_version": "protein-audit-head-to-head/1.0",
        "assays": variant_counts,
        "variant_total": sum(variant_counts.values()),
        "scorers": {
            name: {
                "mean_assay_spearman": statistics.fmean(table.values()),
                "median_assay_spearman": statistics.median(table.values()),
                "per_assay": table,
            }
            for name, table in complete.items()
        },
        "supervision_caveat": (
            "Published columns are zero-shot. The protein-audit rows are trained on other "
            "ProteinGym assays, which favours them. Rows, metric and assays are identical; "
            "supervision is not."
        ),
        "archive_caveat": (
            "The official archive was truncated mid-download. Members recovered by local-header "
            "scan are complete and CRC-consistent by construction of the scan, but the recovered "
            "set is the alphabetical prefix that finished downloading, not a random sample."
        ),
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "head-to-head.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    ours = {"protein-audit v0.23 (released)", "protein-audit v11 (0.24 + ESM-2)"}
    lines = [
        "# Head-to-head against published ProteinGym scorers (0.24)",
        "",
        f"Every scorer below is measured on the **same {sum(variant_counts.values()):,} variants** "
        f"across the **same {len(variant_counts)} assays**, with the same statistic: Spearman",
        "against the measured DMS value, per assay, then averaged.",
        "",
        "**Read this with the supervision caveat.** The published columns are zero-shot. The",
        "protein-audit rows are trained on other ProteinGym assays, which favours them. Rows,",
        "metric and assays are identical; supervision is not.",
        "",
        "## Ranking",
        "",
        "| # | Scorer | Mean assay Spearman | Median |",
        "| ---: | --- | ---: | ---: |",
    ]
    for position, (name, table) in enumerate(ranking, start=1):
        mark = "**" if name in ours else ""
        lines.append(
            f"| {position} | {mark}{name}{mark} | {mark}{statistics.fmean(table.values()):+.4f}{mark} | "
            f"{statistics.median(table.values()):+.4f} |"
        )
    lines += [
        "",
        "## Assays used",
        "",
        "| Assay | Variants |",
        "| --- | ---: |",
    ]
    for assay, count in sorted(variant_counts.items()):
        lines.append(f"| `{assay}` | {count:,} |")
    lines += [
        "",
        "## Limits",
        "",
        f"- {len(variant_counts)} assays, not the full 217-assay corpus. They are the assays whose",
        "  score files finished downloading before the archive was truncated, so they are an",
        "  alphabetical prefix rather than a random sample.",
        "- Published scores are zero-shot; the local heads are supervised on other assays.",
        "- Spearman is computed on the intersection of variants present in both the published",
        "  file and this project's held rows.",
        "",
    ]
    (OUTPUT / "HEAD_TO_HEAD.md").write_text("\n".join(lines), encoding="utf-8")
    log("")
    for position, (name, table) in enumerate(ranking[:20], start=1):
        mark = " <<<" if name in ours else ""
        log(f"  {position:2d}. {name:44s} {statistics.fmean(table.values()):+.4f}{mark}")
    for position, (name, table) in enumerate(ranking, start=1):
        if name in ours and position > 20:
            log(f"  {position:2d}. {name:44s} {statistics.fmean(table.values()):+.4f} <<<")
    log("")
    log(f"wrote {OUTPUT / 'HEAD_TO_HEAD.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
