"""Head-to-head against published ProteinGym scorers, on the complete archive.

The 0.24 comparison rested on 16 assays and said why in its own limits: the
official score archive had been truncated mid-download, so 16 was whichever
files finished first. An alphabetical prefix is not a sample, and that was the
weakest foundation under any headline number in this project - it is where
"fourth of 97" and "eleventh of 97" came from.

The archive is now complete: 217 of 217 assay files, central directory intact.
This recomputes the comparison over every held assay the archive covers.

Two things are unchanged from 0.24 and must be read with the result.

Every scorer is measured on identical rows with the same statistic: Spearman
between the score and the measured DMS value, per assay, then averaged. The
published columns are zero-shot; the local heads are trained on other ProteinGym
assays, which favours the local heads. Like-for-like on rows, metric and assays;
not like-for-like on supervision.

Run with::

    PYTHONPATH=src python scripts/head_to_head_0_25.py
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from protein_audit.plate_policy import spearman


ROOT = Path(__file__).parents[1]
ARCHIVE = (
    ROOT / "validation" / "major-upgrade-0.23" / "comparators"
    / "zero_shot_substitutions_scores.zip"
)
PREDICTIONS = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "test-predictions.csv.gz"
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
ITERATIONS = ROOT / "validation" / "head-iteration-0.24"
OUTPUT = ROOT / "validation" / "head-to-head-0.25"
NOT_A_SCORER = {"mutant", "mutated_sequence", "DMS_score", "DMS_score_bin"}
MINIMUM_VARIANTS = 20
# A scorer must cover most of the held assays before its mean is comparable to
# another's. The 0.24 run did not need this because 16 assays were common to
# everything recovered; over 38 the archive has genuine gaps.
MINIMUM_ASSAY_COVERAGE = 0.9


def log(message: str) -> None:
    print(message, flush=True)


def main() -> int:
    if not ARCHIVE.exists():
        raise SystemExit(f"{ARCHIVE} not found; run fetch_proteingym_scores_0_25.py")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    with gzip.open(PREDICTIONS, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    local_by_assay: dict[str, dict[str, float]] = defaultdict(dict)
    measured_by_assay: dict[str, dict[str, float]] = defaultdict(dict)
    for row in rows:
        local_by_assay[row["assay"]][row["mutation"]] = float(row["global_rank_score"])
        measured_by_assay[row["assay"]][row["mutation"]] = float(row["raw_dms_score"])
    log(f"{len(local_by_assay)} held assays in the frozen test manifest")

    cache = np.load(CACHE, allow_pickle=False)
    assays, mutations = cache["assay_test"], cache["mutation_test"]
    v11_by_assay: dict[str, dict[str, float]] = defaultdict(dict)
    best = ITERATIONS / "v11" / "scores_test.npy"
    if best.exists():
        scores = np.load(best)
        for index in range(len(assays)):
            v11_by_assay[str(assays[index])][str(mutations[index])] = float(scores[index])
    else:
        log("  v11 scores not found; reporting the released head only")

    with zipfile.ZipFile(ARCHIVE) as archive:
        available = {
            Path(name).stem: name for name in archive.namelist() if name.endswith(".csv")
        }
        log(f"{len(available)} assay files in the complete archive")
        shared = sorted(set(available) & set(local_by_assay))
        missing = sorted(set(local_by_assay) - set(available))
        log(f"{len(shared)} of {len(local_by_assay)} held assays are covered"
            + (f"; missing {missing}" if missing else ""))

        per_assay: dict[str, dict[str, float]] = defaultdict(dict)
        variant_counts: dict[str, int] = {}
        for number, assay in enumerate(shared, start=1):
            with archive.open(available[assay]) as member:
                text = io.TextIOWrapper(member, encoding="utf-8", newline="")
                reader = csv.DictReader(text)
                published = list(reader)
                scorers = [c for c in (reader.fieldnames or []) if c not in NOT_A_SCORER]
            measured = measured_by_assay[assay]
            keep = [r for r in published if r["mutant"] in measured]
            if len(keep) < MINIMUM_VARIANTS:
                log(f"  {assay}: only {len(keep)} shared variants, skipped")
                continue
            truth = [measured[r["mutant"]] for r in keep]
            variant_counts[assay] = len(keep)
            for scorer in scorers:
                values: list[float] = []
                usable = True
                for row in keep:
                    raw = str(row.get(scorer) or "").strip()
                    if not raw:
                        usable = False
                        break
                    try:
                        values.append(float(raw))
                    except ValueError:
                        usable = False
                        break
                if usable and len(set(values)) > 2:
                    per_assay[scorer][assay] = spearman(values, truth)
            local = local_by_assay[assay]
            per_assay["protein-audit v0.23 (released)"][assay] = spearman(
                [local[r["mutant"]] for r in keep], truth
            )
            if v11_by_assay.get(assay):
                v11 = v11_by_assay[assay]
                if all(r["mutant"] in v11 for r in keep):
                    per_assay["protein-audit v11 (0.24 + ESM-2)"][assay] = spearman(
                        [v11[r["mutant"]] for r in keep], truth
                    )
            if number % 8 == 0:
                log(f"  {number}/{len(shared)} assays scored")

    scored_assays = sorted(variant_counts)
    required = int(len(scored_assays) * MINIMUM_ASSAY_COVERAGE)
    ranking: list[dict[str, Any]] = []
    thin: list[dict[str, Any]] = []
    for scorer, values in per_assay.items():
        entry = {
            "scorer": scorer,
            "assays": len(values),
            "mean_spearman": statistics.fmean(values.values()),
            "median_spearman": statistics.median(values.values()),
            "is_local": scorer.startswith("protein-audit"),
        }
        (ranking if len(values) >= required else thin).append(entry)
    ranking.sort(key=lambda item: -item["mean_spearman"])
    thin.sort(key=lambda item: -item["mean_spearman"])
    for place, entry in enumerate(ranking, start=1):
        entry["rank"] = place
    # A mean of per-assay Spearmans is one summary of 38 numbers and not an
    # obviously better one than the median. Where they disagree, a rank quoted
    # from the mean alone is a choice presented as a fact, so both are ranked and
    # the disagreement is reported rather than left for a reader to derive.
    for place, entry in enumerate(
        sorted(ranking, key=lambda item: -item["median_spearman"]), start=1
    ):
        entry["median_rank"] = place
    moved = [e for e in ranking if e["rank"] != e["median_rank"]]
    largest = sorted(ranking, key=lambda e: -abs(e["rank"] - e["median_rank"]))[:5]
    disagreement = {
        "scorers_whose_rank_changes": len(moved),
        "of": len(ranking),
        "largest_moves": [
            {"scorer": e["scorer"], "mean_rank": e["rank"],
             "median_rank": e["median_rank"], "places": e["median_rank"] - e["rank"]}
            for e in largest
        ],
        "note": (
            "the mean rewards a scorer that wins a few assays by a lot; the median "
            "rewards one that wins most assays by a little. Neither is the correct "
            "summary and a claim resting on one should say which"
        ),
    }

    ours = [entry for entry in ranking if entry["is_local"]]
    results = {
        "schema_version": "protein-audit-head-to-head/2.0",
        "supersedes": "validation/head-to-head-0.24, which used 16 assays",
        "archive": {
            "assay_files": len(available),
            "complete": True,
            "note": (
                "the 0.24 comparison used 16 assays because the archive was truncated "
                "mid-download; it is now complete at 217 of 217 files"
            ),
        },
        "held_assays": len(local_by_assay),
        "assays_scored": len(scored_assays),
        "variants_scored": sum(variant_counts.values()),
        "minimum_assay_coverage": MINIMUM_ASSAY_COVERAGE,
        "scorers_ranked": len(ranking),
        "scorers_too_thin_to_rank": len(thin),
        "supervision_caveat": (
            "the published scorers are zero-shot; the local heads are trained on other "
            "ProteinGym assays. Like-for-like on rows, metric and assays; not on "
            "supervision, and the asymmetry favours the local heads"
        ),
        "ranking": ranking,
        "ranked_by": "mean_spearman; median_rank is carried on every entry",
        "mean_median_disagreement": disagreement,
        "not_ranked_insufficient_coverage": thin,
        "variants_per_assay": variant_counts,
    }
    # The per-assay values are what a stability analysis needs; the ranking alone
    # cannot say whether a 0.006 margin is a real ordering or a coin flip.
    (OUTPUT / "per-assay.json").write_text(
        json.dumps({"assays": scored_assays, "per_assay": per_assay},
                   indent=2, sort_keys=True, default=float) + chr(10),
        encoding="utf-8",
    )
    path = OUTPUT / "head-to-head.json"
    path.write_text(json.dumps(results, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")

    log("")
    log(f"{len(scored_assays)} assays, {sum(variant_counts.values()):,} variants, "
        f"{len(ranking)} scorers ranked ({len(thin)} too thin)")
    log("")
    log(f"{'#':>4s} {'#med':>5s}  {'scorer':40s}{'mean':>9s}{'median':>9s}{'assays':>8s}")
    for entry in ranking[:12]:
        marker = " <-" if entry["is_local"] else ""
        log(f"{entry['rank']:>4d} {entry['median_rank']:>5d}  {entry['scorer'][:40]:40s}"
            f"{entry['mean_spearman']:>+9.4f}{entry['median_spearman']:>+9.4f}"
            f"{entry['assays']:>8d}{marker}")
    for entry in ours:
        if entry["rank"] > 12:
            log(f"{entry['rank']:>4d} {entry['median_rank']:>5d}  "
                f"{entry['scorer'][:40]:40s}"
                f"{entry['mean_spearman']:>+9.4f}{entry['median_spearman']:>+9.4f}"
                f"{entry['assays']:>8d} <-")
    log("")
    for entry in ours:
        log(f"  {entry['scorer']}: rank {entry['rank']} of {len(ranking)} by mean, "
            f"{entry['median_rank']} by median")
    log("")
    log(f"{disagreement['scorers_whose_rank_changes']} of {len(ranking)} scorers "
        f"change rank between the two summaries; largest moves:")
    for move in disagreement["largest_moves"]:
        log(f"  {move['scorer'][:40]:40s} {move['mean_rank']:>3d} -> "
            f"{move['median_rank']:>3d}  ({move['places']:+d})")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
