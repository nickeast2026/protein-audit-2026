"""Reconcile two enrichment@96 measurements that disagree.

The 0.23 comparator report says the first-96 fit-class uplift is +0.141 for
BLOSUM62 and +0.297 for the released ensemble: the model roughly doubles the
baseline. The 0.24 plate-policy harness says the shipped ranking is a wash
against a plain BLOSUM62 top-96 on five fixed-construct landscapes.

Both cannot be a good guide to whether the model earns a purchase. Three things
differ between them and each is testable here:

metric
    The comparator scores the uplift in *binarised* fit-class fraction. The plate
    harness scores the *mean measured value*. A ranking can move one and not the
    other.
dataset
    The comparator uses held ProteinGym assays. The harness uses five FLIP
    landscapes, one of which (TrpB) inverts every conservation signal.
population size
    A ProteinGym assay is capped near 5,000 candidates. The FLIP landscapes run
    to 228,298. Picking 96 from 228,000 is a far deeper tail than picking 96 from
    5,000, and the two need not rank the same way.

This computes both metrics for every ranker on the same held ProteinGym rows,
checks the published figures reproduce, and then subsamples each assay to a
ladder of population sizes to see whether depth alone explains the difference.

Run with::

    PYTHONPATH=src python scripts/reconcile_enrichment_0_24.py
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).parents[1]
PREDICTIONS = ROOT / "validation" / "major-upgrade-0.23" / "baseline" / "test-predictions.csv.gz"
EVOLUTION = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "test-predictions.csv.gz"
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
ITERATIONS = ROOT / "validation" / "head-iteration-0.24"
OUTPUT = ROOT / "validation" / "enrichment-reconciliation-0.24"
PLATE = 96
LADDER = (500, 1000, 2500, 5000)
SUBSAMPLE_REPEATS = 20


def log(message: str) -> None:
    print(message, flush=True)


def _top(scores: list[float], size: int) -> list[int]:
    return sorted(range(len(scores)), key=lambda i: (-scores[i], i))[:size]


def _fit_class_uplift(labels: list[int], scores: list[float]) -> float | None:
    """The comparator's metric: uplift in binarised positive fraction at 96."""

    if len(labels) < PLATE:
        return None
    chosen = _top(scores, PLATE)
    return statistics.fmean(labels[i] for i in chosen) - statistics.fmean(labels)


def _measured_uplift(values: list[float], scores: list[float]) -> float | None:
    """The plate harness's metric: uplift in mean measured value at 96."""

    if len(values) < PLATE:
        return None
    chosen = _top(scores, PLATE)
    return statistics.fmean(values[i] for i in chosen) - statistics.fmean(values)


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(PREDICTIONS, "rt", encoding="utf-8", newline="") as handle:
        baseline_rows = list(csv.DictReader(handle))
    with gzip.open(EVOLUTION, "rt", encoding="utf-8", newline="") as handle:
        evolution = {
            (r["assay"], r["mutation"]): float(r["global_rank_score"])
            for r in csv.DictReader(handle)
        }
    cache = np.load(CACHE, allow_pickle=False)
    assays_arr, mutations_arr = cache["assay_test"], cache["mutation_test"]
    v11_scores = np.load(ITERATIONS / "v11" / "scores_test.npy")
    v11 = {
        (str(assays_arr[i]), str(mutations_arr[i])): float(v11_scores[i])
        for i in range(len(assays_arr))
    }

    by_assay: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in baseline_rows:
        by_assay[row["assay"]].append(row)
    log(f"{len(baseline_rows):,} held variants across {len(by_assay)} assays")

    rankers = {
        "BLOSUM62": lambda r: float(r["blosum_score"]),
        "v0.22 sequence": lambda r: float(r["sequence_global_score"]),
        "v0.23 released": lambda r: evolution.get((r["assay"], r["mutation"]), 0.0),
        "v11 (0.24)": lambda r: v11.get((r["assay"], r["mutation"]), 0.0),
    }
    fit_class: dict[str, list[float]] = defaultdict(list)
    measured: dict[str, list[float]] = defaultdict(list)
    for assay, items in sorted(by_assay.items()):
        labels = [int(r["label"]) for r in items]
        values = [float(r["raw_dms_score"]) for r in items]
        for name, getter in rankers.items():
            scores = [getter(r) for r in items]
            a = _fit_class_uplift(labels, scores)
            b = _measured_uplift(values, scores)
            if a is not None:
                fit_class[name].append(a)
            if b is not None:
                measured[name].append(b)

    log("")
    log("same held rows, both metrics, first 96 of each assay:")
    log(f"  {'ranker':18s}{'fit-class uplift':>20s}{'measured-value uplift':>24s}")
    for name in rankers:
        log(f"  {name:18s}{statistics.median(fit_class[name]):>+20.4f}"
            f"{statistics.median(measured[name]):>+24.4f}")
    log("")
    log("  the 0.23 comparator reported median first-96 fit-class uplift of")
    log("  +0.141 for BLOSUM62 and +0.286 for v0.22 sequence+structure")

    # Does population depth explain the plate harness result?
    log("")
    log("population-depth ladder: median measured-value uplift at 96 as the")
    log("candidate pool grows, averaged over subsamples of each assay")
    rng = random.Random(20240811)
    ladder: dict[int, dict[str, list[float]]] = {n: defaultdict(list) for n in LADDER}
    for assay, items in sorted(by_assay.items()):
        if len(items) < max(LADDER):
            continue
        values_all = [float(r["raw_dms_score"]) for r in items]
        cached = {name: [getter(r) for r in items] for name, getter in rankers.items()}
        for size in LADDER:
            for _ in range(SUBSAMPLE_REPEATS):
                index = rng.sample(range(len(items)), size)
                values = [values_all[i] for i in index]
                for name in rankers:
                    scores = [cached[name][i] for i in index]
                    uplift = _measured_uplift(values, scores)
                    if uplift is not None:
                        ladder[size][name].append(uplift)
    header = "  " + "pool".ljust(8) + "".join(f"{n:>18s}" for n in rankers)
    log(header)
    for size in LADDER:
        row = "  " + f"{size:,}".ljust(8)
        for name in rankers:
            values = ladder[size][name]
            row += f"{statistics.median(values):>+18.4f}" if values else f"{'-':>18s}"
        log(row)
    gaps = {
        size: statistics.median(ladder[size]["v11 (0.24)"]) - statistics.median(ladder[size]["BLOSUM62"])
        for size in LADDER if ladder[size]["BLOSUM62"]
    }
    log("")
    log("  v11 minus BLOSUM62 at each pool size:")
    for size, gap in gaps.items():
        log(f"    {size:>7,d}  {gap:+.4f}")

    results = {
        "schema_version": "protein-audit-enrichment-reconciliation/1.0",
        "assays": len(by_assay),
        "variants": len(baseline_rows),
        "median_fit_class_uplift": {k: statistics.median(v) for k, v in fit_class.items()},
        "median_measured_uplift": {k: statistics.median(v) for k, v in measured.items()},
        "population_ladder": {
            str(size): {k: statistics.median(v) for k, v in ladder[size].items() if v}
            for size in LADDER
        },
        "v11_minus_blosum_by_pool": {str(k): v for k, v in gaps.items()},
    }
    (OUTPUT / "reconciliation.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    log("")
    log(f"wrote {OUTPUT / 'reconciliation.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
