"""Does the ESM-2 extra change the plate, or only the ranking?

The extra costs 2.5 GB of weights and a torch dependency, against a runtime that
is otherwise stdlib-only. It buys +0.0321 mean per-assay Spearman and first place
of 97 in the head-to-head. It also buys +0.0438 of measured-value uplift at 96 -
and +0.0090 of fit-class uplift, which spans zero.

Spearman scores the whole ranking. A user buys 96 wells. Between those two facts
sits the question nobody has asked: **do the two rankers select the same 96?** If
the plates overlap almost completely then the extra is paying to reorder a set it
barely changes - and within-plate order was just measured, across 38 assays, as
worth almost nothing.

Three things are measured here, all on the 38 held assays:

``overlap``
    how many of the 96 wells the two rankers agree on, per assay.
``uplift at k``
    both metrics at k of 8, 24, 48 and 96. A funnel that advances the best 8 of a
    plate is a different question from one that assays all 96, and an advantage
    that only appears at k=96 is not the same product as one that grows at k=8.
``concentration``
    whether the Spearman gain is broad or carried by a few assays, which is how
    BLOSUM62's within-plate mean turned out to be one landscape wearing a trench
    coat.

Run with::

    PYTHONPATH=src;scripts python scripts/esm2_worth_it_0_26.py
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import statistics
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).parents[1]
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
RELEASED = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "test-predictions.csv.gz"
WITH_ESM2 = ROOT / "validation" / "head-iteration-0.24" / "v11" / "scores_test.npy"
OUTPUT = ROOT / "validation" / "esm2-worth-it-0.26"
DEPTHS = (8, 24, 48, 96)
DRAWS = 4000
SEED = 20260814
# Recorded elsewhere, restated so this file can be read alone.
SPEARMAN_GAIN = 0.0321
WEIGHTS_GB = 2.5


def log(message: str) -> None:
    print(message, flush=True)


def _top(scores: np.ndarray, rows: np.ndarray, depth: int) -> np.ndarray:
    return rows[np.argsort(-scores[rows], kind="stable")[:depth]]


def _paired(
    a: list[float], b: list[float], generator: random.Random
) -> dict[str, Any]:
    """Bootstrap both the mean and the median of the paired difference.

    They answer different questions and here they disagree. A mean clear of zero
    alongside a median that is not says the advantage is carried by a few large
    wins rather than felt on a typical protein - which is what a user planning a
    single campaign needs to know, and what reporting the mean alone would hide.
    """

    differences = [x - y for x, y in zip(a, b, strict=True)]
    count = len(differences)
    means, medians = [], []
    for _ in range(DRAWS):
        draw = [differences[generator.randrange(count)] for _ in range(count)]
        means.append(statistics.fmean(draw))
        medians.append(statistics.median(draw))
    means.sort()
    medians.sort()
    low, high = means[int(0.025 * DRAWS)], means[int(0.975 * DRAWS) - 1]
    median_low = medians[int(0.025 * DRAWS)]
    median_high = medians[int(0.975 * DRAWS) - 1]
    return {
        "mean_difference": statistics.fmean(differences),
        "interval_95": [low, high],
        "distinguishable_from_zero": low > 0.0 or high < 0.0,
        "median_difference": statistics.median(differences),
        "median_interval_95": [median_low, median_high],
        "median_distinguishable_from_zero": median_low > 0.0 or median_high < 0.0,
        "better_on": sum(1 for d in differences if d > 0),
        "of": count,
    }


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = np.load(CACHE, allow_pickle=False)
    target, assays = cache["target_test"], cache["assay_test"]
    labels = cache["label_test"].astype(np.float64)

    with gzip.open(RELEASED, "rt", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(target):
        raise SystemExit("the released prediction file is not aligned to the cache")
    for position in range(0, len(rows), 5000):
        if rows[position]["assay"] != str(assays[position]):
            raise SystemExit("the released prediction file is out of order")
    stdlib = np.asarray([float(r["global_rank_score"]) for r in rows])
    extra = np.load(WITH_ESM2).astype(np.float64)

    grouped: dict[str, list[int]] = {}
    for position, assay in enumerate(assays):
        grouped.setdefault(str(assay), []).append(position)
    usable = {a: np.asarray(v) for a, v in grouped.items() if len(v) >= max(DEPTHS)}
    log(f"{len(usable)} assays hold at least {max(DEPTHS)} variants")

    overlap: dict[str, dict[str, float]] = {}
    value: dict[int, dict[str, list[float]]] = {d: {"stdlib": [], "extra": []} for d in DEPTHS}
    fit: dict[int, dict[str, list[float]]] = {d: {"stdlib": [], "extra": []} for d in DEPTHS}
    for assay, indices in sorted(usable.items()):
        population_value = float(target[indices].mean())
        population_fit = float(labels[indices].mean())
        for depth in DEPTHS:
            a = _top(stdlib, indices, depth)
            b = _top(extra, indices, depth)
            if depth == max(DEPTHS):
                shared = len(set(a.tolist()) & set(b.tolist()))
                overlap[assay] = {
                    "shared_wells": shared,
                    "share": shared / depth,
                    "variants": int(len(indices)),
                }
            value[depth]["stdlib"].append(float(target[a].mean()) - population_value)
            value[depth]["extra"].append(float(target[b].mean()) - population_value)
            fit[depth]["stdlib"].append(float(labels[a].mean()) - population_fit)
            fit[depth]["extra"].append(float(labels[b].mean()) - population_fit)

    shares = [entry["share"] for entry in overlap.values()]
    log("")
    log(f"plate overlap at 96: mean {statistics.fmean(shares):.1%}, "
        f"median {statistics.median(shares):.1%}, "
        f"range {min(shares):.1%} to {max(shares):.1%}")
    identical = sum(1 for s in shares if s == 1.0)
    log(f"  identical plates on {identical} of {len(shares)} assays; "
        f"the extra changes at least one well on {len(shares) - identical}")

    generator = random.Random(SEED)
    depths: dict[str, Any] = {}
    log("")
    log(f"{'k':>4s}{'value uplift, mean':>26s}{'value uplift, median':>26s}"
        f"{'fit-class':>12s}{'better':>10s}")
    for depth in DEPTHS:
        v = _paired(value[depth]["extra"], value[depth]["stdlib"], generator)
        f = _paired(fit[depth]["extra"], fit[depth]["stdlib"], generator)
        depths[str(depth)] = {
            "measured_value": v,
            "fit_class": f,
            "stdlib_value_uplift": statistics.fmean(value[depth]["stdlib"]),
            "extra_value_uplift": statistics.fmean(value[depth]["extra"]),
            "stdlib_fit_uplift": statistics.fmean(fit[depth]["stdlib"]),
            "extra_fit_uplift": statistics.fmean(fit[depth]["extra"]),
        }
        log(f"{depth:>4d}"
            f"{v['mean_difference']:>+11.4f} "
            f"[{v['interval_95'][0]:+.4f}, {v['interval_95'][1]:+.4f}]"
            f"{'*' if v['distinguishable_from_zero'] else ' '}"
            f"{v['median_difference']:>+10.4f} "
            f"[{v['median_interval_95'][0]:+.4f}, {v['median_interval_95'][1]:+.4f}]"
            f"{'*' if v['median_distinguishable_from_zero'] else ' '}"
            f"{f['mean_difference']:>+11.4f}"
            f"{'*' if f['distinguishable_from_zero'] else ' '}"
            f"{v['better_on']:>6d}/{v['of']}")
    log("  * interval clear of zero")

    # Is the advantage broad, or a few assays wearing a trench coat?
    at_96 = [e - s for e, s in zip(value[96]["extra"], value[96]["stdlib"], strict=True)]
    ordered = sorted(at_96, reverse=True)
    top_three = sum(ordered[:3])
    total = sum(at_96)
    concentration = {
        "assays_helped": sum(1 for d in at_96 if d > 0),
        "assays_harmed": sum(1 for d in at_96 if d < 0),
        "assays": len(at_96),
        "largest_three_gains": ordered[:3],
        "share_of_total_gain_from_the_largest_three":
            (top_three / total) if total > 0 else None,
        "median_difference": statistics.median(at_96),
    }
    log("")
    log(f"value uplift at 96 improves on {concentration['assays_helped']} assays, "
        f"worsens on {concentration['assays_harmed']}, "
        f"median {concentration['median_difference']:+.4f}")
    if concentration["share_of_total_gain_from_the_largest_three"] is not None:
        log(f"  the three largest gains account for "
            f"{concentration['share_of_total_gain_from_the_largest_three']:.0%} "
            f"of the total")

    payload = {
        "schema_version": "protein-audit-esm2-worth-it/1.0",
        "question": (
            "the ESM-2 extra costs 2.5 GB and a torch dependency and buys +0.0321 "
            "Spearman. This asks whether it changes the 96 wells a user actually "
            "buys, and at what depth any advantage appears"
        ),
        "assays": len(usable),
        "weights_gb": WEIGHTS_GB,
        "spearman_gain": SPEARMAN_GAIN,
        "plate_overlap_at_96": {
            "mean_share": statistics.fmean(shares),
            "median_share": statistics.median(shares),
            "minimum_share": min(shares),
            "maximum_share": max(shares),
            "identical_plates": identical,
            "per_assay": overlap,
        },
        "by_depth": depths,
        "concentration_at_96": concentration,
    }
    clear = [d for d in DEPTHS if depths[str(d)]["measured_value"]["distinguishable_from_zero"]]
    payload["depths_where_value_uplift_is_clear_of_zero"] = clear
    payload["conclusion"] = (
        f"the two rankers agree on {statistics.fmean(shares):.0%} of the plate on "
        f"average. Measured-value uplift is clear of zero at "
        f"{', '.join(f'k={d}' for d in clear) if clear else 'no depth'}; fit-class "
        f"uplift at "
        f"{', '.join(str(d) for d in DEPTHS if depths[str(d)]['fit_class']['distinguishable_from_zero']) or 'no depth'}."
    )
    path = OUTPUT / "esm2-worth-it.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(payload["conclusion"])
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
