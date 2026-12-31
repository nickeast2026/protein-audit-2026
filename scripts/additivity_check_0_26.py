"""Is the multi-site score just the mean of its single-mutant scores?

`mutation_interaction.py` rests on an unrecorded claim: that on a 3,600-variant
sample of one combinatorial library, the mean of the constituent single-mutant
scores reproduced the model's own multi-site output at Spearman 0.88-0.94. If
that holds, the shipped heads are doing first-order arithmetic on multi-site
variants and calling it a prediction, and withholding the rank when mutated
positions can interact is the right response.

The claim had no payload, no script and no named library, so this measures it.

**The base is not the original sample**, which was not recorded. This uses every
held ProteinGym assay where a multi-site variant has all of its constituent
singles present in the same assay and scored by the same model: 4,510 doubles
across five libraries, against the released `global_rank_score`. Where the
original number came from cannot be checked; whether the phenomenon is real can.

**The control the claim omits.** A model being additive is only a defect if the
biology is not. If real epistasis is weak in these libraries then an additive
model is not approximating badly, it is right, and withholding its rank costs
information for nothing. So the identical statistic is computed on the measured
outcomes: mean of the constituent singles' measured values against the measured
multi-site value. The difference between the two is the finding - anything else
is a number without a scale.

Run with::

    PYTHONPATH=src;scripts python scripts/additivity_check_0_26.py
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
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
RELEASED = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "test-predictions.csv.gz"
OUTPUT = ROOT / "validation" / "additivity-0.26"
MINIMUM_COVERED = 100
DRAWS = 4000
SEED = 20260814
# The range asserted in mutation_interaction.py and the CHANGELOG.
CLAIMED = (0.88, 0.94)
# Columns the released model emits, all three checked because the claim does not
# say which output it meant.
SCORES = ("global_rank_score", "global_calibrated_probability", "endpoint_rank_score")


def log(message: str) -> None:
    print(message, flush=True)


def _tied_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        stop = position
        while (stop + 1 < len(order)
               and values[order[stop + 1]] == values[order[position]]):
            stop += 1
        shared = (position + stop) / 2.0
        for index in range(position, stop + 1):
            ranks[order[index]] = shared
        position = stop + 1
    return ranks


def _spearman(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3:
        return None
    x, y = _tied_ranks(a), _tied_ranks(b)
    mx, my = statistics.fmean(x), statistics.fmean(y)
    dx = [v - mx for v in x]
    dy = [v - my for v in y]
    nx = sum(v * v for v in dx) ** 0.5
    ny = sum(v * v for v in dy) ** 0.5
    if nx < 1e-12 or ny < 1e-12:
        return None
    return sum(p * q for p, q in zip(dx, dy)) / (nx * ny)


def _interval(values: list[float], generator: random.Random) -> list[float]:
    draws = sorted(
        statistics.fmean(values[generator.randrange(len(values))]
                         for _ in range(len(values)))
        for _ in range(DRAWS)
    )
    return [draws[int(0.025 * DRAWS)], draws[int(0.975 * DRAWS) - 1]]


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = np.load(CACHE, allow_pickle=False)
    target, assays, mutations = (
        cache["target_test"], cache["assay_test"], cache["mutation_test"]
    )
    with gzip.open(RELEASED, "rt", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(target):
        raise SystemExit("the released prediction file is not aligned to the cache")
    for position in range(0, len(rows), 5000):
        if rows[position]["assay"] != str(assays[position]):
            raise SystemExit("the released prediction file is out of order")

    # assay -> label -> {score column: value, "measured": value}
    table: dict[str, dict[str, dict[str, float]]] = defaultdict(dict)
    for index, row in enumerate(rows):
        entry = {name: float(row[name]) for name in SCORES}
        entry["measured"] = float(target[index])
        table[str(assays[index])][str(mutations[index])] = entry

    per_assay: list[dict[str, Any]] = []
    pooled: dict[str, list[float]] = {name: [] for name in (*SCORES, "measured")}
    for assay, labels in sorted(table.items()):
        singles = {k for k in labels if ":" not in k}
        covered = [
            k for k in labels
            if ":" in k and all(part in singles for part in k.split(":"))
        ]
        if len(covered) < MINIMUM_COVERED:
            continue
        entry: dict[str, Any] = {
            "assay": assay,
            "covered_multi_site_variants": len(covered),
            "singles_present": len(singles),
            "sites": sorted({k.count(":") + 1 for k in covered}),
        }
        for name in (*SCORES, "measured"):
            observed = [labels[k][name] for k in covered]
            additive = [
                statistics.fmean(labels[part][name] for part in k.split(":"))
                for k in covered
            ]
            value = _spearman(additive, observed)
            entry[name] = value
            if value is not None:
                pooled[name].append(value)
        per_assay.append(entry)

    log(f"{len(per_assay)} libraries with at least {MINIMUM_COVERED} covered "
        f"multi-site variants")
    log("")
    log(f"{'library':40s}{'n':>7s}{'model':>9s}{'measured':>10s}{'excess':>9s}")
    for entry in per_assay:
        excess = entry["global_rank_score"] - entry["measured"]
        log(f"{entry['assay'][:40]:40s}{entry['covered_multi_site_variants']:>7,d}"
            f"{entry['global_rank_score']:>+9.4f}{entry['measured']:>+10.4f}"
            f"{excess:>+9.4f}")

    generator = random.Random(SEED)
    model = pooled["global_rank_score"]
    measured = pooled["measured"]
    excess = [m - d for m, d in zip(model, measured, strict=True)]
    summary = {
        "model_mean": statistics.fmean(model),
        "model_range": [min(model), max(model)],
        "measured_mean": statistics.fmean(measured),
        "measured_range": [min(measured), max(measured)],
        "excess_additivity_mean": statistics.fmean(excess),
        "excess_additivity_interval_95": _interval(excess, generator),
        "libraries": len(model),
        "variants": sum(e["covered_multi_site_variants"] for e in per_assay),
    }
    summary["excess_distinguishable_from_zero"] = (
        summary["excess_additivity_interval_95"][0] > 0
        or summary["excess_additivity_interval_95"][1] < 0
    )
    low, high = CLAIMED
    within = [v for v in model if low <= v <= high]
    reproduction = {
        "claimed_range": list(CLAIMED),
        "libraries_inside_the_claimed_range": len(within),
        "libraries": len(model),
        "claim_is_representative": statistics.fmean(model) >= low,
        "note": (
            "the original sample was not recorded, so this is the phenomenon "
            "re-measured on a stated base rather than the same number recomputed"
        ),
    }

    log("")
    log(f"model additivity   mean {summary['model_mean']:+.4f}  "
        f"range [{summary['model_range'][0]:+.4f}, {summary['model_range'][1]:+.4f}]")
    log(f"measured additivity mean {summary['measured_mean']:+.4f}  "
        f"range [{summary['measured_range'][0]:+.4f}, {summary['measured_range'][1]:+.4f}]")
    log(f"excess (model - measured) {summary['excess_additivity_mean']:+.4f} "
        f"95% [{summary['excess_additivity_interval_95'][0]:+.4f}, "
        f"{summary['excess_additivity_interval_95'][1]:+.4f}]"
        + ("  clear of zero" if summary["excess_distinguishable_from_zero"]
           else "  spans zero"))
    log(f"{len(within)} of {len(model)} libraries fall inside the claimed "
        f"{low}-{high} range")

    payload = {
        "schema_version": "protein-audit-additivity/1.0",
        "question": (
            "mutation_interaction.py withholds the multi-site rank on the basis of an "
            "unrecorded claim that the model's multi-site output is reproduced by the "
            "mean of its single-mutant scores at Spearman 0.88-0.94. This measures it, "
            "and measures the same statistic on the outcomes so the model's additivity "
            "has something to be compared against"
        ),
        "base": (
            "every held assay with at least "
            f"{MINIMUM_COVERED} multi-site variants whose constituent singles are all "
            "present in the same assay and scored by the same released model"
        ),
        "not_the_original_sample": (
            "the claim names no library and no script; the 3,600-variant sample cannot "
            "be identified, so this re-measures the phenomenon on a stated base"
        ),
        "score_columns_checked": list(SCORES),
        "per_assay": per_assay,
        "summary": summary,
        "reproduction": reproduction,
        "other_score_columns": {
            name: {
                "mean": statistics.fmean(pooled[name]),
                "range": [min(pooled[name]), max(pooled[name])],
            }
            for name in SCORES
        },
    }
    payload["conclusion"] = (
        f"across {summary['libraries']} libraries and {summary['variants']:,} "
        f"multi-site variants the model's output is reproduced by the mean of its "
        f"single-mutant scores at Spearman {summary['model_mean']:+.4f}. The measured "
        f"outcomes are reproduced the same way at {summary['measured_mean']:+.4f}. The "
        f"model is {summary['excess_additivity_mean']:+.4f} more additive than the "
        f"biology, "
        + ("which the resampled interval separates from zero."
           if summary["excess_distinguishable_from_zero"]
           else "which the resampled interval does not separate from zero.")
    )
    path = OUTPUT / "additivity.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(payload["conclusion"])
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
