"""Is the within-plate ordering fixable, or is there nothing there to order?

The plate benchmark reports within-plate Spearman near zero on every landscape,
for the shipped ranking and for BLOSUM62 alike. That is a real limitation - the
tool picks a good set of 96 and cannot say which of the 96 is best - but it is
not automatically a modelling failure. Selecting the top 96 by a score compresses
the range of that score almost to nothing, and a correlation measured inside a
sliver of the range collapses even when the underlying ranker is good. That is
range restriction, and it would happen to a perfect model too.

So before trying to fix it, this separates three possibilities:

1. **Nothing to rank.** The 96 have near-identical true values, so any ordering
   is noise. Measured by the spread of measured values inside the plate.
2. **Something to rank, but no feature knows it.** The true values vary, and no
   available signal predicts that variation even when fitted directly on the
   plate. This is unfixable with the current evidence.
3. **Something to rank, and something knows it.** A model fitted on within-plate
   rows finds signal the selection score is throwing away. This is fixable.

Case 3 needs an honest estimate, which means fitting and scoring out of fold
inside the plate rather than in sample. In-sample correlation on 96 rows with
several features is close to guaranteed and means nothing.

Run with::

    PYTHONPATH=src;scripts python scripts/within_plate_signal_0_24.py
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_plate_policies_0_24 import (  # noqa: E402
    DATASETS,
    build_candidates,
    policy_blosum,
    policy_rank_profile_top96,
)

from protein_audit.plate_policy import spearman  # noqa: E402


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "within-plate-0.24"
FOLDS = 8


def log(message: str) -> None:
    print(message, flush=True)


def _features(candidate: Any) -> list[float]:
    """Everything the selection already computes, as plain floats.

    A missing head becomes 0.0 with a companion indicator, so 'absent' and
    'zero' stay distinguishable to a linear model.
    """

    values: list[float] = [
        candidate.blosum,
        candidate.protein_sol,
        float(len(candidate.mutations)),
        float(candidate.high_findings),
        float(candidate.medium_findings),
        float(candidate.low_findings),
        float(len(candidate.sequence)),
    ]
    for name in (
        "prescreen", "production_rank", "fitness_rank", "fitness_activity",
        "fitness_binding", "fitness_expression", "fitness_stability",
    ):
        raw = getattr(candidate, name)
        values.append(0.0 if raw is None else float(raw))
        values.append(0.0 if raw is None else 1.0)
    return values


def _ridge(matrix: list[list[float]], targets: list[float], penalty: float) -> list[float]:
    """Ridge by normal equations, standardised, stdlib only.

    96 rows and 21 features is exactly where an unpenalised fit memorises, so the
    penalty is not optional here.
    """

    width = len(matrix[0])
    means = [statistics.fmean(column) for column in zip(*matrix)]
    spreads = []
    for index, column in enumerate(zip(*matrix)):
        deviation = statistics.pstdev(column)
        spreads.append(deviation if deviation > 1e-12 else 1.0)
    scaled = [
        [(row[index] - means[index]) / spreads[index] for index in range(width)]
        for row in matrix
    ]
    centre = statistics.fmean(targets)
    centred = [value - centre for value in targets]
    gram = [[0.0] * width for _ in range(width)]
    moment = [0.0] * width
    for row, target in zip(scaled, centred, strict=True):
        for i in range(width):
            moment[i] += row[i] * target
            for j in range(width):
                gram[i][j] += row[i] * row[j]
    for i in range(width):
        gram[i][i] += penalty
    # Gaussian elimination with partial pivoting.
    augmented = [gram[i][:] + [moment[i]] for i in range(width)]
    for column in range(width):
        pivot = max(range(column, width), key=lambda r: abs(augmented[r][column]))
        if abs(augmented[pivot][column]) < 1e-12:
            continue
        augmented[column], augmented[pivot] = augmented[pivot], augmented[column]
        divisor = augmented[column][column]
        augmented[column] = [value / divisor for value in augmented[column]]
        for other in range(width):
            if other == column:
                continue
            factor = augmented[other][column]
            if factor:
                augmented[other] = [
                    a - factor * b for a, b in zip(augmented[other], augmented[column])
                ]
    weights = [augmented[i][width] for i in range(width)]
    return [means, spreads, weights, [centre]]


def _apply(model: list[Any], row: list[float]) -> float:
    means, spreads, weights, centre = model
    return centre[0] + sum(
        (row[index] - means[index]) / spreads[index] * weights[index]
        for index in range(len(weights))
    )


def _out_of_fold(
    matrix: list[list[float]], targets: list[float], penalty: float
) -> list[float]:
    """Scores from models that never saw the row they are scoring."""

    predictions = [0.0] * len(targets)
    for fold in range(FOLDS):
        held = [index for index in range(len(targets)) if index % FOLDS == fold]
        kept = [index for index in range(len(targets)) if index % FOLDS != fold]
        if len(kept) < 12 or not held:
            continue
        model = _ridge([matrix[i] for i in kept], [targets[i] for i in kept], penalty)
        for index in held:
            predictions[index] = _apply(model, matrix[index])
    return predictions


def _analyse(name: str, candidates: list[Any]) -> dict[str, Any]:
    targets = [candidate.target for candidate in candidates]
    population_spread = statistics.pstdev(targets)
    entry: dict[str, Any] = {
        "candidates": len(candidates),
        "population_stdev": population_spread,
        "plates": {},
    }
    log(f"== {name}: {len(candidates):,} candidates, population sd {population_spread:.4f}")
    for policy_name, policy in (
        ("rank_profile_top96", policy_rank_profile_top96),
        ("blosum62_top96", policy_blosum),
    ):
        selection = policy(candidates, 2024)
        indices = list(selection.indices)
        plate_targets = [targets[index] for index in indices]
        plate_spread = statistics.pstdev(plate_targets)
        selection_scores = (
            [selection.scores[position] for position in range(len(indices))]
            if selection.scores else None
        )
        matrix = [_features(candidates[index]) for index in indices]
        best: dict[str, Any] | None = None
        for penalty in (1.0, 10.0, 50.0, 200.0):
            predictions = _out_of_fold(matrix, plate_targets, penalty)
            rho = spearman(predictions, plate_targets)
            if best is None or abs(rho) > abs(best["spearman"]):
                best = {"penalty": penalty, "spearman": rho}
        in_sample_model = _ridge(matrix, plate_targets, 10.0)
        in_sample = spearman(
            [_apply(in_sample_model, row) for row in matrix], plate_targets
        )
        current = spearman(selection_scores, plate_targets) if selection_scores else None
        spread_ratio = plate_spread / population_spread if population_spread else None
        entry["plates"][policy_name] = {
            "plate_stdev": plate_spread,
            "plate_stdev_as_fraction_of_population": spread_ratio,
            "plate_min": min(plate_targets),
            "plate_max": max(plate_targets),
            "current_within_plate_spearman": current,
            "refit_out_of_fold_spearman": best["spearman"],
            "refit_penalty": best["penalty"],
            "refit_in_sample_spearman": in_sample,
        }
        log(f"   {policy_name:20s} plate sd {plate_spread:.4f} "
            f"({spread_ratio:.0%} of population)  "
            f"current {current:+.4f}" if current is not None else
            f"   {policy_name:20s} plate sd {plate_spread:.4f}")
        log(f"   {'':20s} refit out-of-fold {best['spearman']:+.4f}  "
            f"(in sample {in_sample:+.4f}, which is why out-of-fold is the number)")
    return entry


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "schema_version": "protein-audit-within-plate-signal/1.0",
        "question": (
            "Selecting the top 96 by a score compresses that score's range, so a "
            "near-zero within-plate correlation is what range restriction predicts "
            "even from a good ranker. This asks whether the measured values inside "
            "the plate vary at all, and whether anything available predicts that "
            "variation when fitted directly on the plate and scored out of fold."
        ),
        "folds": FOLDS,
        "datasets": {},
    }
    for name, filename, _ in DATASETS:
        candidates, _ = build_candidates(name, filename)
        results["datasets"][name] = _analyse(name, candidates)
    path = OUTPUT / "within-plate-signal.json"
    path.write_text(json.dumps(results, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
