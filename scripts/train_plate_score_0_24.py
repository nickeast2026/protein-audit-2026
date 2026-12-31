"""Fit and evaluate the combined plate score with leave-one-landscape-out CV.

The shipped ranking is lexicographic, so only the first non-null, non-tied signal
decides an order and every other signal is a tie-break.  Measured against a plain
BLOSUM62 top-96 it is a wash, and the correlation between a plate's own order and
its measured outcome is about zero.  This fits a calibrated combination instead
and asks whether using all the signals at once beats using them in sequence.

Evaluation is leave-one-landscape-out: for each of the five landscapes the model
is fitted on the other four and scores only the held-out one.  The landscapes are
different proteins, so a held landscape shares no parent with training and the
comparison is not inflated by the leakage the 0.24 split audit looked for.

Fitting uses scikit-learn offline.  The exported model is plain coefficients that
``protein_audit.plate_score`` evaluates with the standard library alone.

Run with::

    PYTHONPATH=src python scripts/train_plate_score_0_24.py
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from protein_audit.plate_policy import quantile_threshold, spearman
from protein_audit.plate_score import (
    FEATURE_NAMES,
    OPTIONAL_FEATURES,
    PLATE_SCORE_SCHEMA_VERSION,
    PlateScoreModel,
    build_feature_matrix,
    rank_by_plate_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_plate_policies_0_24 as harness  # noqa: E402


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "plate-score-0.24"
PLATE_SIZE = 96
HIT_QUANTILE = 0.90
# The fit target: is this candidate in the top decile of its own landscape? A
# within-landscape target keeps landscapes with different score scales
# commensurable, which a raw regression target would not.
LABEL_QUANTILE = 0.90


def _log(message: str) -> None:
    print(message, flush=True)


def _landscape(name: str, filename: str) -> dict[str, Any]:
    sequences, targets = harness._rows(harness.SOURCE / filename)
    cache = harness._cache_path(name, sequences)
    if not cache.exists():
        raise SystemExit(
            f"feature cache missing for {name}; run scripts/benchmark_plate_policies_0_24.py first"
        )
    rows = json.loads(gzip.decompress(cache.read_bytes()).decode("utf-8"))["rows"]
    candidates = [
        {
            "blosum": row["blosum"],
            "protein_sol": row["protein_sol"],
            "prescreen": row["prescreen"],
            "production_rank": row["production_rank"],
            "fitness_rank": row["fitness_rank"],
            "fitness_activity": row["fitness_activity"],
            "fitness_binding": row["fitness_binding"],
            "fitness_expression": row["fitness_expression"],
            "fitness_stability": row["fitness_stability"],
            "mutation_count": -len(row["mutations"]),
            "medium_density": -row["medium_findings"] / max(len(sequences[index]), 1),
            "low_density": -row["low_findings"] / max(len(sequences[index]), 1),
        }
        for index, row in enumerate(rows)
    ]
    matrix, order = build_feature_matrix(candidates)
    threshold = quantile_threshold(targets, LABEL_QUANTILE)
    return {
        "name": name,
        "candidates": candidates,
        "matrix": np.asarray(matrix, dtype=np.float64),
        "labels": np.asarray([1 if value >= threshold else 0 for value in targets], dtype=np.int8),
        "targets": targets,
        "order": order,
    }


def _fit(
    matrix: np.ndarray, labels: np.ndarray, weights: np.ndarray
) -> LogisticRegression:
    # Regularised harder than default because equal landscape weighting means the
    # effective sample size is the number of landscapes, not the number of rows.
    estimator = LogisticRegression(
        max_iter=5000, C=0.25, solver="lbfgs", class_weight="balanced", random_state=0
    )
    estimator.fit(matrix, labels, sample_weight=weights)
    return estimator


def _equal_landscape_weights(items: list[dict[str, Any]]) -> np.ndarray:
    """Weight every landscape equally regardless of how many variants it has.

    TrpB alone is 74.8% of the pooled rows and is the one landscape whose signals
    invert. Weighting by row count let it dictate the fit for every other
    landscape, which is how the first attempt scored at the population mean.

    Weights are rescaled so they sum to the total row count. Normalising each
    landscape to sum to 1.0 instead makes the total likelihood weight equal to
    the number of landscapes, which the L2 penalty then swamps: the first attempt
    produced coefficients of order 0.02 and a nearly flat score.
    """

    total_rows = sum(len(item["targets"]) for item in items)
    per_landscape = total_rows / len(items)
    return np.concatenate([
        np.full(len(item["targets"]), per_landscape / len(item["targets"]), dtype=np.float64)
        for item in items
    ])


def _plate_mean(targets: list[float], indices: list[int]) -> float:
    return statistics.fmean(targets[index] for index in indices[:PLATE_SIZE])


def main() -> int:
    landscapes = [
        _landscape(name, filename) for name, filename, _ in harness.DATASETS
    ]
    _log(f"loaded {len(landscapes)} landscapes")
    order = landscapes[0]["order"]
    started = time.perf_counter()

    folds: dict[str, Any] = {}
    for held in landscapes:
        training = [item for item in landscapes if item["name"] != held["name"]]
        train_matrix = np.concatenate([item["matrix"] for item in training])
        train_labels = np.concatenate([item["labels"] for item in training])
        estimator = _fit(train_matrix, train_labels, _equal_landscape_weights(training))
        model = PlateScoreModel(
            intercept=float(estimator.intercept_[0]),
            coefficients={
                name: float(value) for name, value in zip(order, estimator.coef_[0], strict=True)
            },
            model_id=f"plate-score-lolo-without-{held['name']}",
            training_scope={"held_out_landscape": held["name"]},
            validation={},
        )
        ranked = rank_by_plate_score(held["candidates"], model)
        targets = held["targets"]
        blosum_order = sorted(
            range(len(targets)),
            key=lambda index: (-held["candidates"][index]["blosum"], index),
        )
        profile_order = harness.policy_rank_profile_top96(
            [
                harness.Candidate(
                    sequence="", target=targets[index], blosum=c["blosum"],
                    protein_sol=c["protein_sol"], prescreen=c["prescreen"],
                    production_rank=c["production_rank"], fitness_rank=c["fitness_rank"],
                    fitness_activity=c["fitness_activity"], fitness_binding=c["fitness_binding"],
                    fitness_expression=c["fitness_expression"],
                    fitness_stability=c["fitness_stability"],
                    high_findings=0, medium_findings=0, low_findings=0,
                )
                for index, c in enumerate(held["candidates"])
            ],
            0,
        )
        hit_threshold = quantile_threshold(targets, HIT_QUANTILE)
        scores_for_spearman = [
            -ranked.index(index) if index in set(ranked[:PLATE_SIZE]) else 0
            for index in range(len(targets))
        ]
        selected = ranked[:PLATE_SIZE]
        folds[held["name"]] = {
            "model": model.to_dict(),
            "population_mean": statistics.fmean(targets),
            "learned_plate_mean": _plate_mean(targets, ranked),
            "blosum_plate_mean": _plate_mean(targets, blosum_order),
            "rank_profile_plate_mean": _plate_mean(targets, profile_order.indices),
            "learned_hit_rate": sum(
                targets[index] >= hit_threshold for index in selected
            ) / PLATE_SIZE,
            "blosum_hit_rate": sum(
                targets[index] >= hit_threshold for index in blosum_order[:PLATE_SIZE]
            ) / PLATE_SIZE,
            "rank_profile_hit_rate": sum(
                targets[index] >= hit_threshold for index in profile_order.indices
            ) / PLATE_SIZE,
            "learned_in_plate_spearman": spearman(
                [float(-position) for position in range(len(selected))],
                [targets[index] for index in selected],
            ),
            "learned_plate_max": max(targets[index] for index in selected),
            "blosum_plate_max": max(targets[index] for index in blosum_order[:PLATE_SIZE]),
            "rank_profile_plate_max": max(targets[index] for index in profile_order.indices),
        }
        _log(
            f"  {held['name']:9s} learned {folds[held['name']]['learned_plate_mean']:.4g} "
            f"blosum {folds[held['name']]['blosum_plate_mean']:.4g} "
            f"profile {folds[held['name']]['rank_profile_plate_mean']:.4g}"
        )

    full = _fit(
        np.concatenate([item["matrix"] for item in landscapes]),
        np.concatenate([item["labels"] for item in landscapes]),
        _equal_landscape_weights(landscapes),
    )
    released = PlateScoreModel(
        intercept=float(full.intercept_[0]),
        coefficients={
            name: float(value) for name, value in zip(order, full.coef_[0], strict=True)
        },
        model_id="plate-score-logistic-v1",
        training_scope={
            "landscapes": [item["name"] for item in landscapes],
            "rows": int(sum(len(item["targets"]) for item in landscapes)),
            "label": f"top {1 - LABEL_QUANTILE:.0%} of each landscape",
            "row_weighting": "each landscape weighted equally, not by variant count",
            "evaluation": "leave-one-landscape-out; the released fit uses all five",
        },
        validation={
            "leave_one_landscape_out": {
                name: {
                    key: value for key, value in fold.items() if key != "model"
                }
                for name, fold in folds.items()
            }
        },
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "plate_score_v1.json.gz").write_bytes(
        gzip.compress(json.dumps(released.to_dict(), indent=2, sort_keys=True).encode("utf-8"))
    )
    results = {
        "schema_version": PLATE_SCORE_SCHEMA_VERSION,
        "folds": folds,
        "released_model": released.to_dict(),
        "elapsed_seconds": round(time.perf_counter() - started, 1),
    }
    (OUTPUT / "plate-score-results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# Combined plate score (0.24)",
        "",
        "The shipped ranking is a lexicographic tie-break chain: the first non-null, non-tied",
        "signal decides the order and the rest only break ties. This fits a calibrated logistic",
        "combination of the same signals, rank-normalised within each campaign, and asks whether",
        "using them together beats using them in sequence.",
        "",
        "Leave-one-landscape-out: each row is scored by a model fitted on the other four",
        "landscapes only. The landscapes are different proteins, so a held landscape shares no",
        "parent with training.",
        "",
        "## Plate mean",
        "",
        "| Landscape | Population | BLOSUM62 | rank_profile | **Learned** | vs BLOSUM62 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    wins = 0
    for name, fold in folds.items():
        delta = fold["learned_plate_mean"] - fold["blosum_plate_mean"]
        wins += delta > 0
        lines.append(
            f"| {name} | {fold['population_mean']:.4g} | {fold['blosum_plate_mean']:.4g} | "
            f"{fold['rank_profile_plate_mean']:.4g} | **{fold['learned_plate_mean']:.4g}** | "
            f"{delta:+.4g} |"
        )
    lines += [
        "",
        f"The learned score beats BLOSUM62 on **{wins} of {len(folds)}** landscapes.",
        "",
        "## Hit rate above the population 90th percentile",
        "",
        "| Landscape | BLOSUM62 | rank_profile | **Learned** |",
        "| --- | --- | --- | --- |",
    ]
    for name, fold in folds.items():
        lines.append(
            f"| {name} | {fold['blosum_hit_rate']:.1%} | {fold['rank_profile_hit_rate']:.1%} | "
            f"**{fold['learned_hit_rate']:.1%}** |"
        )
    lines += [
        "",
        "## Best single well, and order within the plate",
        "",
        "| Landscape | BLOSUM62 max | rank_profile max | **Learned max** | Learned in-plate Spearman |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, fold in folds.items():
        rho = fold["learned_in_plate_spearman"]
        lines.append(
            f"| {name} | {fold['blosum_plate_max']:.4g} | {fold['rank_profile_plate_max']:.4g} | "
            f"**{fold['learned_plate_max']:.4g}** | "
            f"{'—' if rho is None else f'{rho:+.3f}'} |"
        )
    lines += [
        "",
        "In-plate Spearman is the correlation between the order the policy proposes for the 96",
        "selected wells and what they measured. The lexicographic chain scores about zero on this",
        "because a tie-break carries no gradient; a calibrated score is the only one of these that",
        "can be non-trivially ordered.",
        "",
        "## Fitted coefficients",
        "",
        "Positive means higher is better, on within-campaign percentiles.",
        "",
        "| Signal | Coefficient |",
        "| --- | --- |",
    ]
    for name, value in sorted(
        released.coefficients.items(), key=lambda item: -abs(item[1])
    ):
        lines.append(f"| `{name}` | {value:+.4f} |")
    lines += [
        "",
        "## Limits",
        "",
        "- Five landscapes, all fixed-construct mutation libraries measuring activity, binding or",
        "  fitness. Four folds of training data is a small basis for a twenty-coefficient fit.",
        "- The label is the top decile of each landscape, so the score ranks within a campaign.",
        "  It is not a probability of experimental success for any individual candidate.",
        "- Not wired into campaign ranking. This measures whether the combination is worth",
        "  adopting; adopting it is a separate decision.",
        "",
    ]
    (OUTPUT / "PLATE_SCORE.md").write_text("\n".join(lines), encoding="utf-8")
    _log(f"wrote {OUTPUT / 'PLATE_SCORE.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
