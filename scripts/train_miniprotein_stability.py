"""Train, calibrate, export and independently test the compact stability model.

Training requires numpy, scipy and scikit-learn. Runtime inference does not.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import statistics
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
import sklearn.ensemble._hist_gradient_boosting.binning as binning
import sklearn.ensemble._hist_gradient_boosting.gradient_boosting as gradient_boosting
from sklearn.ensemble import HistGradientBoostingRegressor

from protein_audit.stability import stability_features


gradient_boosting._openmp_effective_n_threads = lambda *args, **kwargs: 1
binning._openmp_effective_n_threads = lambda *args, **kwargs: 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(source: Path) -> dict[str, list[dict[str, Any]]]:
    return {
        split: json.loads((source / f"stability_{split}.json").read_text(encoding="utf-8"))
        for split in ("train", "valid", "test")
    }


def _matrix(rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    return (
        np.asarray([stability_features(str(row["primary"])) for row in rows], dtype=np.float32),
        np.asarray([float(row["stability_score"][0]) for row in rows], dtype=np.float32),
    )


def _export_tree(predictor: Any) -> dict[str, list[Any]]:
    nodes = predictor.nodes
    return {
        "feature": [int(value) for value in nodes["feature_idx"]],
        "threshold": [float(value) for value in nodes["num_threshold"]],
        "left": [int(value) for value in nodes["left"]],
        "right": [int(value) for value in nodes["right"]],
        "value": [float(value) for value in nodes["value"]],
        "count": [int(value) for value in nodes["count"]],
        "leaf": [bool(value) for value in nodes["is_leaf"]],
    }


def _raw_predict(features: list[float], exported: dict[str, Any]) -> float:
    features = [struct.unpack("<f", struct.pack("<f", value))[0] for value in features]
    value = float(exported["baseline"])
    for tree in exported["trees"]:
        node = 0
        while not tree["leaf"][node]:
            feature = tree["feature"][node]
            node = tree["left"][node] if features[feature] <= tree["threshold"][node] else tree["right"][node]
        value += tree["value"][node]
    return value


def _support(features: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    fraction = ((features >= low) & (features <= high)).mean(axis=1)
    return np.where(fraction >= 0.99, "high", np.where(fraction >= 0.95, "moderate", "low"))


def _bootstrap_plate(population: list[float], observed: float, size: int) -> dict[str, float]:
    generator = random.Random(20260808)
    means = [statistics.fmean(generator.sample(population, size)) for _ in range(10_000)]
    return {
        "random_mean": statistics.fmean(means),
        "random_95pct_low": float(np.quantile(means, 0.025)),
        "random_95pct_high": float(np.quantile(means, 0.975)),
        "one_sided_empirical_p": (1 + sum(value >= observed for value in means)) / 10_001,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    args = parser.parse_args()
    splits = _load(args.source)
    matrices = {split: _matrix(rows) for split, rows in splits.items()}
    train_x, train_y = matrices["train"]
    valid_x, valid_y = matrices["valid"]
    test_x, test_y = matrices["test"]
    estimator = HistGradientBoostingRegressor(
        max_iter=220, max_leaf_nodes=31, l2_regularization=2.0,
        learning_rate=0.06, random_state=42,
    )
    estimator.fit(train_x, train_y)
    valid_prediction = estimator.predict(valid_x)
    test_prediction = estimator.predict(test_x)
    low = np.quantile(train_x, 0.01, axis=0)
    high = np.quantile(train_x, 0.99, axis=0)
    valid_support = _support(valid_x, low, high)
    test_support = _support(test_x, low, high)
    calibration: dict[str, dict[str, float | int]] = {}
    for label in ("high", "moderate", "low"):
        errors = np.abs(valid_prediction[valid_support == label] - valid_y[valid_support == label])
        if not len(errors):
            errors = np.abs(valid_prediction - valid_y)
        calibration[label] = {
            "count": int(len(errors)),
            "absolute_error_80": float(np.quantile(errors, 0.80)),
            "absolute_error_95": float(np.quantile(errors, 0.95)),
        }
    valid_error_reference = np.asarray([
        float(calibration[str(label)]["absolute_error_80"]) for label in valid_support
    ])
    test_error_reference = np.asarray([
        float(calibration[str(label)]["absolute_error_80"]) for label in test_support
    ])
    exported: dict[str, Any] = {
        "schema_version": "protein-audit-miniprotein-stability/1.0",
        "model_id": "tape-rocklin-hgb-v1",
        "feature_count": int(train_x.shape[1]),
        "baseline": float(estimator._baseline_prediction[0, 0]),
        "trees": [_export_tree(stage[0]) for stage in estimator._predictors],
        "feature_central_98pct_low": [float(value) for value in low],
        "feature_central_98pct_high": [float(value) for value in high],
        "calibration": calibration,
        "applicability": {"minimum_length": 43, "maximum_length": 50, "alphabet": "20 canonical amino acids"},
        "training": {
            "dataset": "TAPE stability benchmark derived from Rocklin et al. 2017",
            "training_rows": len(splits["train"]), "calibration_rows": len(splits["valid"]),
            "split_policy": "official TAPE train/valid/test; dense test mutation parents absent from training",
            "source_files": {
                f"stability_{split}.json": {"bytes": (args.source / f"stability_{split}.json").stat().st_size, "sha256": _sha256(args.source / f"stability_{split}.json")}
                for split in splits
            },
        },
    }
    sample_indices = list(range(0, len(splits["test"]), max(1, len(splits["test"]) // 100)))[:100]
    maximum_export_difference = max(
        abs(float(test_prediction[index]) - _raw_predict(stability_features(splits["test"][index]["primary"]), exported))
        for index in sample_indices
    )
    if maximum_export_difference > 1e-6:
        raise RuntimeError(f"export verification failed: {maximum_export_difference}")

    counts = Counter(row["parent"] for row in splits["test"])
    groups: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, row in enumerate(splits["test"]):
        if counts[row["parent"]] >= 700:
            groups[row["parent"]].append((index, row))
    mutation_rhos: list[float] = []
    mutation_recalls: list[float] = []
    direction_correct: list[bool] = []
    for parent, rows in groups.items():
        base_index, _ = next(item for item in rows if item[1]["id"] == f"{parent}.pdb")
        predicted_delta, observed_delta = [], []
        for index, _ in rows:
            if index == base_index:
                continue
            predicted_delta.append(float(test_prediction[index] - test_prediction[base_index]))
            observed_delta.append(float(test_y[index] - test_y[base_index]))
        mutation_rhos.append(float(spearmanr(predicted_delta, observed_delta).statistic))
        top_count = math.ceil(0.10 * len(predicted_delta))
        predicted_top = set(np.argsort(predicted_delta)[-top_count:])
        observed_top = set(np.argsort(observed_delta)[-top_count:])
        mutation_recalls.append(len(predicted_top & observed_top) / top_count)
        direction_correct.extend(
            (predicted > 0) == (observed > 0)
            for predicted, observed in zip(predicted_delta, observed_delta, strict=True)
            if predicted != 0 and observed != 0
        )

    independent_indices = [
        index for index, row in enumerate(splits["test"])
        if counts[row["parent"]] == 1 and 43 <= len(row["primary"]) <= 50
    ]
    ranked = sorted(independent_indices, key=lambda index: (-test_prediction[index], splits["test"][index]["id"]))
    plate_indices = ranked[:min(96, len(ranked))]
    population = [float(test_y[index]) for index in independent_indices]
    plate = [float(test_y[index]) for index in plate_indices]
    plate_bootstrap = _bootstrap_plate(population, statistics.fmean(plate), len(plate))
    validation = {
        "schema_version": "protein-audit-miniprotein-stability-validation/1.0",
        "validation_rows": len(splits["valid"]), "untouched_test_rows": len(splits["test"]),
        "validation_spearman": float(spearmanr(valid_prediction, valid_y).statistic),
        "test_spearman": float(spearmanr(test_prediction, test_y).statistic),
        "test_mae": float(np.mean(np.abs(test_prediction - test_y))),
        "validation_error_reference_coverage": float(np.mean(
            np.abs(valid_prediction - valid_y) <= valid_error_reference
        )),
        "untouched_test_error_reference_coverage": float(np.mean(
            np.abs(test_prediction - test_y) <= test_error_reference
        )),
        "error_reference_interpretation": "validation support-stratum 80th-percentile absolute error; diagnostic band, not a calibrated prediction interval or coverage guarantee",
        "mutation_landscape_count": len(groups),
        "mutation_median_spearman": statistics.median(mutation_rhos),
        "mutation_mean_spearman": statistics.fmean(mutation_rhos),
        "mutation_top_decile_recall": statistics.fmean(mutation_recalls),
        "mutation_direction_accuracy": statistics.fmean(direction_correct),
        "independent_sequence_count": len(independent_indices),
        "selected_plate_count": len(plate),
        "selected_plate_mean_stability": statistics.fmean(plate),
        "population_mean_stability": statistics.fmean(population),
        "random_plate_comparison": plate_bootstrap,
        "export_maximum_absolute_difference": maximum_export_difference,
        "release_gates": {
            "test_spearman_at_least_0_30": float(spearmanr(test_prediction, test_y).statistic) >= 0.30,
            "mutation_direction_accuracy_at_least_0_60": statistics.fmean(direction_correct) >= 0.60,
            "mutation_top_decile_recall_at_least_0_15": statistics.fmean(mutation_recalls) >= 0.15,
            "plate_better_than_random_p_at_most_0_05": plate_bootstrap["one_sided_empirical_p"] <= 0.05,
        },
        "claim_status": "experimental; official split is parent-disjoint for dense mutation landscapes but not topology-disjoint",
    }
    exported["validation"] = validation
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.model_output, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(exported, handle, separators=(",", ":"), sort_keys=True)
    args.validation_output.parent.mkdir(parents=True, exist_ok=True)
    args.validation_output.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="")
    print(json.dumps(validation, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
