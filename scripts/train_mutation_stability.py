"""Train and export the compact FireProtDB/ProTherm mutation model."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import statistics
import struct
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import pearsonr, spearmanr
import sklearn.ensemble._hist_gradient_boosting.binning as binning
import sklearn.ensemble._hist_gradient_boosting.gradient_boosting as gradient_boosting
from sklearn.ensemble import HistGradientBoostingRegressor

from protein_audit.mutation_stability import FEATURE_COUNT, SCHEMA, mutation_stability_features


binning._openmp_effective_n_threads = lambda *args, **kwargs: 1
gradient_boosting._openmp_effective_n_threads = lambda *args, **kwargs: 1
INTERPRO_RE = __import__("re").compile(r"IPR\d+")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _export_tree(predictor: Any) -> dict[str, list[Any]]:
    nodes = predictor.nodes
    return {
        "feature": [int(value) for value in nodes["feature_idx"]],
        "threshold": [float(value) for value in nodes["num_threshold"]],
        "left": [int(value) for value in nodes["left"]],
        "right": [int(value) for value in nodes["right"]],
        "value": [float(value) for value in nodes["value"]],
        "leaf": [bool(value) for value in nodes["is_leaf"]],
    }


def _raw_predict(features: list[float], head: dict[str, Any]) -> float:
    values = [struct.unpack("<f", struct.pack("<f", value))[0] for value in features]
    prediction = float(head["baseline"])
    for tree in head["trees"]:
        node = 0
        while not tree["leaf"][node]:
            feature = tree["feature"][node]
            node = tree["left"][node] if values[feature] <= tree["threshold"][node] else tree["right"][node]
        prediction += tree["value"][node]
    return prediction


def _family_splits(rows: list[dict[str, Any]]) -> dict[str, str]:
    accessions = {str(row["accession"]) for row in rows}
    parent = {accession: accession for accession in accessions}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    memberships: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        for interpro in INTERPRO_RE.findall(str(row.get("interpro") or "")):
            memberships[interpro].append(str(row["accession"]))
    for members in memberships.values():
        ordered = sorted(set(members))
        for member in ordered[1:]:
            union(ordered[0], member)
    components: dict[str, list[str]] = defaultdict(list)
    for accession in sorted(accessions):
        components[find(accession)].append(accession)
    assignment: dict[str, str] = {}
    for members in components.values():
        component_id = min(members)
        bucket = int(hashlib.sha256(("fireprotdb-interpro-component-v1:" + component_id).encode()).hexdigest()[:8], 16) % 100
        split = "train" if bucket < 70 else "valid" if bucket < 85 else "test"
        for accession in members:
            assignment[accession] = split
    return assignment


def _load_rows(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        rows = [dict(row) for row in csv.DictReader(handle)]
    manifest = os.environ.get("PROTEIN_AUDIT_SPLITS_MANIFEST")
    if manifest:
        # Cluster-disjoint assignment from scripts/audit_split_integrity_0_24.py.
        # The released rule joins UniProt parents sharing any InterPro accession,
        # which is coarser than sequence identity.
        payload = json.loads(Path(manifest).read_text(encoding="utf-8"))
        assigned = {
            str(item["sequence_id"]): str(item["split"]) for item in payload["assignments"]
        }
        missing = sorted({str(r["accession"]) for r in rows} - set(assigned))
        if missing:
            raise SystemExit(f"splits manifest misses {len(missing)} accessions: {missing[:5]}")
        splits = assigned
    else:
        splits = _family_splits(rows)
    for row in rows:
        row["split"] = splits[str(row["accession"])]
    return rows, {
        "source": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path),
        "row_count": len(rows), "parent_count": len({row["accession"] for row in rows}),
        "split_rows": dict(Counter(row["split"] for row in rows)),
        "split_parents": {
            split: len({row["accession"] for row in rows if row["split"] == split})
            for split in ("train", "valid", "test")
        },
    }


def _bootstrap(population: list[float], selected: float, size: int, *, higher: bool) -> dict[str, float]:
    generator = random.Random(20260809)
    means = [statistics.fmean(generator.sample(population, size)) for _ in range(10_000)]
    extreme = sum(value >= selected for value in means) if higher else sum(value <= selected for value in means)
    return {"random_mean": statistics.fmean(means), "one_sided_empirical_p": (1 + extreme) / 10_001}


def _support(matrix: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    fraction = ((matrix >= low) & (matrix <= high)).mean(axis=1)
    return np.where(fraction >= 0.99, "high", np.where(fraction >= 0.95, "moderate", "low"))


def _fit_head(
    all_rows: list[dict[str, Any]], *, field: str, endpoint: str, unit: str,
    beneficial_direction: str, neutral_threshold: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = [row for row in all_rows if str(row.get(field) or "").strip()]
    matrix = np.asarray([
        mutation_stability_features(
            str(row["parent_sequence"]), str(row["candidate_sequence"]),
            position=int(row["position"]),
            ph=float(row["ph"]) if row.get("ph") else None,
            temperature_c=float(row["temperature_c"]) if row.get("temperature_c") else None,
        ) for row in rows
    ], dtype=np.float32)
    targets = np.asarray([float(row[field]) for row in rows], dtype=np.float32)
    indices = {
        split: np.asarray([index for index, row in enumerate(rows) if row["split"] == split])
        for split in ("train", "valid", "test")
    }
    parent_counts = Counter(str(rows[index]["accession"]) for index in indices["train"])
    weights = np.asarray([1.0 / parent_counts[str(rows[index]["accession"])] for index in indices["train"]])
    weights *= len(weights) / weights.sum()
    estimator = HistGradientBoostingRegressor(
        loss="absolute_error", max_iter=200, max_leaf_nodes=15,
        l2_regularization=8.0, learning_rate=0.05, random_state=42,
    ).fit(matrix[indices["train"]], targets[indices["train"]], sample_weight=weights)
    predictions = {split: estimator.predict(matrix[index]) for split, index in indices.items()}
    low = np.quantile(matrix[indices["train"]], 0.01, axis=0)
    high = np.quantile(matrix[indices["train"]], 0.99, axis=0)
    valid_support = _support(matrix[indices["valid"]], low, high)
    valid_errors = np.abs(predictions["valid"] - targets[indices["valid"]])
    calibration: dict[str, dict[str, float | int]] = {}
    for label in ("high", "moderate", "low"):
        errors = valid_errors[valid_support == label]
        if not len(errors):
            errors = valid_errors
        calibration[label] = {"count": int(len(errors)), "absolute_error_80": float(np.quantile(errors, 0.80))}
    calibration["all"] = {"count": int(len(valid_errors)), "absolute_error_80": float(np.quantile(valid_errors, 0.80))}
    test_targets = targets[indices["test"]]
    test_predictions = predictions["test"]
    higher = beneficial_direction == "higher"
    plate_size = min(96, len(test_targets))
    selected = np.argsort(test_predictions)[-plate_size:] if higher else np.argsort(test_predictions)[:plate_size]
    selected_mean = float(np.mean(test_targets[selected]))
    actual_classes = np.where(test_targets > neutral_threshold, 1, np.where(test_targets < -neutral_threshold, -1, 0))
    predicted_classes = np.where(test_predictions > neutral_threshold, 1, np.where(test_predictions < -neutral_threshold, -1, 0))
    class_counts = Counter(int(value) for value in actual_classes)
    majority_accuracy = max(class_counts.values()) / len(actual_classes)
    rho = float(spearmanr(test_predictions, test_targets).statistic)
    bootstrap = _bootstrap([float(value) for value in test_targets], selected_mean, plate_size, higher=higher)
    validation = {
        "train_rows": len(indices["train"]), "calibration_rows": len(indices["valid"]),
        "untouched_test_rows": len(indices["test"]),
        "train_parent_count": len({rows[index]["accession"] for index in indices["train"]}),
        "calibration_parent_count": len({rows[index]["accession"] for index in indices["valid"]}),
        "test_parent_count": len({rows[index]["accession"] for index in indices["test"]}),
        "test_spearman": rho, "test_pearson": float(pearsonr(test_predictions, test_targets).statistic),
        "test_mean_absolute_error": float(np.mean(np.abs(test_predictions - test_targets))),
        "test_root_mean_squared_error": float(np.sqrt(np.mean((test_predictions - test_targets) ** 2))),
        "test_three_class_accuracy": float(np.mean(predicted_classes == actual_classes)),
        "test_majority_class_accuracy": majority_accuracy,
        "selected_96_mean": selected_mean, "test_population_mean": float(np.mean(test_targets)),
        "random_plate_comparison": bootstrap,
        "release_gates": {
            "test_spearman_at_least_0_10": rho >= 0.10,
            "selected_plate_better_than_random_p_at_most_0_05": bootstrap["one_sided_empirical_p"] <= 0.05,
        },
    }
    validation["release_gate_passed"] = all(validation["release_gates"].values())
    head = {
        "endpoint": endpoint, "unit": unit,
        "assay_context": "FireProtDB 2.0 curated ProTherm single-substitution measurements with reported pH and assay-temperature context where available",
        "beneficial_direction": beneficial_direction, "neutral_threshold": neutral_threshold,
        "baseline": float(estimator._baseline_prediction[0, 0]),
        "trees": [_export_tree(stage[0]) for stage in estimator._predictors],
        "feature_central_98pct_low": [float(value) for value in low],
        "feature_central_98pct_high": [float(value) for value in high],
        "training_prediction_quantiles": [float(value) for value in np.quantile(predictions["train"], np.linspace(0.0, 1.0, 1001))],
        "calibration": calibration, "release_gate_passed": validation["release_gate_passed"],
        "validation": validation,
    }
    sample_index = indices["test"][0]
    raw = mutation_stability_features(
        str(rows[sample_index]["parent_sequence"]), str(rows[sample_index]["candidate_sequence"]),
        position=int(rows[sample_index]["position"]),
        ph=float(rows[sample_index]["ph"]) if rows[sample_index].get("ph") else None,
        temperature_c=float(rows[sample_index]["temperature_c"]) if rows[sample_index].get("temperature_c") else None,
    )
    if abs(float(test_predictions[0]) - _raw_predict(raw, head)) > 1e-6:
        raise RuntimeError("export verification failed")
    return head, validation


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    args = parser.parse_args()
    rows, source = _load_rows(args.input)
    dtm, dtm_validation = _fit_head(
        rows, field="delta_tm_c", endpoint="change in melting temperature",
        unit="degrees C", beneficial_direction="higher", neutral_threshold=1.0,
    )
    ddg, ddg_validation = _fit_head(
        rows, field="delta_delta_g_kcal_mol", endpoint="change in folding free energy",
        unit="kcal/mol", beneficial_direction="lower", neutral_threshold=0.5,
    )
    payload = {
        "schema_version": SCHEMA, "model_id": "fireprotdb-protherm-single-substitution-hgb-v1",
        "feature_count": FEATURE_COUNT, "heads": {"delta_tm": dtm, "delta_delta_g": ddg},
        "training_source": source,
        "applicability": {
            "minimum_length": min(len(row["parent_sequence"]) for row in rows if row["split"] == "train"),
            "maximum_length": max(len(row["parent_sequence"]) for row in rows if row["split"] == "train"),
            "mutation_design": "exactly one canonical substitution against an explicit parent",
        },
        "split_policy": "UniProt parents connected by any reported InterPro accession remain wholly in deterministic train/calibration/test components",
        "claim_limit": "assay-specific parent-relative stability prior; no activity, expression, fusion, indel or multi-mutant target was fitted",
    }
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.model_output, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
    validation = {
        "schema_version": "protein-audit-mutation-stability-validation/1.0",
        "delta_tm": dtm_validation, "delta_delta_g": ddg_validation,
        "source": source, "model_bytes": args.model_output.stat().st_size,
        "release_gate_passed": dtm_validation["release_gate_passed"] or ddg_validation["release_gate_passed"],
        "interpretation": "Each endpoint is independently release-gated; a failed head remains visible but is never rank-eligible.",
    }
    args.validation_output.parent.mkdir(parents=True, exist_ok=True)
    args.validation_output.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="")
    print(json.dumps(validation, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
