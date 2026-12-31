"""Train, export and validate the compact local developability prescreen.

Training uses numpy/scipy/scikit-learn.  Runtime inference has no dependencies.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import sqlite3
import statistics
import struct
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import spearmanr
import sklearn.ensemble._hist_gradient_boosting.binning as binning
import sklearn.ensemble._hist_gradient_boosting.gradient_boosting as gradient_boosting
from sklearn.ensemble import HistGradientBoostingRegressor

from protein_audit.developability import SCHEMA
from protein_audit.protein_sol import predict_protein_sol
from protein_audit.stability import stability_features


binning._openmp_effective_n_threads = lambda *args, **kwargs: 1
gradient_boosting._openmp_effective_n_threads = lambda *args, **kwargs: 1
CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")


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


def _bootstrap(population: list[float], selected: float, size: int) -> dict[str, float]:
    generator = random.Random(20260809)
    means = [statistics.fmean(generator.sample(population, size)) for _ in range(10_000)]
    return {
        "random_mean": statistics.fmean(means),
        "one_sided_empirical_p": (1 + sum(value >= selected for value in means)) / 10_001,
    }


def _support(matrix: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    fraction = ((matrix >= low) & (matrix <= high)).mean(axis=1)
    return np.where(fraction >= 0.99, "high", np.where(fraction >= 0.95, "moderate", "low"))


def _fit_head(
    rows: list[dict[str, Any]], *, endpoint: str, unit: str, assay_context: str,
    split_policy: str, release_rho: float,
) -> tuple[dict[str, Any], dict[str, Any]]:
    matrix = np.asarray([stability_features(row["sequence"]) for row in rows], dtype=np.float32)
    targets = np.asarray([float(row["target"]) for row in rows], dtype=np.float32)
    indices = {
        split: np.asarray([index for index, row in enumerate(rows) if row["split"] == split])
        for split in ("train", "valid", "test")
    }
    estimator = HistGradientBoostingRegressor(
        max_iter=150, max_leaf_nodes=15, l2_regularization=6.0,
        learning_rate=0.05, random_state=42,
    ).fit(matrix[indices["train"]], targets[indices["train"]])
    predictions = {split: estimator.predict(matrix[index]) for split, index in indices.items()}
    low = np.quantile(matrix[indices["train"]], 0.01, axis=0)
    high = np.quantile(matrix[indices["train"]], 0.99, axis=0)
    valid_support = _support(matrix[indices["valid"]], low, high)
    calibration: dict[str, dict[str, float | int]] = {}
    valid_errors = np.abs(predictions["valid"] - targets[indices["valid"]])
    for label in ("high", "moderate", "low"):
        errors = valid_errors[valid_support == label]
        if not len(errors):
            errors = valid_errors
        calibration[label] = {
            "count": int(len(errors)),
            "absolute_error_80": float(np.quantile(errors, 0.80)),
        }
    calibration["all"] = {
        "count": int(len(valid_errors)),
        "absolute_error_80": float(np.quantile(valid_errors, 0.80)),
    }
    test_index = indices["test"]
    test_prediction = predictions["test"]
    plate_size = min(96, len(test_index))
    selected_local = np.argsort(test_prediction)[::-1][:plate_size]
    selected_mean = float(np.mean(targets[test_index][selected_local]))
    population = [float(value) for value in targets[test_index]]
    rho = float(spearmanr(test_prediction, targets[test_index]).statistic)
    bootstrap = _bootstrap(population, selected_mean, plate_size)
    validation = {
        "train_rows": len(indices["train"]), "calibration_rows": len(indices["valid"]),
        "untouched_test_rows": len(test_index),
        "validation_spearman": float(spearmanr(predictions["valid"], targets[indices["valid"]]).statistic),
        "test_spearman": rho,
        "test_mean_absolute_error": float(np.mean(np.abs(test_prediction - targets[test_index]))),
        "selected_96_mean": selected_mean,
        "test_population_mean": float(np.mean(targets[test_index])),
        "random_plate_comparison": bootstrap,
        "release_gates": {
            "test_spearman_at_least_threshold": rho >= release_rho,
            "selected_plate_better_than_random_p_at_most_0_05": bootstrap["one_sided_empirical_p"] <= 0.05,
        },
    }
    validation["release_gate_passed"] = all(validation["release_gates"].values())
    head = {
        "endpoint": endpoint, "unit": unit, "assay_context": assay_context,
        "baseline": float(estimator._baseline_prediction[0, 0]),
        "trees": [_export_tree(stage[0]) for stage in estimator._predictors],
        "feature_central_98pct_low": [float(value) for value in low],
        "feature_central_98pct_high": [float(value) for value in high],
        "training_prediction_quantiles": [
            float(value) for value in np.quantile(predictions["train"], np.linspace(0.0, 1.0, 1001))
        ],
        "calibration": calibration,
        "applicability": {
            "observed_minimum_length": min(len(row["sequence"]) for row in rows if row["split"] == "train"),
            "observed_maximum_length": max(len(row["sequence"]) for row in rows if row["split"] == "train"),
            "alphabet": "20 canonical amino acids",
        },
        "split_policy": split_policy,
        "release_gate_passed": validation["release_gate_passed"],
        "validation": validation,
    }
    sample = rows[indices["test"][0]]
    difference = abs(float(test_prediction[0]) - _raw_predict(stability_features(sample["sequence"]), head))
    if difference > 1e-6:
        raise RuntimeError(f"export verification failed: {difference}")
    return head, validation


def _manifest_splits(name: str) -> dict[str, str] | None:
    """Cluster-disjoint assignment keyed by sequence hash, when one is supplied.

    Written by scripts/cluster_developability_splits_0_24.py. The released rules
    join sequences by shared Pfam family (eSOL) or take the publisher's own
    labels (Meltome); both are coarser than sequence identity.
    """

    root = os.environ.get("PROTEIN_AUDIT_SPLITS_DIR")
    if not root:
        return None
    path = Path(root) / f"{name}-cluster-split-manifest.json"
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        str(item["sequence_id"]): str(item["split"]) for item in payload["assignments"]
    }


def _esol_rows(database_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    database = sqlite3.connect(database_path)
    raw = list(database.execute(
        """SELECT s.sequence_pk, s.sequence_sha256, s.sequence, m.value_real
           FROM measurements m JOIN sequences s USING (sequence_pk)
           WHERE m.source_id='esol_niwa_2009' AND m.property_type='soluble_fraction'
             AND m.value_real IS NOT NULL"""
    ))
    pks = {int(row[0]) for row in raw}
    parent = {pk: pk for pk in pks}

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: int, right: int) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    families: dict[int, list[int]] = defaultdict(list)
    for sequence_pk, family_pk in database.execute("SELECT sequence_pk, family_pk FROM family_memberships"):
        if int(sequence_pk) in pks:
            families[int(family_pk)].append(int(sequence_pk))
    for members in families.values():
        for member in members[1:]:
            union(members[0], member)
    component_hashes: dict[int, list[str]] = defaultdict(list)
    for sequence_pk, sequence_hash, _, _ in raw:
        component_hashes[find(int(sequence_pk))].append(str(sequence_hash))
    component_ids = {
        root: min(hashes) for root, hashes in component_hashes.items()
    }
    override = _manifest_splits("esol")
    rows: list[dict[str, Any]] = []
    for sequence_pk, _, sequence, target in raw:
        if not sequence or not set(sequence) <= CANONICAL:
            continue
        if override is not None:
            split = override.get(str(sequence_pk))
            if split is None:
                continue
        else:
            component = component_ids[find(int(sequence_pk))]
            bucket = int(hashlib.sha256(("esol-pfam-component-v1:" + component).encode()).hexdigest()[:8], 16) % 100
            split = "train" if bucket < 70 else "valid" if bucket < 85 else "test"
        rows.append({"sequence": sequence, "target": float(target), "split": split})
    database.close()
    return rows, {
        "source": database_path.name, "bytes": database_path.stat().st_size,
        "sha256": _sha256(database_path), "split_counts": dict(Counter(row["split"] for row in rows)),
        "family_component_count": len(component_ids),
    }


def _meltome_rows(
    path: Path, *, member: str | None = None
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    archive = None
    if path.suffix.lower() == ".zip":
        archive = zipfile.ZipFile(path)
        binary = archive.open(member or "splits/mixed_split.csv")
        import io
        handle = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
    else:
        handle = gzip.open(path, "rt", encoding="utf-8-sig", newline="")
    override = _manifest_splits("meltome-human") if member is None else None
    with handle:
        for row in csv.DictReader(handle):
            sequence = str(row["sequence"])
            if not sequence or not set(sequence) <= CANONICAL:
                continue
            if override is not None:
                key = hashlib.sha256(sequence.encode("ascii", "ignore")).hexdigest()[:16]
                split = override.get(key)
                if split is None:
                    continue
            else:
                split = "valid" if row["validation"] == "True" else str(row["set"])
            rows.append({"sequence": sequence, "target": float(row["target"]), "split": split})
    if archive is not None:
        archive.close()
    return rows, {
        "source": path.name, "archive_member": member, "bytes": path.stat().st_size, "sha256": _sha256(path),
        "split_counts": dict(Counter(row["split"] for row in rows)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evidence-database", type=Path, required=True)
    parser.add_argument("--meltome", type=Path, required=True)
    parser.add_argument("--meltome-mixed", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    args = parser.parse_args()
    esol_rows, esol_source = _esol_rows(args.evidence_database)
    meltome_rows, meltome_source = _meltome_rows(args.meltome)
    mixed_rows, mixed_source = _meltome_rows(
        args.meltome_mixed, member="splits/mixed_split.csv"
    )
    soluble, soluble_validation = _fit_head(
        esol_rows, endpoint="PURE-system soluble fraction", unit="%",
        assay_context="native E. coli proteins expressed in the PURE cell-free system",
        split_policy="Pfam-connected components assigned wholly to deterministic train/calibration/test partitions",
        release_rho=0.50,
    )
    # Compare with the pre-existing ten-feature Protein-Sol baseline on the exact same held-out rows.
    esol_test = [row for row in esol_rows if row["split"] == "test"]
    baseline = [float(predict_protein_sol(row["sequence"])["fitted_percent_solubility"]) for row in esol_test]
    soluble_validation["protein_sol_same_test_spearman"] = float(spearmanr(
        baseline, [row["target"] for row in esol_test]
    ).statistic)
    thermal, thermal_validation = _fit_head(
        meltome_rows, endpoint="thermal proteome stability midpoint", unit="degrees C",
        assay_context="human-protein Meltome Atlas measurements",
        split_policy="published retained train/validation/test labels; test outcomes untouched during fitting",
        release_rho=0.40,
    )
    broad_thermal, broad_thermal_validation = _fit_head(
        mixed_rows, endpoint="thermal proteome stability midpoint", unit="degrees C",
        assay_context="cross-species Meltome Atlas measurements retained by the active FLIP mixed split",
        split_policy="published FLIP 20%-identity-cluster mixed train/validation/test labels; test outcomes untouched during fitting",
        release_rho=0.35,
    )
    payload = {
        "schema_version": SCHEMA, "model_id": "empirical-prescreen-hgb-v1",
        "feature_count": 547,
        "heads": {
            "soluble_expression": soluble, "thermal_stability": thermal,
            "thermal_stability_cross_species": broad_thermal,
        },
        "training_sources": {
            "soluble_expression": esol_source, "thermal_stability": meltome_source,
            "thermal_stability_cross_species": mixed_source,
        },
        "claim_limit": "assay-specific prescreen priors only; no universal activity or purchase-success target was fitted",
    }
    args.model_output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.model_output, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
    validation = {
        "schema_version": "protein-audit-developability-prescreen-validation/1.0",
        "soluble_expression": soluble_validation,
        "thermal_stability": thermal_validation,
        "thermal_stability_cross_species": broad_thermal_validation,
        "model_bytes": args.model_output.stat().st_size,
        "release_gate_passed": (
            soluble_validation["release_gate_passed"] and thermal_validation["release_gate_passed"]
            and broad_thermal_validation["release_gate_passed"]
        ),
        "interpretation": "heads retain distinct assay meanings; only soluble-expression percentile is eligible for general first-pass ordering, and the cross-species thermal head is reported separately because species composition can inflate apparent performance",
    }
    args.validation_output.parent.mkdir(parents=True, exist_ok=True)
    args.validation_output.write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="")
    print(json.dumps(validation, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
