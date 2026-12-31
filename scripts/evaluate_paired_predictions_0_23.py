"""Paired comparator evaluation on the frozen Protein Audit v0.22 test rows.

The evaluator deliberately consumes the exported test predictions rather than
re-splitting ProteinGym.  Consequently every comparator sees the same rows and
the same held sequence-similarity components.  Assays are the bootstrap unit;
this preserves within-assay dependence and makes all method comparisons paired.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score


PLATE_SIZES = (24, 48, 96, 192)


def _random_score(assay: str, mutation: str, seed: int) -> float:
    digest = hashlib.blake2b(
        f"{seed}\0{assay}\0{mutation}".encode("utf-8"), digest_size=8
    ).digest()
    return int.from_bytes(digest, "big") / float(2**64 - 1)


def _plate_uplift(labels: np.ndarray, scores: np.ndarray, size: int) -> float | None:
    if len(labels) < size:
        return None
    order = np.argsort(-scores, kind="stable")[:size]
    return float(labels[order].mean() - labels.mean())


def _method_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    assay_indices: dict[str, np.ndarray],
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    per_assay: dict[str, dict[str, Any]] = {}
    aucs: list[float] = []
    uplifts: dict[int, list[float]] = {size: [] for size in PLATE_SIZES}
    for assay, indices in sorted(assay_indices.items()):
        local_labels = labels[indices]
        local_scores = scores[indices]
        auc = (
            float(roc_auc_score(local_labels, local_scores))
            if len(np.unique(local_labels)) == 2
            else None
        )
        plates = {
            str(size): _plate_uplift(local_labels, local_scores, size)
            for size in PLATE_SIZES
        }
        per_assay[assay] = {"auc": auc, "first_plate_uplift": plates}
        if auc is not None:
            aucs.append(auc)
        for size in PLATE_SIZES:
            value = plates[str(size)]
            if value is not None:
                uplifts[size].append(value)
    return (
        {
            "global_roc_auc": float(roc_auc_score(labels, scores)),
            "median_assay_roc_auc": statistics.median(aucs),
            "defined_assay_auc_count": len(aucs),
            **{
                f"median_first_{size}_positive_uplift": (
                    statistics.median(uplifts[size]) if uplifts[size] else None
                )
                for size in PLATE_SIZES
            },
            **{
                f"first_{size}_eligible_assay_count": len(uplifts[size])
                for size in PLATE_SIZES
            },
        },
        per_assay,
    )


def _percentile_interval(values: list[float]) -> dict[str, float] | None:
    if not values:
        return None
    array = np.asarray(values, dtype=np.float64)
    return {
        "lower_95": float(np.percentile(array, 2.5)),
        "median": float(np.percentile(array, 50.0)),
        "upper_95": float(np.percentile(array, 97.5)),
    }


def _paired_bootstrap(
    candidate: dict[str, dict[str, Any]],
    reference: dict[str, dict[str, Any]],
    replicates: int,
    seed: int,
) -> dict[str, Any]:
    assays = sorted(set(candidate) & set(reference))
    rng = np.random.default_rng(seed)
    auc_differences: list[float] = []
    uplift_differences: dict[int, list[float]] = {size: [] for size in PLATE_SIZES}
    for _ in range(replicates):
        sample = rng.choice(assays, size=len(assays), replace=True)
        candidate_auc = [candidate[item]["auc"] for item in sample if candidate[item]["auc"] is not None]
        reference_auc = [reference[item]["auc"] for item in sample if reference[item]["auc"] is not None]
        if candidate_auc and len(candidate_auc) == len(reference_auc):
            auc_differences.append(
                float(statistics.median(candidate_auc) - statistics.median(reference_auc))
            )
        for size in PLATE_SIZES:
            key = str(size)
            candidate_uplift = [
                candidate[item]["first_plate_uplift"][key]
                for item in sample
                if candidate[item]["first_plate_uplift"][key] is not None
                and reference[item]["first_plate_uplift"][key] is not None
            ]
            reference_uplift = [
                reference[item]["first_plate_uplift"][key]
                for item in sample
                if candidate[item]["first_plate_uplift"][key] is not None
                and reference[item]["first_plate_uplift"][key] is not None
            ]
            if candidate_uplift:
                uplift_differences[size].append(
                    float(
                        statistics.median(candidate_uplift)
                        - statistics.median(reference_uplift)
                    )
                )
    return {
        "unit": "assay",
        "paired": True,
        "replicates": replicates,
        "seed": seed,
        "median_assay_auc_difference": _percentile_interval(auc_differences),
        **{
            f"median_first_{size}_uplift_difference": _percentile_interval(
                uplift_differences[size]
            )
            for size in PLATE_SIZES
        },
    }


def _wins(candidate: dict[str, dict[str, Any]], reference: dict[str, dict[str, Any]]) -> dict[str, int]:
    wins = ties = losses = 0
    for assay in sorted(set(candidate) & set(reference)):
        left = candidate[assay]["auc"]
        right = reference[assay]["auc"]
        if left is None or right is None:
            continue
        if math.isclose(left, right, rel_tol=0.0, abs_tol=1e-12):
            ties += 1
        elif left > right:
            wins += 1
        else:
            losses += 1
    return {"wins": wins, "ties": ties, "losses": losses}


def evaluate(predictions: Path, replicates: int, seed: int) -> dict[str, Any]:
    rows: list[dict[str, str]] = []
    with gzip.open(predictions, "rt", encoding="utf-8", newline="") as handle:
        rows.extend(csv.DictReader(handle))
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int8)
    assays = np.asarray([row["assay"] for row in rows], dtype=object)
    endpoints = np.asarray([row["endpoint"] for row in rows], dtype=object)
    assay_indices = {
        assay: np.flatnonzero(assays == assay) for assay in sorted(set(assays.tolist()))
    }
    methods = {
        "random": np.asarray(
            [_random_score(row["assay"], row["mutation"], seed) for row in rows]
        ),
        "blosum": np.asarray([float(row["blosum_score"]) for row in rows]),
        "v0.22_sequence": np.asarray(
            [float(row["sequence_global_score"]) for row in rows]
        ),
        "v0.22_sequence_structure": np.asarray(
            [float(row["structure_global_score"]) for row in rows]
        ),
    }
    result_methods: dict[str, Any] = {}
    per_assay_by_method: dict[str, dict[str, dict[str, Any]]] = {}
    for name, scores in methods.items():
        metrics, per_assay = _method_metrics(labels, scores, assay_indices)
        per_assay_by_method[name] = per_assay
        result_methods[name] = {"overall": metrics}
        endpoint_metrics: dict[str, Any] = {}
        for endpoint in sorted(set(endpoints.tolist())):
            indices = np.flatnonzero(endpoints == endpoint)
            endpoint_assays = {
                assay: np.intersect1d(indices, local, assume_unique=True)
                for assay, local in assay_indices.items()
                if np.intersect1d(indices, local, assume_unique=True).size
            }
            endpoint_scores = scores
            if name == "v0.22_sequence":
                endpoint_scores = np.asarray(
                    [float(row["sequence_endpoint_score"]) for row in rows]
                )
            elif name == "v0.22_sequence_structure":
                endpoint_scores = np.asarray(
                    [float(row["structure_endpoint_score"]) for row in rows]
                )
            endpoint_metrics[endpoint] = _method_metrics(
                labels[indices],
                endpoint_scores[indices],
                {
                    assay: np.flatnonzero(assays[indices] == assay)
                    for assay in sorted(set(assays[indices].tolist()))
                },
            )[0]
        result_methods[name]["endpoints"] = endpoint_metrics

    reference_name = "v0.22_sequence_structure"
    reference = per_assay_by_method[reference_name]
    for offset, name in enumerate(methods):
        per_assay = per_assay_by_method[name]
        result_methods[name]["assay_auc_vs_v0.22_sequence_structure"] = _wins(
            per_assay, reference
        )
        result_methods[name]["paired_bootstrap_vs_v0.22_sequence_structure"] = (
            _paired_bootstrap(per_assay, reference, replicates, seed + offset)
        )

    return {
        "schema_version": "protein-audit-paired-comparator/1.0",
        "predictions": str(predictions),
        "prediction_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
        "rows": len(rows),
        "assays": len(assay_indices),
        "plate_sizes": list(PLATE_SIZES),
        "higher_is_better": True,
        "bootstrap_note": "Assays, not individual variants, are resampled; method comparisons are paired.",
        "methods": result_methods,
        "per_assay": per_assay_by_method,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=23023)
    args = parser.parse_args()
    report = evaluate(args.predictions, args.bootstrap_replicates, args.seed)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        fields = [
            "method", "global_roc_auc", "median_assay_roc_auc",
            *[f"median_first_{size}_positive_uplift" for size in PLATE_SIZES],
            "wins", "ties", "losses",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for name, item in report["methods"].items():
            comparison = item["assay_auc_vs_v0.22_sequence_structure"]
            writer.writerow({
                "method": name,
                **{field: item["overall"].get(field) for field in fields if field.startswith("global_") or field.startswith("median_")},
                **comparison,
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
