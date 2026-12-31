"""Export final v0.23 held-row predictions from the promoted compact model."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def _score(matrix: np.ndarray, head: dict) -> tuple[np.ndarray, np.ndarray]:
    raw = np.full(matrix.shape[0], float(head["baseline"]), dtype=np.float64)
    for tree in head["trees"]:
        nodes = np.zeros(matrix.shape[0], dtype=np.int32)
        active = np.ones(matrix.shape[0], dtype=bool)
        while np.any(active):
            active_indices = np.flatnonzero(active)
            current = nodes[active_indices]
            is_leaf = np.asarray(tree["leaf"], dtype=bool)[current]
            if np.any(is_leaf):
                active[active_indices[is_leaf]] = False
            branch_indices = active_indices[~is_leaf]
            if not len(branch_indices):
                continue
            branch_nodes = nodes[branch_indices]
            features = np.asarray(tree["feature"], dtype=np.int32)[branch_nodes]
            thresholds = np.asarray(tree["threshold"], dtype=np.float64)[branch_nodes]
            go_left = matrix[branch_indices, features] <= thresholds
            left = np.asarray(tree["left"], dtype=np.int32)[branch_nodes]
            right = np.asarray(tree["right"], dtype=np.int32)[branch_nodes]
            nodes[branch_indices] = np.where(go_left, left, right)
        raw += np.asarray(tree["value"], dtype=np.float64)[nodes]
    raw = np.clip(raw, -40.0, 40.0)
    uncalibrated = 1.0 / (1.0 + np.exp(-raw))
    quantiles = np.asarray(head["training_prediction_quantiles"], dtype=np.float64)
    rank = np.searchsorted(quantiles, uncalibrated, side="right") / max(len(quantiles), 1)
    calibration = head.get("calibration") or {}
    calibrated_raw = np.clip(
        float(calibration.get("slope", 1.0)) * raw + float(calibration.get("intercept", 0.0)),
        -40.0, 40.0,
    )
    calibrated = 1.0 / (1.0 + np.exp(-calibrated_raw))
    return rank, calibrated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cache = np.load(args.cache, allow_pickle=False)
    matrix = np.concatenate((cache["combined_test"], cache["evolution_test"]), axis=1)
    model = json.loads(gzip.decompress(args.model.read_bytes()).decode("utf-8"))
    global_rank, global_probability = _score(matrix, model["heads"]["global"])
    endpoint_rank = np.full(matrix.shape[0], np.nan, dtype=np.float64)
    endpoints = cache["endpoint_test"]
    for endpoint in sorted(set(endpoints.tolist())):
        head = model["heads"].get(str(endpoint))
        if not head or not head.get("release_gate_passed"):
            continue
        indices = np.flatnonzero(endpoints == endpoint)
        endpoint_rank[indices] = _score(matrix[indices], head)[0]
    assays = cache["assay_test"]
    mutations = cache["mutation_test"]
    labels = cache["label_test"]
    targets = cache["target_test"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8", newline="") as handle:
        fields = [
            "assay", "endpoint", "mutation", "label", "raw_dms_score",
            "global_rank_score", "global_calibrated_probability", "endpoint_rank_score",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index in range(matrix.shape[0]):
            writer.writerow({
                "assay": str(assays[index]),
                "endpoint": str(endpoints[index]),
                "mutation": str(mutations[index]),
                "label": int(labels[index]),
                "raw_dms_score": float(targets[index]),
                "global_rank_score": float(global_rank[index]),
                "global_calibrated_probability": float(global_probability[index]),
                "endpoint_rank_score": float(endpoint_rank[index]) if np.isfinite(endpoint_rank[index]) else None,
            })
    print(json.dumps({"rows": int(matrix.shape[0]), "bytes": args.output.stat().st_size}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
