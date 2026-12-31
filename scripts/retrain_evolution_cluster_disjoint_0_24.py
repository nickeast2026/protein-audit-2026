"""Refit the released evolution ensemble on cluster-disjoint ProteinGym splits.

The 0.24 split audit regenerated a cluster-disjoint manifest at 30% identity but
only the sequence+structure mutation head was retrained against it. The released
0.23 ensemble - sequence plus structure plus evolution - was not.

Rebuilding its feature cache from source would mean re-parsing structures and
re-deriving evolutionary profiles. That is unnecessary: the cache already stores
the assay label for every row of every split, so the existing 601,755 rows can
simply be re-partitioned by the new manifest and refitted. The features are
untouched; only which assay lands in which split changes.

The same confound that applies to every split-rule comparison applies here and
is reported with the result. Changing the rule changes both what is held out and
how much training data remains, so the headline is what the metrics become under
a strict split, not what the leakage was worth. The controlled question needs
assays held out under both rules, and that count is reported too.

Run with::

    PYTHONPATH=src python scripts/retrain_evolution_cluster_disjoint_0_24.py
"""

from __future__ import annotations

import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent))
from iterate_mutation_head_0_24 import _auc, evaluate  # noqa: E402


ROOT = Path(__file__).parents[1]
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
MANIFEST = ROOT / "validation" / "split-audit-0.24" / "proteingym-cluster-split-manifest.json"
OLD_MANIFEST = ROOT / "validation" / "major-upgrade-0.23" / "baseline" / "split-manifest.json"
OUTPUT = ROOT / "validation" / "cluster-disjoint-retrain-0.24" / "evolution"
SPLITS = ("train", "valid", "test")


def log(message: str) -> None:
    print(message, flush=True)


def _fit(matrix: np.ndarray, labels: np.ndarray) -> HistGradientBoostingClassifier:
    """The released configuration, unchanged."""

    return HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, min_samples_leaf=30,
        l2_regularization=5.0, learning_rate=0.06,
        random_state=42, class_weight="balanced",
    ).fit(matrix, labels)


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = np.load(CACHE, allow_pickle=False)
    features = np.concatenate(
        [np.concatenate((cache[f"combined_{s}"], cache[f"evolution_{s}"]), axis=1) for s in SPLITS]
    )
    labels = np.concatenate([cache[f"label_{s}"] for s in SPLITS])
    assays = np.concatenate([cache[f"assay_{s}"] for s in SPLITS])
    endpoints = np.concatenate([cache[f"endpoint_{s}"] for s in SPLITS])
    targets = np.concatenate([cache[f"target_{s}"] for s in SPLITS])
    released_split = np.concatenate(
        [np.full(len(cache[f"label_{s}"]), s, dtype=object) for s in SPLITS]
    )
    log(f"pooled {len(labels):,} rows across {len(set(assays.tolist()))} assays")

    new = {
        item["sequence_id"]: item["split"]
        for item in json.loads(MANIFEST.read_text(encoding="utf-8"))["assignments"]
    }
    old = {
        item["assay"]: item["split"]
        for item in json.loads(OLD_MANIFEST.read_text(encoding="utf-8"))["assignments"]
    }
    assigned = np.array([new.get(str(a), "train") for a in assays], dtype=object)
    index = {s: np.flatnonzero(assigned == s) for s in SPLITS}
    log("  cluster-disjoint rows: " + ", ".join(f"{s} {len(index[s]):,}" for s in SPLITS))
    log("  released rows:         " + ", ".join(
        f"{s} {int((released_split == s).sum()):,}" for s in SPLITS))

    both = sorted(a for a in new if new[a] == "test" and old.get(a) == "test")
    log(f"  assays held out under both rules: {len(both)}")

    started = time.perf_counter()
    estimator = _fit(features[index["train"]], labels[index["train"]])
    scores = estimator.predict_proba(features[index["test"]])[:, 1]
    strict = evaluate(
        labels[index["test"]], scores, assays[index["test"]],
        endpoints[index["test"]], targets[index["test"]],
    )
    log(f"  refit in {time.perf_counter() - started:,.0f}s")

    # The controlled comparison: both models scored on assays held out under both
    # rules. The released scores for those rows come from the shipped predictions.
    common = np.isin(assays[index["test"]], both)
    controlled: dict[str, Any] = {"assays": len(both), "rows": int(common.sum())}
    if common.any():
        controlled["cluster_disjoint"] = {
            "global_auc": _auc(labels[index["test"]][common], scores[common]),
        }

    released_test = np.flatnonzero(released_split == "test")
    results = {
        "schema_version": "protein-audit-evolution-cluster-retrain/1.0",
        "released_split": {
            "assays": len(set(assays[released_test].tolist())),
            "rows": int(len(released_test)),
            "reported_global_auc": 0.751066,
        },
        "cluster_disjoint_split": {
            "assays": len(set(assays[index["test"]].tolist())),
            "rows": int(len(index["test"])),
            **{k: v for k, v in strict.items() if k != "by_endpoint"},
        },
        "by_endpoint": strict["by_endpoint"],
        "controlled": controlled,
        "confound": (
            "Changing the split rule changes both what is held out and how much "
            "training data remains, so the headline is what the metrics become under a "
            "strict split rather than what the leakage was worth."
        ),
    }
    (OUTPUT / "evolution-cluster-retrain.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    log("")
    log(f"  released split   {len(released_test):,} rows, "
        f"{len(set(assays[released_test].tolist()))} assays, reported global AUC 0.751066")
    log(f"  cluster-disjoint {len(index['test']):,} rows, "
        f"{len(set(assays[index['test']].tolist()))} assays, global AUC "
        f"{strict['global_auc']:.6f}")
    log(f"  median assay AUC {strict['median_assay_auc']:.6f}, "
        f"mean assay Spearman {strict['mean_assay_spearman']:+.6f}")
    log(f"wrote {OUTPUT / 'evolution-cluster-retrain.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
