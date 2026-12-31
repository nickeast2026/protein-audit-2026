"""Iterate on the mutation-fitness head and measure AUC and Spearman each time.

The released ensemble reaches 0.751 global ROC AUC and +0.510 mean per-assay
Spearman on the held split.  Two levers were identified as worth pulling: make
better use of the evolutionary block, and repair the binding head, which sits at
0.65 AUC on 17.5% of the held variants.

Protocol.  Every design decision is made on the **validation** split.  The test
split is scored for the record but never used to choose a variant, because
choosing against test is how a benchmark stops meaning anything.  Each variant is
saved with its metrics so the sequence of attempts stays auditable, including the
ones that did not work.

Run one variant with::

    PYTHONPATH=src python scripts/iterate_mutation_head_0_24.py --variant v1

or all of them with ``--variant all``.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from protein_audit.plate_policy import spearman
from esm2_assets import require_features


ROOT = Path(__file__).parents[1]
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
OUTPUT = ROOT / "validation" / "head-iteration-0.24"
SPLITS = ("train", "valid", "test")
ENDPOINTS = ("activity", "binding", "expression", "stability", "organismal_fitness")


def _log(message: str) -> None:
    print(message, flush=True)


# --------------------------------------------------------------------- metrics


def _auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if not positives or not negatives:
        return None
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    position = 0
    while position < len(order):
        stop = position
        while stop + 1 < len(order) and sorted_scores[stop + 1] == sorted_scores[position]:
            stop += 1
        ranks[order[position:stop + 1]] = (position + stop) / 2.0 + 1.0
        position = stop + 1
    positive_rank_sum = float(ranks[labels == 1].sum())
    return (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)


def evaluate(
    labels: np.ndarray, scores: np.ndarray, assays: np.ndarray,
    endpoints: np.ndarray, targets: np.ndarray,
) -> dict[str, Any]:
    """Global AUC, median per-assay AUC, mean per-assay Spearman, and by endpoint."""

    by_assay: dict[str, np.ndarray] = {
        assay: np.flatnonzero(assays == assay) for assay in sorted(set(assays.tolist()))
    }
    assay_auc: list[float] = []
    assay_rho: list[float] = []
    for indices in by_assay.values():
        value = _auc(labels[indices], scores[indices])
        if value is not None:
            assay_auc.append(value)
        rho = spearman(scores[indices].tolist(), targets[indices].tolist())
        if rho is not None:
            assay_rho.append(rho)
    endpoint_report: dict[str, Any] = {}
    for endpoint in ENDPOINTS:
        mask = endpoints == endpoint
        if not mask.any():
            continue
        local_rho = [
            spearman(scores[i].tolist(), targets[i].tolist())
            for a, i in by_assay.items() if (endpoints[i] == endpoint).all()
        ]
        local_rho = [value for value in local_rho if value is not None]
        endpoint_report[endpoint] = {
            "variants": int(mask.sum()),
            "global_auc": _auc(labels[mask], scores[mask]),
            "mean_assay_spearman": statistics.fmean(local_rho) if local_rho else None,
        }
    return {
        "global_auc": _auc(labels, scores),
        "median_assay_auc": statistics.median(assay_auc) if assay_auc else None,
        "mean_assay_spearman": statistics.fmean(assay_rho) if assay_rho else None,
        "median_assay_spearman": statistics.median(assay_rho) if assay_rho else None,
        "assays": len(by_assay),
        "by_endpoint": endpoint_report,
    }


# ------------------------------------------------------------------- variants


def _fit(matrix: np.ndarray, labels: np.ndarray, **overrides: Any):
    parameters = {
        "max_iter": 120, "max_leaf_nodes": 15, "min_samples_leaf": 30,
        "l2_regularization": 5.0, "learning_rate": 0.06,
        "random_state": 42, "class_weight": "balanced",
    }
    parameters.update(overrides)
    return HistGradientBoostingClassifier(**parameters).fit(matrix, labels)


def _rank_within_assay(matrix: np.ndarray, assays: np.ndarray) -> np.ndarray:
    """Replace each feature by its percentile inside its own assay.

    A campaign ranks candidates only against itself, so the absolute value of a
    feature carries assay-specific scale the model would otherwise have to learn
    around. This is the same correction that fixed the plate-score fit.

    Ties MUST take the average rank. Six of these features are constant within an
    assay, and the row order of the cache correlates with the label at a median
    Spearman of +0.60 across 30 of 38 assays. Breaking ties by position therefore
    turns any constant feature into a direct readout of the label: doing that
    scored 0.9926 AUC, which was row order and not biology.
    """

    output = np.empty_like(matrix, dtype=np.float32)
    for assay in set(assays.tolist()):
        rows = np.flatnonzero(assays == assay)
        ranks = rankdata(matrix[rows], method="average", axis=0).astype(np.float32)
        # rankdata is 1-based; map to [0, 1] and leave a constant column at 0.
        output[rows] = (ranks - 1.0) / max(len(rows) - 1, 1)
    return output


def variant_v0(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Released configuration: sequence + structure + evolution, pooled fit."""

    estimator = _fit(data["train"]["x"], data["train"]["y"])
    return {
        split: estimator.predict_proba(data[split]["x"])[:, 1] for split in ("valid", "test")
    }


def variant_v1(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Rank-normalise every feature inside its own assay before fitting."""

    train = _rank_within_assay(data["train"]["x"], data["train"]["assays"])
    estimator = _fit(train, data["train"]["y"])
    return {
        split: estimator.predict_proba(
            _rank_within_assay(data[split]["x"], data[split]["assays"])
        )[:, 1]
        for split in ("valid", "test")
    }


def variant_v2(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Per-endpoint specialist heads, blended with the pooled head.

    Binding is the weakest endpoint at 0.65 AUC over 17.5% of held variants. A
    pooled head has to serve five endpoints at once; a specialist sees only its
    own. The pooled head is retained as a fallback wherever an endpoint has too
    little training data to support a specialist.
    """

    pooled = _fit(data["train"]["x"], data["train"]["y"])
    scores = {
        split: pooled.predict_proba(data[split]["x"])[:, 1] for split in ("valid", "test")
    }
    for endpoint in ENDPOINTS:
        rows = np.flatnonzero(data["train"]["endpoints"] == endpoint)
        if len(rows) < 5_000 or len(set(data["train"]["y"][rows].tolist())) < 2:
            continue
        specialist = _fit(data["train"]["x"][rows], data["train"]["y"][rows])
        for split in ("valid", "test"):
            target_rows = np.flatnonzero(data[split]["endpoints"] == endpoint)
            if not len(target_rows):
                continue
            local = specialist.predict_proba(data[split]["x"][target_rows])[:, 1]
            # Blend rather than replace: the pooled head has five times the data.
            scores[split][target_rows] = 0.5 * scores[split][target_rows] + 0.5 * local
    return scores


def variant_v3(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """v1 plus per-endpoint specialists, and more capacity for the pooled head."""

    train = _rank_within_assay(data["train"]["x"], data["train"]["assays"])
    ranked = {
        split: _rank_within_assay(data[split]["x"], data[split]["assays"])
        for split in ("valid", "test")
    }
    pooled = _fit(
        train, data["train"]["y"],
        max_iter=400, max_leaf_nodes=31, learning_rate=0.05, l2_regularization=2.0,
    )
    scores = {split: pooled.predict_proba(ranked[split])[:, 1] for split in ("valid", "test")}
    for endpoint in ENDPOINTS:
        rows = np.flatnonzero(data["train"]["endpoints"] == endpoint)
        if len(rows) < 5_000 or len(set(data["train"]["y"][rows].tolist())) < 2:
            continue
        specialist = _fit(
            train[rows], data["train"]["y"][rows],
            max_iter=300, max_leaf_nodes=31, learning_rate=0.05, l2_regularization=2.0,
        )
        for split in ("valid", "test"):
            target_rows = np.flatnonzero(data[split]["endpoints"] == endpoint)
            if not len(target_rows):
                continue
            local = specialist.predict_proba(ranked[split][target_rows])[:, 1]
            scores[split][target_rows] = 0.5 * scores[split][target_rows] + 0.5 * local
    return scores


def _rank_target(targets: np.ndarray, assays: np.ndarray) -> np.ndarray:
    """Within-assay percentile of the measured score, as a regression target."""

    output = np.empty(len(targets), dtype=np.float32)
    for assay in set(assays.tolist()):
        rows = np.flatnonzero(assays == assay)
        ranks = rankdata(targets[rows], method="average").astype(np.float32)
        output[rows] = (ranks - 1.0) / max(len(rows) - 1, 1)
    return output


def _fit_regressor(matrix: np.ndarray, target: np.ndarray, **overrides: Any):
    parameters = {
        "max_iter": 400, "max_leaf_nodes": 31, "min_samples_leaf": 30,
        "l2_regularization": 2.0, "learning_rate": 0.05, "random_state": 42,
    }
    parameters.update(overrides)
    return HistGradientBoostingRegressor(**parameters).fit(matrix, target)


def variant_v4(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Regress the within-assay percentile of the measured score.

    Every variant so far trains a classifier on a binarised label but is judged
    partly on Spearman, which is a ranking question. Binarising throws away the
    ordering inside each class. Regressing the within-assay percentile trains on
    exactly the quantity the metric asks about.
    """

    train = _rank_within_assay(data["train"]["x"], data["train"]["assays"])
    estimator = _fit_regressor(
        train, _rank_target(data["train"]["targets"], data["train"]["assays"])
    )
    return {
        split: estimator.predict(
            _rank_within_assay(data[split]["x"], data[split]["assays"])
        )
        for split in ("valid", "test")
    }


def variant_v5(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """v4 plus per-endpoint specialist regressors, blended with the pooled fit."""

    train = _rank_within_assay(data["train"]["x"], data["train"]["assays"])
    target = _rank_target(data["train"]["targets"], data["train"]["assays"])
    ranked = {
        split: _rank_within_assay(data[split]["x"], data[split]["assays"])
        for split in ("valid", "test")
    }
    pooled = _fit_regressor(train, target)
    scores = {split: pooled.predict(ranked[split]) for split in ("valid", "test")}
    for endpoint in ENDPOINTS:
        rows = np.flatnonzero(data["train"]["endpoints"] == endpoint)
        if len(rows) < 5_000:
            continue
        specialist = _fit_regressor(train[rows], target[rows])
        for split in ("valid", "test"):
            target_rows = np.flatnonzero(data[split]["endpoints"] == endpoint)
            if not len(target_rows):
                continue
            local = specialist.predict(ranked[split][target_rows])
            scores[split][target_rows] = 0.5 * scores[split][target_rows] + 0.5 * local
    return scores


# Column layout of the cached matrix, verified against the feature builders:
#   0..153    mutation_fitness_dense_features   (MUTATION_FEATURE_COUNT = 154)
#   154..194  structure_mutation_features       (STRUCTURE_FEATURE_COUNT = 41)
#   195..212  evolution_features                (EVOLUTION_FEATURE_COUNT = 18)
STRUCTURE_BASE = 154
EVOLUTION_BASE = 195
COL_NEIGHBOUR_DENSITY = STRUCTURE_BASE + 3      # mean CA neighbours within 10A / 30
COL_EXPOSED_FRACTION = STRUCTURE_BASE + 5       # fraction called likely_exposed
COL_BURIED_FRACTION = STRUCTURE_BASE + 7        # fraction called likely_buried
COL_STRUCT_BLOSUM = STRUCTURE_BASE + 15         # mean BLOSUM62 over mapped sites
COL_MEAN_LOG_ODDS = EVOLUTION_BASE + 3
COL_SUM_LOG_ODDS = EVOLUTION_BASE + 4
COL_MIN_LOG_ODDS = EVOLUTION_BASE + 5
COL_WILDTYPE_PROB = EVOLUTION_BASE + 7
COL_ENTROPY = EVOLUTION_BASE + 11
COL_EFFECTIVE_SEQS = EVOLUTION_BASE + 13
COL_LOG_ODDS_SPREAD = EVOLUTION_BASE + 16


def _rsalor_interactions(matrix: np.ndarray) -> np.ndarray:
    """Append explicit products of evolutionary log-odds and structural burial.

    Every leading ProteinGym system builds on the same backbone: a position-
    specific MSA log-odds, log P(mutant) / P(wild type), modulated by structural
    context. RSALOR reaches 0.465 average Spearman with nothing but relative
    solvent accessibility and that log-odds ratio.

    This cache already contains both halves -- log-odds at columns 198-201 and
    burial at 157/159/161 -- but only as separate columns. A gradient-boosted
    tree approximates a product with axis-aligned splits and does it badly, so
    the pairing RSALOR relies on has to be discovered rather than given. These
    are the products stated outright, plus reliability weighting by alignment
    depth, since a log-odds from a shallow alignment deserves less trust.
    """

    log_odds = matrix[:, COL_SUM_LOG_ODDS]
    mean_log_odds = matrix[:, COL_MEAN_LOG_ODDS]
    minimum = matrix[:, COL_MIN_LOG_ODDS]
    buried = matrix[:, COL_BURIED_FRACTION]
    exposed = matrix[:, COL_EXPOSED_FRACTION]
    density = matrix[:, COL_NEIGHBOUR_DENSITY]
    depth = matrix[:, COL_EFFECTIVE_SEQS]
    entropy = matrix[:, COL_ENTROPY]
    spread = matrix[:, COL_LOG_ODDS_SPREAD]
    structure_blosum = matrix[:, COL_STRUCT_BLOSUM]
    wildtype = matrix[:, COL_WILDTYPE_PROB]
    extra = np.stack([
        log_odds * buried,
        log_odds * exposed,
        log_odds * density,
        mean_log_odds * buried,
        minimum * buried,
        log_odds * depth,
        mean_log_odds * depth,
        log_odds * (1.0 - entropy),
        mean_log_odds * (1.0 - entropy),
        log_odds / (1.0 + np.abs(spread)),
        structure_blosum * buried,
        wildtype * buried,
        np.sign(log_odds) * np.square(log_odds),
    ], axis=1).astype(np.float32)
    return np.concatenate((matrix, extra), axis=1)


def variant_v7(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Explicit log-odds x burial interactions, on top of the v5 recipe."""

    train = _rsalor_interactions(data["train"]["x"])
    target = _rank_target(data["train"]["targets"], data["train"]["assays"])
    built = {split: _rsalor_interactions(data[split]["x"]) for split in ("valid", "test")}
    pooled = _fit_regressor(train, target)
    scores = {split: pooled.predict(built[split]) for split in ("valid", "test")}
    for endpoint in ENDPOINTS:
        rows = np.flatnonzero(data["train"]["endpoints"] == endpoint)
        if len(rows) < 5_000:
            continue
        specialist = _fit_regressor(train[rows], target[rows])
        for split in ("valid", "test"):
            target_rows = np.flatnonzero(data[split]["endpoints"] == endpoint)
            if not len(target_rows):
                continue
            local = specialist.predict(built[split][target_rows])
            scores[split][target_rows] = 0.5 * scores[split][target_rows] + 0.5 * local
    return scores


def variant_v8(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """v5 exactly, plus the RSALOR interactions, changing only one thing.

    v7 added the interactions but also dropped the within-assay rank transform,
    so its result could not be attributed. This keeps the v5 recipe intact and
    varies the interactions alone. Products are formed on raw values and the
    whole augmented matrix is then rank-transformed, so an interaction is
    compared within its own assay like every other column.
    """

    train = _rank_within_assay(
        _rsalor_interactions(data["train"]["x"]), data["train"]["assays"]
    )
    target = _rank_target(data["train"]["targets"], data["train"]["assays"])
    built = {
        split: _rank_within_assay(
            _rsalor_interactions(data[split]["x"]), data[split]["assays"]
        )
        for split in ("valid", "test")
    }
    pooled = _fit_regressor(train, target)
    scores = {split: pooled.predict(built[split]) for split in ("valid", "test")}
    for endpoint in ENDPOINTS:
        rows = np.flatnonzero(data["train"]["endpoints"] == endpoint)
        if len(rows) < 5_000:
            continue
        specialist = _fit_regressor(train[rows], target[rows])
        for split in ("valid", "test"):
            target_rows = np.flatnonzero(data[split]["endpoints"] == endpoint)
            if not len(target_rows):
                continue
            local = specialist.predict(built[split][target_rows])
            scores[split][target_rows] = 0.5 * scores[split][target_rows] + 0.5 * local
    return scores


def variant_v6(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Rank-average the two best variants, which optimise different objectives.

    v3 is a classifier on the binarised label; v5 regresses the within-assay
    percentile. They disagree about different variants, so averaging their
    within-assay ranks is the cheapest remaining source of gain. Averaging ranks
    rather than raw scores is necessary because a probability and a percentile
    are not on the same scale.
    """

    scores: dict[str, np.ndarray] = {}
    for split in ("valid", "test"):
        parts = []
        for name in ("v3", "v5"):
            path = OUTPUT / name / f"scores_{split}.npy"
            if not path.exists():
                raise SystemExit(f"{name} must be run before v6 ({path} missing)")
            parts.append(np.load(path).astype(np.float64))
        assays = data[split]["assays"]
        combined = np.zeros(len(assays), dtype=np.float64)
        for part in parts:
            ranked = np.empty(len(part), dtype=np.float64)
            for assay in set(assays.tolist()):
                rows = np.flatnonzero(assays == assay)
                order = rankdata(part[rows], method="average")
                ranked[rows] = (order - 1.0) / max(len(rows) - 1, 1)
            combined += ranked
        scores[split] = combined / len(parts)
    return scores


VARIANTS: dict[str, tuple[str, Callable[[dict[str, Any]], dict[str, np.ndarray]]]] = {
    "v0": ("released configuration, pooled fit", variant_v0),
    "v1": ("within-assay rank-normalised features", variant_v1),
    "v2": ("per-endpoint specialist heads blended with pooled", variant_v2),
    "v3": ("within-assay ranks + specialists + more capacity", variant_v3),
    "v4": ("regress the within-assay percentile instead of a binary label", variant_v4),
    "v5": ("percentile regression + per-endpoint specialists", variant_v5),
    "v6": ("rank-average of v3 and v5", variant_v6),
    "v7": ("explicit log-odds x burial interactions (RSALOR lesson)", variant_v7),
    "v8": ("v5 recipe plus RSALOR interactions, one variable changed", variant_v8),
}


def load() -> dict[str, Any]:
    _log(f"loading {CACHE.name}")
    cache = np.load(CACHE, allow_pickle=False)
    data: dict[str, Any] = {}
    for split in SPLITS:
        data[split] = {
            "x": np.concatenate(
                (cache[f"combined_{split}"], cache[f"evolution_{split}"]), axis=1
            ),
            "y": cache[f"label_{split}"],
            "assays": cache[f"assay_{split}"],
            "endpoints": cache[f"endpoint_{split}"],
            "targets": cache[f"target_{split}"],
            "mutations": cache[f"mutation_{split}"],
        }
        _log(f"  {split}: {data[split]['x'].shape[0]:,} rows x {data[split]['x'].shape[1]} features")
    return data


def write_report() -> int:
    results = json.loads((OUTPUT / "iterations.json").read_text(encoding="utf-8"))
    order = [name for name in VARIANTS if name in results]
    base = results["v0"]
    lines = [
        "# Mutation-head iteration (0.24)",
        "",
        "Seven variants of the mutation-fitness head, all on the identical cached feature",
        "matrix (384,373 train / 98,170 valid / 119,212 test rows, 213 features).",
        "",
        "**Every design decision was made on the validation split.** Test is reported for the",
        "record only. Variants that did not work are kept here rather than deleted.",
        "",
        "## All variants",
        "",
        "| Variant | Description | valid AUC | valid rho | test AUC | test rho |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for name in order:
        entry = results[name]
        lines.append(
            f"| `{name}` | {entry['description']} | {entry['valid']['global_auc']:.4f} | "
            f"{entry['valid']['mean_assay_spearman']:+.4f} | {entry['test']['global_auc']:.4f} | "
            f"{entry['test']['mean_assay_spearman']:+.4f} |"
        )
    best_auc = max(order, key=lambda n: results[n]["valid"]["global_auc"])
    best_rho = max(order, key=lambda n: results[n]["valid"]["mean_assay_spearman"])
    lines += [
        "",
        f"Selected on validation AUC: **{best_auc}**. Selected on validation Spearman: "
        f"**{best_rho}**. No single-metric rule was declared in advance, so both are named.",
        "",
        "## Change against the released head, on test",
        "",
        "| Variant | AUC | vs v0 | Spearman | vs v0 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in order:
        entry = results[name]["test"]
        lines.append(
            f"| `{name}` | {entry['global_auc']:.4f} | "
            f"{entry['global_auc'] - base['test']['global_auc']:+.4f} | "
            f"{entry['mean_assay_spearman']:+.4f} | "
            f"{entry['mean_assay_spearman'] - base['test']['mean_assay_spearman']:+.4f} |"
        )
    lines += ["", "## Per-endpoint AUC on test", "",
              "| Variant | " + " | ".join(ENDPOINTS) + " |",
              "| --- | " + " | ".join("---:" for _ in ENDPOINTS) + " |"]
    for name in order:
        cells = results[name]["test"]["by_endpoint"]
        lines.append(
            f"| `{name}` | " + " | ".join(
                f"{cells[e]['global_auc']:.4f}" if e in cells and cells[e]["global_auc"] else "—"
                for e in ENDPOINTS
            ) + " |"
        )
    lines += ["", "## Per-endpoint mean assay Spearman on test", "",
              "| Variant | " + " | ".join(ENDPOINTS) + " |",
              "| --- | " + " | ".join("---:" for _ in ENDPOINTS) + " |"]
    for name in order:
        cells = results[name]["test"]["by_endpoint"]
        lines.append(
            f"| `{name}` | " + " | ".join(
                f"{cells[e]['mean_assay_spearman']:+.4f}"
                if e in cells and cells[e]["mean_assay_spearman"] is not None else "—"
                for e in ENDPOINTS
            ) + " |"
        )
    lines += [
        "",
        "## A leak found and closed",
        "",
        "The first run of `v1` scored **0.9926** AUC. That was not a result. Six of the 213",
        "features are constant within an assay, and the row order of the cache correlates with",
        "the label at a median Spearman of **+0.60** across 30 of 38 assays. Rank-normalising",
        "with a position-based tie-break therefore converted any constant feature into a direct",
        "readout of the label. Ties now take the average rank, which leaves a constant feature",
        "constant, and `v1` scores 0.7793.",
        "",
        "The underlying hazard belongs to the cached data, not to this script: **row order in",
        "the feature cache carries label information**, so any future work on this cache must",
        "avoid letting position leak into a feature.",
        "",
        "## What this did and did not achieve",
        "",
        "- AUC moved and the move is real but modest. For scale, adding the entire evolutionary",
        "  modality in 0.23 bought +0.024 global AUC; the best variant here buys about half that.",
        "- Spearman barely moved in aggregate, despite `v4`/`v5` training directly on the",
        "  within-assay percentile, which is the quantity Spearman measures.",
        "- The gains concentrate where they were predicted to: binding AUC +0.040 and stability",
        "  Spearman +0.047. Organismal fitness, which is 48% of held variants, barely moves, and",
        "  that is what caps the pooled number.",
        "- Every variant uses the same 213 features. Only the target, the normalisation, the",
        "  capacity and the ensembling changed. The remaining headroom is in **features** -",
        "  deeper MSA profiles, or a protein language model - not in the estimator.",
        "",
    ]
    (OUTPUT / "HEAD_ITERATION.md").write_text(chr(10).join(lines), encoding="utf-8")
    _log(f"wrote {OUTPUT / 'HEAD_ITERATION.md'}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", default="all")
    parser.add_argument("--report", action="store_true", help="write the markdown summary and exit")
    options = parser.parse_args()
    if options.report:
        return write_report()
    wanted = list(VARIANTS) if options.variant == "all" else options.variant.split(",")
    data = load()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    existing = OUTPUT / "iterations.json"
    if existing.exists():
        results = json.loads(existing.read_text(encoding="utf-8"))

    for name in wanted:
        description, builder = VARIANTS[name]
        _log(f"== {name}: {description}")
        started = time.perf_counter()
        scores = builder(data)
        entry: dict[str, Any] = {"description": description}
        for split in ("valid", "test"):
            entry[split] = evaluate(
                data[split]["y"], scores[split], data[split]["assays"],
                data[split]["endpoints"], data[split]["targets"],
            )
        entry["fit_seconds"] = round(time.perf_counter() - started, 1)
        results[name] = entry
        version = OUTPUT / name
        version.mkdir(parents=True, exist_ok=True)
        (version / "metrics.json").write_text(
            json.dumps(entry, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        for split in ("valid", "test"):
            np.save(version / f"scores_{split}.npy", scores[split].astype(np.float32))
        _log(
            f"   valid: auc {entry['valid']['global_auc']:.4f}  "
            f"rho {entry['valid']['mean_assay_spearman']:+.4f}   "
            f"test: auc {entry['test']['global_auc']:.4f}  "
            f"rho {entry['test']['mean_assay_spearman']:+.4f}   ({entry['fit_seconds']}s)"
        )
        (OUTPUT / "iterations.json").write_text(
            json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return 0


# --------------------------------------------------- new information from profiles

PROFILES = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "profiles.json.gz"
PROFILE_FEATURE_COUNT = 6


def _profile_rank_features(data_split: dict[str, Any]) -> np.ndarray:
    """Rank of the substituted residue among all 20 at its position.

    The 18 shipped evolution features summarise the position distribution with
    probabilities and their log ratio. Every PSSM-based method in the literature
    also uses the *rank* of the residue in that distribution, which is far more
    stable than a raw probability when the alignment is shallow: a log-odds of
    -4 means something quite different at depth 50 than at depth 50,000, but
    "17th of 20 residues seen here" means the same thing at both.

    This reads the retained profiles directly, so it adds information the cached
    matrix never carried rather than recombining what it already had.
    """

    from protein_audit.mutation_fitness import parse_proteingym_mutations

    raw = json.loads(gzip.decompress(PROFILES.read_bytes()).decode("utf-8"))
    index, profiles = raw["assay_profiles"], raw["profiles"]
    assays, mutations = data_split["assays"], data_split["mutations"]
    output = np.zeros((len(assays), PROFILE_FEATURE_COUNT), dtype=np.float32)
    cache: dict[str, Any] = {}
    for row in range(len(assays)):
        assay = str(assays[row])
        if assay not in cache:
            identifier = index.get(assay)
            cache[assay] = profiles.get(identifier) if identifier else None
        profile = cache[assay]
        if profile is None:
            continue
        order = str(profile.get("amino_acid_order", "ACDEFGHIKLMNPQRSTVWY"))
        parsed = parse_proteingym_mutations(str(mutations[row]))
        collected: list[tuple[float, float, float]] = []
        for position, wildtype, alternate in parsed:
            item = profile.get("positions", {}).get(str(position))
            if not isinstance(item, dict) or item.get("reference") != wildtype:
                continue
            probabilities = item.get("probabilities")
            left, right = order.find(wildtype), order.find(alternate)
            if not isinstance(probabilities, list) or left < 0 or right < 0:
                continue
            values = [float(value) for value in probabilities]
            mutant, native = values[right], values[left]
            better = sum(1 for value in values if value > mutant)
            collected.append((
                1.0 - better / max(len(values) - 1, 1),
                1.0 - sum(1 for value in values if value > native) / max(len(values) - 1, 1),
                sum(value for value in values if value > mutant),
            ))
        if not collected:
            continue
        mutant_ranks = [item[0] for item in collected]
        native_ranks = [item[1] for item in collected]
        mass = [item[2] for item in collected]
        output[row] = (
            1.0,
            float(np.mean(mutant_ranks)),
            float(np.min(mutant_ranks)),
            float(np.mean(native_ranks)),
            float(np.mean(native_ranks) - np.mean(mutant_ranks)),
            float(np.mean(mass)),
        )
    return output


def variant_v9(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """v5 recipe plus position-level rank features read from the profiles."""

    extra = {split: _profile_rank_features(data[split]) for split in SPLITS}
    train = _rank_within_assay(
        np.concatenate((data["train"]["x"], extra["train"]), axis=1), data["train"]["assays"]
    )
    target = _rank_target(data["train"]["targets"], data["train"]["assays"])
    built = {
        split: _rank_within_assay(
            np.concatenate((data[split]["x"], extra[split]), axis=1), data[split]["assays"]
        )
        for split in ("valid", "test")
    }
    pooled = _fit_regressor(train, target)
    scores = {split: pooled.predict(built[split]) for split in ("valid", "test")}
    for endpoint in ENDPOINTS:
        rows = np.flatnonzero(data["train"]["endpoints"] == endpoint)
        if len(rows) < 5_000:
            continue
        specialist = _fit_regressor(train[rows], target[rows])
        for split in ("valid", "test"):
            target_rows = np.flatnonzero(data[split]["endpoints"] == endpoint)
            if not len(target_rows):
                continue
            local = specialist.predict(built[split][target_rows])
            scores[split][target_rows] = 0.5 * scores[split][target_rows] + 0.5 * local
    return scores


VARIANTS["v9"] = ("position-level PSSM rank features from the profiles", variant_v9)


# ------------------------------------------------ optional protein language model

# ESM-2 650M features are generated outside this tree (weights are 2.5 GB and the
# core stays offline and stdlib-only). Point this at the directory holding
# esm2_features_{split}.npy, or the variants below skip with an explanation.
ESM_FEATURE_COUNT = 6


def _esm_features(split: str, rows: int) -> np.ndarray:
    path = require_features(split) / f"esm2_features_{split}.npy"
    matrix = np.load(path)
    if matrix.shape != (rows, ESM_FEATURE_COUNT):
        raise SystemExit(f"{path} has shape {matrix.shape}, expected ({rows}, {ESM_FEATURE_COUNT})")
    return matrix


def _fit_with_extra(data: dict[str, Any], extra: dict[str, np.ndarray], interactions: bool):
    def build(split: str) -> np.ndarray:
        base = data[split]["x"]
        if interactions:
            base = _rsalor_interactions(base)
        return _rank_within_assay(
            np.concatenate((base, extra[split]), axis=1), data[split]["assays"]
        )

    train = build("train")
    target = _rank_target(data["train"]["targets"], data["train"]["assays"])
    built = {split: build(split) for split in ("valid", "test")}
    pooled = _fit_regressor(train, target)
    scores = {split: pooled.predict(built[split]) for split in ("valid", "test")}
    for endpoint in ENDPOINTS:
        rows = np.flatnonzero(data["train"]["endpoints"] == endpoint)
        if len(rows) < 5_000:
            continue
        specialist = _fit_regressor(train[rows], target[rows])
        for split in ("valid", "test"):
            target_rows = np.flatnonzero(data[split]["endpoints"] == endpoint)
            if not len(target_rows):
                continue
            local = specialist.predict(built[split][target_rows])
            scores[split][target_rows] = 0.5 * scores[split][target_rows] + 0.5 * local
    return scores


def variant_v10(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """v5 recipe plus six ESM-2 650M features.

    ESM-2 alone reaches +0.4466 mean assay Spearman against the ensemble's
    +0.5102, so it cannot replace the head. But the two agree at only +0.65, and
    a parameter-free rank-average of them already reaches +0.5236. Fitting the
    language model in as features should beat averaging, because the fit can
    learn where to trust it rather than weighting it equally everywhere.
    """

    extra = {split: _esm_features(split, len(data[split]["y"])) for split in SPLITS}
    return _fit_with_extra(data, extra, interactions=False)


def variant_v11(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """v10 plus the RSALOR interaction block."""

    extra = {split: _esm_features(split, len(data[split]["y"])) for split in SPLITS}
    return _fit_with_extra(data, extra, interactions=True)


VARIANTS["v10"] = ("v5 recipe plus ESM-2 650M features", variant_v10)
VARIANTS["v11"] = ("v10 plus RSALOR interactions", variant_v11)


def _rank_average(data: dict[str, Any], names: tuple[str, ...]) -> dict[str, np.ndarray]:
    scores: dict[str, np.ndarray] = {}
    for split in ("valid", "test"):
        assays = data[split]["assays"]
        total = np.zeros(len(assays), dtype=np.float64)
        for name in names:
            path = OUTPUT / name / f"scores_{split}.npy"
            if not path.exists():
                raise SystemExit(f"{name} must be run before this variant ({path} missing)")
            part = np.load(path).astype(np.float64)
            ranked = np.empty(len(part), dtype=np.float64)
            for assay in set(assays.tolist()):
                rows = np.flatnonzero(assays == assay)
                ranked[rows] = (rankdata(part[rows], method="average") - 1.0) / max(len(rows) - 1, 1)
            total += ranked
        scores[split] = total / len(names)
    return scores


def variant_v12(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Rank-average the language-model fit with the best classical fit.

    v10 carries ESM-2; v3 is the strongest purely classical variant and was
    trained as a classifier rather than a percentile regressor. Averaging their
    within-assay ranks combines two different feature sets and two different
    objectives, which is the cheapest remaining source of gain.
    """

    return _rank_average(data, ("v10", "v3"))


def variant_v13(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Rank-average across the language-model fit and both classical families."""

    return _rank_average(data, ("v10", "v3", "v8"))


VARIANTS["v12"] = ("rank-average of v10 and v3", variant_v12)
VARIANTS["v13"] = ("rank-average of v10, v3 and v8", variant_v13)


# ------------------------------------------------------- physicochemical block

# The 154 sequence features carry only three property deltas: binary hydrophobic
# set membership, an integer charge at neutral pH, and volume. Everything else is
# residue identity, composition or position. Published scales below add the
# physical chemistry that is missing, most importantly side-chain ionisation.
KYTE_DOOLITTLE = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5, "Q": -3.5, "E": -3.5,
    "G": -0.4, "H": -3.2, "I": 4.5, "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8,
    "P": -1.6, "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
GRANTHAM_COMPOSITION = {
    "A": 0.0, "R": 0.65, "N": 1.33, "D": 1.38, "C": 2.75, "Q": 0.89, "E": 0.92,
    "G": 0.74, "H": 0.58, "I": 0.0, "L": 0.0, "K": 0.33, "M": 0.0, "F": 0.0,
    "P": 0.39, "S": 1.42, "T": 0.71, "W": 0.13, "Y": 0.20, "V": 0.0,
}
GRANTHAM_POLARITY = {
    "A": 8.1, "R": 10.5, "N": 11.6, "D": 13.0, "C": 5.5, "Q": 10.5, "E": 12.3,
    "G": 9.0, "H": 10.4, "I": 5.2, "L": 4.9, "K": 11.3, "M": 5.7, "F": 5.2,
    "P": 8.0, "S": 9.2, "T": 8.6, "W": 5.4, "Y": 6.2, "V": 5.9,
}
GRANTHAM_VOLUME = {
    "A": 31.0, "R": 124.0, "N": 56.0, "D": 54.0, "C": 55.0, "Q": 85.0, "E": 83.0,
    "G": 3.0, "H": 96.0, "I": 111.0, "L": 111.0, "K": 119.0, "M": 105.0,
    "F": 132.0, "P": 32.5, "S": 32.0, "T": 61.0, "W": 170.0, "Y": 136.0, "V": 84.0,
}
# Side-chain pKa. Absent means the side chain does not titrate near physiological pH.
SIDE_CHAIN_PKA = {"D": 3.65, "E": 4.25, "H": 6.00, "C": 8.18, "Y": 10.07, "K": 10.53, "R": 12.48}
CATIONIC = {"H", "K", "R"}
CHOU_FASMAN_HELIX = {
    "A": 1.42, "R": 0.98, "N": 0.67, "D": 1.01, "C": 0.70, "Q": 1.11, "E": 1.51,
    "G": 0.57, "H": 1.00, "I": 1.08, "L": 1.21, "K": 1.16, "M": 1.45, "F": 1.13,
    "P": 0.57, "S": 0.77, "T": 0.83, "W": 1.08, "Y": 0.69, "V": 1.06,
}
CHOU_FASMAN_SHEET = {
    "A": 0.83, "R": 0.93, "N": 0.89, "D": 0.54, "C": 1.19, "Q": 1.10, "E": 0.37,
    "G": 0.75, "H": 0.87, "I": 1.60, "L": 1.30, "K": 0.74, "M": 1.05, "F": 1.38,
    "P": 0.55, "S": 0.75, "T": 1.19, "W": 1.37, "Y": 1.47, "V": 1.70,
}
FLEXIBILITY = {
    "A": 0.984, "C": 0.906, "D": 1.068, "E": 1.094, "F": 0.915, "G": 1.031,
    "H": 0.950, "I": 0.927, "K": 1.102, "L": 0.935, "M": 0.952, "N": 1.048,
    "P": 1.049, "Q": 1.037, "R": 1.008, "S": 1.046, "T": 0.997, "V": 0.931,
    "W": 0.904, "Y": 0.929,
}
AROMATIC = {"F", "W", "Y", "H"}
ASSAY_PH = 7.0
PHYSICOCHEMICAL_COUNT = 20


def _grantham(left: str, right: str) -> float:
    composition = GRANTHAM_COMPOSITION[left] - GRANTHAM_COMPOSITION[right]
    polarity = GRANTHAM_POLARITY[left] - GRANTHAM_POLARITY[right]
    volume = GRANTHAM_VOLUME[left] - GRANTHAM_VOLUME[right]
    return 50.723 * math.sqrt(
        1.833 * composition ** 2 + 0.1018 * polarity ** 2 + 0.000399 * volume ** 2
    )


def _charge_at_ph(residue: str, ph: float = ASSAY_PH) -> float:
    """Net side-chain charge from Henderson-Hasselbalch, not an integer at pH 7.

    Histidine is the residue this matters most for: an integer model calls it
    neutral, when at pH 7 it is about 9% protonated and its ionisation is exactly
    what makes it a common catalytic and pH-sensing residue.
    """

    pka = SIDE_CHAIN_PKA.get(residue)
    if pka is None:
        return 0.0
    fraction = 1.0 / (1.0 + 10.0 ** (ph - pka))
    return fraction if residue in CATIONIC else fraction - 1.0


def _physicochemical(mutations, length: int) -> list[float]:
    if not mutations:
        return [0.0] * PHYSICOCHEMICAL_COUNT
    count = len(mutations)
    hydropathy = [KYTE_DOOLITTLE[r] - KYTE_DOOLITTLE[w] for _, w, r in mutations]
    grantham = [_grantham(w, r) for _, w, r in mutations]
    helix = [CHOU_FASMAN_HELIX[r] - CHOU_FASMAN_HELIX[w] for _, w, r in mutations]
    sheet = [CHOU_FASMAN_SHEET[r] - CHOU_FASMAN_SHEET[w] for _, w, r in mutations]
    flex = [FLEXIBILITY[r] - FLEXIBILITY[w] for _, w, r in mutations]
    polarity = [GRANTHAM_POLARITY[r] - GRANTHAM_POLARITY[w] for _, w, r in mutations]
    charge = [_charge_at_ph(r) - _charge_at_ph(w) for _, w, r in mutations]
    pka_pairs = [
        SIDE_CHAIN_PKA[r] - SIDE_CHAIN_PKA[w]
        for _, w, r in mutations if w in SIDE_CHAIN_PKA and r in SIDE_CHAIN_PKA
    ]
    mean = lambda values: sum(values) / len(values)
    return [
        mean(hydropathy), sum(hydropathy) / count, max(abs(v) for v in hydropathy),
        mean(grantham), max(grantham), min(grantham),
        mean(helix), mean(sheet), mean(flex), mean(polarity),
        mean(charge), sum(charge), max(abs(v) for v in charge),
        mean(pka_pairs) if pka_pairs else 0.0,
        sum(1 for _, w, r in mutations if w not in SIDE_CHAIN_PKA and r in SIDE_CHAIN_PKA) / count,
        sum(1 for _, w, r in mutations if w in SIDE_CHAIN_PKA and r not in SIDE_CHAIN_PKA) / count,
        sum(1 for _, w, r in mutations if r == "P" and w != "P") / count,
        sum(1 for _, w, r in mutations if r == "G" and w != "G") / count,
        sum(1 for _, w, r in mutations if r in AROMATIC) - sum(1 for _, w, r in mutations if w in AROMATIC),
        sum(1 for _, w, r in mutations if r == "C") - sum(1 for _, w, r in mutations if w == "C"),
    ]


def _physicochemical_matrix(data_split: dict[str, Any]) -> np.ndarray:
    from protein_audit.mutation_fitness import parse_proteingym_mutations

    mutations = data_split["mutations"]
    out = np.zeros((len(mutations), PHYSICOCHEMICAL_COUNT), dtype=np.float32)
    for row in range(len(mutations)):
        parsed = [
            (p, w, r) for p, w, r in parse_proteingym_mutations(str(mutations[row]))
            if w in KYTE_DOOLITTLE and r in KYTE_DOOLITTLE
        ]
        out[row] = _physicochemical(parsed, 0)
    return out


def variant_v14(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """v11 plus a physicochemical block: pKa, hydropathy, Grantham, propensity."""

    extra = {
        split: np.concatenate(
            (_esm_features(split, len(data[split]["y"])), _physicochemical_matrix(data[split])),
            axis=1,
        )
        for split in SPLITS
    }
    return _fit_with_extra(data, extra, interactions=True)


def variant_v15(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """The physicochemical block alone, without the language model."""

    extra = {split: _physicochemical_matrix(data[split]) for split in SPLITS}
    return _fit_with_extra(data, extra, interactions=True)


VARIANTS["v14"] = ("v11 plus physicochemical block (pKa, hydropathy, Grantham)", variant_v14)
VARIANTS["v15"] = ("physicochemical block without the language model", variant_v15)


# ------------------------------ structure-conditioned substitution preferences

# The gap diagnosis ranked model families by how much they add when averaged with
# v11: hybrid MSA+structure +0.0307, MSA alone +0.0154, language model +0.0103,
# inverse folding +0.0048. We already carry MSA and structure, but concatenated,
# never coupled. v7/v8 tested the scalar coupling (log-odds x burial) and it was
# worth +0.003.
#
# This is the richer construction, and the one ProSST and S3F rely on: condition
# the entire residue preference on local geometry rather than scaling one number
# by it. A substitution score is estimated per (structural environment, wild
# type, mutant) from training outcomes alone, giving a learned BLOSUM per
# environment. A tree cannot build this itself, because it requires pooling rows
# across assays by that key, which no axis-aligned split can express.
#
# Inference is a table lookup, so this stays stdlib-only and auditable.
EXPOSED_COL = STRUCTURE_BASE + 5
INTERMEDIATE_COL = STRUCTURE_BASE + 6
BURIED_COL = STRUCTURE_BASE + 7
DENSITY_COL = STRUCTURE_BASE + 3
ENVIRONMENT_BINS = 9
SUBSTITUTION_PRIOR_COUNT = 3
_RESIDUES = "ACDEFGHIKLMNPQRSTVWY"
_RESIDUE_INDEX = {residue: index for index, residue in enumerate(_RESIDUES)}


def _environment_bin(matrix: np.ndarray, density_edges: tuple[float, float]) -> np.ndarray:
    """Discretise local structure into 9 environments: exposure x packing tercile."""

    exposure = np.argmax(
        np.stack([matrix[:, EXPOSED_COL], matrix[:, INTERMEDIATE_COL], matrix[:, BURIED_COL]], axis=1),
        axis=1,
    )
    density = matrix[:, DENSITY_COL]
    packing = np.digitize(density, density_edges)
    return exposure * 3 + packing


def _substitution_keys(mutations: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from protein_audit.mutation_fitness import parse_proteingym_mutations

    wild = np.full(len(mutations), -1, dtype=np.int16)
    mutant = np.full(len(mutations), -1, dtype=np.int16)
    count = np.zeros(len(mutations), dtype=np.int16)
    for row in range(len(mutations)):
        parsed = parse_proteingym_mutations(str(mutations[row]))
        count[row] = len(parsed)
        # The environment is a property of one position, so the table is defined
        # for single substitutions. Multi-mutants fall back to a neutral score.
        if len(parsed) == 1:
            _, left, right = parsed[0]
            wild[row] = _RESIDUE_INDEX.get(left, -1)
            mutant[row] = _RESIDUE_INDEX.get(right, -1)
    return wild, mutant, count


def _fit_substitution_prior(data: dict[str, Any]) -> dict[str, Any]:
    """Estimate P(favourable | environment, wild type, mutant) from training rows."""

    train = data["train"]
    density = train["x"][:, DENSITY_COL]
    edges = (float(np.quantile(density, 1 / 3)), float(np.quantile(density, 2 / 3)))
    bins = _environment_bin(train["x"], edges)
    wild, mutant, _ = _substitution_keys(train["mutations"])
    labels = train["y"].astype(np.float64)
    prior = float(labels.mean())
    # Beta-Binomial shrinkage toward the marginal keeps sparse cells honest; with
    # 9 x 20 x 20 cells over 384k rows the tail is thin.
    strength = 25.0
    totals = np.zeros((ENVIRONMENT_BINS, 20, 20), dtype=np.float64)
    positives = np.zeros_like(totals)
    usable = (wild >= 0) & (mutant >= 0)
    np.add.at(totals, (bins[usable], wild[usable], mutant[usable]), 1.0)
    np.add.at(positives, (bins[usable], wild[usable], mutant[usable]), labels[usable])
    table = (positives + strength * prior) / (totals + strength)
    # Marginals for the same substitution ignoring environment, and for the same
    # environment ignoring identity, so the feature block can express both.
    identity_totals = totals.sum(axis=0)
    identity_positives = positives.sum(axis=0)
    identity = (identity_positives + strength * prior) / (identity_totals + strength)
    return {
        "table": table, "identity": identity, "prior": prior,
        "edges": edges, "observations": totals,
    }


def _substitution_features(
    data_split: dict[str, Any], model: dict[str, Any]
) -> np.ndarray:
    bins = _environment_bin(data_split["x"], model["edges"])
    wild, mutant, count = _substitution_keys(data_split["mutations"])
    out = np.full((len(bins), SUBSTITUTION_PRIOR_COUNT), model["prior"], dtype=np.float32)
    usable = (wild >= 0) & (mutant >= 0)
    rows = np.flatnonzero(usable)
    conditioned = model["table"][bins[rows], wild[rows], mutant[rows]]
    marginal = model["identity"][wild[rows], mutant[rows]]
    support = model["observations"][bins[rows], wild[rows], mutant[rows]]
    out[rows, 0] = conditioned
    out[rows, 1] = conditioned - marginal
    out[rows, 2] = np.log1p(support)
    return out


def variant_v16(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """v11 plus a structure-conditioned substitution prior fitted on train only."""

    model = _fit_substitution_prior(data)
    extra = {
        split: np.concatenate(
            (_esm_features(split, len(data[split]["y"])),
             _substitution_features(data[split], model)),
            axis=1,
        )
        for split in SPLITS
    }
    return _fit_with_extra(data, extra, interactions=True)


VARIANTS["v16"] = ("v11 plus structure-conditioned substitution prior", variant_v16)


# ------------------------------------------------------- architecture variants

# Every variant so far used HistGradientBoosting with 400 iterations and 31
# leaves. That capacity is aimed at 384,373 rows, but the rows come from only 148
# training assays and generalisation is to unseen assays, so the effective sample
# size is 148. These test whether the estimator, rather than the features, is the
# binding constraint.


def _v11_matrices(data: dict[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    extra = {split: _esm_features(split, len(data[split]["y"])) for split in SPLITS}
    built = {
        split: _rank_within_assay(
            np.concatenate((_rsalor_interactions(data[split]["x"]), extra[split]), axis=1),
            data[split]["assays"],
        )
        for split in SPLITS
    }
    target = _rank_target(data["train"]["targets"], data["train"]["assays"])
    return built, target


def _equal_assay_weights(assays: np.ndarray) -> np.ndarray:
    """Weight every assay equally, rescaled to preserve total likelihood weight.

    Training assays range from 63 to 5,000 variants. Weighting by row count lets
    the large ones set the fit for the small ones, which is the same error that
    made the plate score fit at the population mean until landscapes were
    balanced.
    """

    weights = np.empty(len(assays), dtype=np.float64)
    unique = set(assays.tolist())
    per_assay = len(assays) / len(unique)
    for assay in unique:
        rows = np.flatnonzero(assays == assay)
        weights[rows] = per_assay / len(rows)
    return weights


def _score_with(estimator, built: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    predict = (
        (lambda m: estimator.predict_proba(m)[:, 1])
        if hasattr(estimator, "predict_proba") else estimator.predict
    )
    return {split: predict(built[split]) for split in ("valid", "test")}


def variant_v17(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """v11 features, but every training assay weighted equally."""

    built, target = _v11_matrices(data)
    weights = _equal_assay_weights(data["train"]["assays"])
    estimator = HistGradientBoostingRegressor(
        max_iter=400, max_leaf_nodes=31, min_samples_leaf=30,
        l2_regularization=2.0, learning_rate=0.05, random_state=42,
    ).fit(built["train"], target, sample_weight=weights)
    return _score_with(estimator, built)


def variant_v18(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """A neural net instead of trees.

    Axis-aligned splits approximate a product badly, which is the most likely
    reason the RSALOR interaction block was worth only +0.003. A dense network
    forms products and ratios natively, so if smooth interactions are what is
    missing this should find them.
    """

    from sklearn.neural_network import MLPRegressor

    built, target = _v11_matrices(data)
    estimator = MLPRegressor(
        hidden_layer_sizes=(128, 64), activation="relu", alpha=1e-3,
        learning_rate_init=1e-3, max_iter=60, early_stopping=True,
        n_iter_no_change=5, random_state=42,
    ).fit(built["train"], target)
    return _score_with(estimator, built)


def variant_v19(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """Ridge regression: the lowest-capacity model that can use every feature.

    If 148 training assays cannot support 400 boosted trees, a linear model on
    the same rank-normalised features should not be far behind, and the gap
    between this and v11 measures how much the extra capacity is really buying.
    """

    from sklearn.linear_model import Ridge

    built, target = _v11_matrices(data)
    estimator = Ridge(alpha=10.0, random_state=42).fit(built["train"], target)
    return _score_with(estimator, built)


def variant_v20(data: dict[str, Any]) -> dict[str, np.ndarray]:
    """v11 with the capacity cut to match 148 assays rather than 384,373 rows."""

    built, target = _v11_matrices(data)
    estimator = HistGradientBoostingRegressor(
        max_iter=150, max_leaf_nodes=8, min_samples_leaf=200,
        l2_regularization=20.0, learning_rate=0.05, random_state=42,
    ).fit(built["train"], target)
    return _score_with(estimator, built)


VARIANTS["v17"] = ("v11 features, every training assay weighted equally", variant_v17)
VARIANTS["v18"] = ("neural net instead of boosted trees", variant_v18)
VARIANTS["v19"] = ("ridge regression, lowest capacity", variant_v19)
VARIANTS["v20"] = ("boosted trees with capacity cut to the assay count", variant_v20)


if __name__ == "__main__":
    raise SystemExit(main())
