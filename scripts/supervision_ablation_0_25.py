"""How much of the ranking is supervision the published scorers did not have?

On identical rows the released ensemble reaches +0.5102 mean per-assay Spearman
and the ESM-2 variant +0.5423, placing them 6th and 1st among 97 published
scorers. Every one of those 97 is zero-shot. Ours is trained on 148 other
ProteinGym assays - the same corpus and the same kind of measurement, different
proteins - and that advantage has never been quantified.

It decides whether the comparison supports a ranking claim at all. A margin of
+0.0064 over the best published scorer is meaningless if supervision on sibling
assays is worth an order of magnitude more than that.

The instrument is a learning curve. Refit the released configuration on
k sibling assays for k from 1 to 148, several draws at each k, and score every
fit on the same held 38. Where the curve sits at small k, and how steeply it
climbs, is the size of the supervision advantage. Two genuine zero-shot points
are already measured on these rows and are drawn on the same axis: BLOSUM62 at
+0.2351 and ESM-2 650M at +0.4466.

Nothing here changes a shipped claim. It is a separate measurement, kept in its
own directory, whose purpose is to say whether an existing claim is supportable.

Run with::

    PYTHONPATH=src;scripts python scripts/supervision_ablation_0_25.py
"""

from __future__ import annotations

import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from protein_audit.plate_policy import spearman


ROOT = Path(__file__).parents[1]
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
OUTPUT = ROOT / "validation" / "supervision-ablation-0.25"
# Sibling-assay budgets. Small k is where the answer lives, so it is sampled
# densely and repeated; large k is nearly deterministic and repeated less.
BUDGETS = ((1, 5), (2, 5), (4, 5), (8, 4), (16, 3), (32, 3), (64, 2), (128, 2), (148, 1))
SEED = 20260814
# Already measured on these exact rows, in validation/spearman-comparison-0.24
# and validation/head-iteration-0.24. Drawn on the same axis for scale.
ZERO_SHOT_ANCHORS = {
    "BLOSUM62": 0.2351,
    "ESM-2 650M (zero-shot)": 0.4466,
}
RELEASED = 0.5102
WITH_ESM2 = 0.5423


def log(message: str) -> None:
    print(message, flush=True)


def _fit(matrix: np.ndarray, labels: np.ndarray) -> HistGradientBoostingClassifier:
    """The released configuration, unchanged; only the training set varies."""

    return HistGradientBoostingClassifier(
        max_iter=120, max_leaf_nodes=15, min_samples_leaf=30,
        l2_regularization=5.0, learning_rate=0.06,
        random_state=42, class_weight="balanced",
    ).fit(matrix, labels)


def _mean_assay_spearman(
    scores: np.ndarray, targets: np.ndarray, assays: np.ndarray
) -> float:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index, assay in enumerate(assays):
        grouped[str(assay)].append(index)
    values = [
        spearman([float(scores[i]) for i in rows], [float(targets[i]) for i in rows])
        for rows in grouped.values()
        if len(rows) >= 3
    ]
    return statistics.fmean(values)


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = np.load(CACHE, allow_pickle=False)
    train = np.concatenate((cache["combined_train"], cache["evolution_train"]), axis=1)
    labels = cache["label_train"]
    train_assays = cache["assay_train"]
    test = np.concatenate((cache["combined_test"], cache["evolution_test"]), axis=1)
    targets, test_assays = cache["target_test"], cache["assay_test"]

    assays = sorted(set(train_assays.tolist()))
    by_assay = {assay: np.flatnonzero(train_assays == assay) for assay in assays}
    log(f"{len(assays)} sibling training assays, {len(labels):,} rows, "
        f"{train.shape[1]} features")
    log(f"held: {len(set(test_assays.tolist()))} assays, {len(targets):,} variants")
    log(f"released ensemble on these rows: {RELEASED:+.4f}; with ESM-2 {WITH_ESM2:+.4f}")

    generator = random.Random(SEED)
    results: list[dict[str, Any]] = []
    started = time.perf_counter()
    for budget, repeats in BUDGETS:
        scores: list[float] = []
        for repeat in range(repeats):
            chosen = (
                assays if budget >= len(assays)
                else generator.sample(assays, budget)
            )
            rows = np.concatenate([by_assay[assay] for assay in chosen])
            if len(set(labels[rows].tolist())) < 2:
                continue
            estimator = _fit(train[rows], labels[rows])
            predicted = estimator.predict_proba(test)[:, 1]
            scores.append(_mean_assay_spearman(predicted, targets, test_assays))
        if not scores:
            continue
        entry = {
            "training_assays": budget,
            "draws": len(scores),
            "mean_spearman": statistics.fmean(scores),
            "minimum": min(scores),
            "maximum": max(scores),
            "training_rows": int(len(rows)),
        }
        results.append(entry)
        log(f"  {budget:>4d} assays x{len(scores)}: "
            f"{entry['mean_spearman']:+.4f} "
            f"[{entry['minimum']:+.4f}, {entry['maximum']:+.4f}]  "
            f"({entry['training_rows']:,} rows, "
            f"{time.perf_counter() - started:,.0f}s)")

    smallest = results[0]
    largest = results[-1]
    advantage = largest["mean_spearman"] - smallest["mean_spearman"]
    over_best_zero_shot = largest["mean_spearman"] - max(ZERO_SHOT_ANCHORS.values())
    margin_over_venusrem = 0.0064
    payload = {
        "schema_version": "protein-audit-supervision-ablation/1.0",
        "question": (
            "the head-to-head places the local heads 6th and 1st of 97 zero-shot "
            "scorers. This measures what the supervision those 97 did not have is "
            "worth, because a +0.0064 margin cannot support a ranking claim if "
            "supervision is worth far more than that"
        ),
        "held_assays": len(set(test_assays.tolist())),
        "held_variants": int(len(targets)),
        "released_ensemble_spearman": RELEASED,
        "with_esm2_spearman": WITH_ESM2,
        "zero_shot_anchors": ZERO_SHOT_ANCHORS,
        "curve": results,
        "supervision_advantage_1_to_all": advantage,
        "advantage_over_best_zero_shot_anchor": over_best_zero_shot,
        "margin_over_best_published_scorer": margin_over_venusrem,
        "supervision_dwarfs_the_margin": advantage > margin_over_venusrem * 3,
    }
    payload["conclusion"] = (
        f"training on {largest['training_assays']} sibling assays rather than "
        f"{smallest['training_assays']} is worth {advantage:+.4f} mean per-assay "
        f"Spearman. The margin over the best published scorer is "
        f"{margin_over_venusrem:+.4f}. "
        + (
            "Supervision is worth many times the margin, so the head-to-head ranking "
            "cannot be read as evidence that this method is better than the published "
            "zero-shot scorers; it is evidence that it is competitive with them while "
            "holding an advantage they do not."
            if payload["supervision_dwarfs_the_margin"] else
            "Supervision is not worth much more than the margin, so the comparison is "
            "closer to like-for-like than the caveat implied."
        )
    )
    path = OUTPUT / "supervision-ablation.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(payload["conclusion"])
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
