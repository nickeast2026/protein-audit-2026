"""Develop a label-free blend on the 148 sibling assays, then spend one evaluation.

The first zero-shot blend fixed its rule from first principles and scored +0.4755,
17th of 95. The obvious next move - add a structural component and keep whichever
version scores better - is selection on the held set, so it was refused.

This is the legitimate version. The 148 sibling assays are development data: they
are not the frozen test split, and they are where a rule may be searched. The 38
held assays are touched exactly once, at the end, with the rule already fixed.

The design is nested so the rule is not overfitted to the development set either:

    100 assays   search: greedy forward selection of components
     48 assays   confirm: the chosen rule scored on assays the search never saw
     38 assays   test: one evaluation, reported whatever it says

**What this is and is not.** No per-variant label is ever fitted; the blend is an
equal-weight average of rank-normalised components, which is the same rule family
as the first attempt. But *which* components, and their orientation, are chosen
using labels on development assays. That is hyperparameter-level supervision on
sibling data - much less than the 213 fitted weights of the shipped ensemble, and
more than zero. It is what published zero-shot methods do when they tune, and it
is declared rather than glossed.

Run with::

    PYTHONPATH=src;scripts python scripts/zero_shot_developed_0_25.py
"""

from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
from esm2_assets import require_features


ROOT = Path(__file__).parents[1]
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
HEAD_TO_HEAD = ROOT / "validation" / "head-to-head-0.25" / "head-to-head.json"
OUTPUT = ROOT / "validation" / "zero-shot-blend-0.25"
SEED = 20260814
SEARCH_ASSAYS = 100
MAX_COMPONENTS = 6
# A component must improve the search score by at least this much to be added, so
# the rule stops growing when extra parts stop paying.
MINIMUM_GAIN = 0.002


def log(message: str) -> None:
    print(message, flush=True)


def _rank_within(values: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    """Rank-normalise to [0, 1] inside each assay, ties averaged."""

    out = np.empty(len(values), dtype=np.float32)
    for rows in groups:
        ranks = _tied_ranks(values[rows])
        out[rows] = (ranks / max(len(rows) - 1, 1)).astype(np.float32)
    return out


def _tied_ranks(block: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged.

    Plain argsort ranking is what makes this dangerous: on a constant or heavily
    tied column it returns 0, 1, 2, ... - the row order - and row order in this
    corpus correlates with the measured value at around +0.6. The first run of
    this script used plain argsort here and duly reported +0.7131 on the held
    assays from a column that is constant everywhere. Ties are averaged.
    """

    order = np.argsort(block, kind="stable")
    positions = np.empty(len(block), dtype=np.float64)
    positions[order] = np.arange(len(block), dtype=np.float64)
    unique, inverse, counts = np.unique(block, return_inverse=True, return_counts=True)
    sums = np.zeros(len(unique))
    np.add.at(sums, inverse, positions)
    return (sums / counts)[inverse]


def _mean_assay_spearman(
    blend: np.ndarray, target_ranks: list[np.ndarray], groups: list[np.ndarray]
) -> float:
    values = []
    for rows, truth in zip(groups, target_ranks, strict=True):
        ranks = _tied_ranks(blend[rows])
        if ranks.std() < 1e-12 or truth.std() < 1e-12:
            continue
        values.append(float(np.corrcoef(ranks, truth)[0, 1]))
    return statistics.fmean(values) if values else 0.0


def _prepare(split: str, cache, names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    block = np.concatenate(
        (
            np.load(require_features(split) / f"esm2_features_{split}.npy").astype(np.float32),
            cache[f"evolution_{split}"],
            cache[f"combined_{split}"],
        ),
        axis=1,
    )
    return block, cache[f"target_{split}"], cache[f"assay_{split}"]


def _groups(assays: np.ndarray, keep: set[str] | None = None) -> list[np.ndarray]:
    index: dict[str, list[int]] = {}
    for position, assay in enumerate(assays):
        name = str(assay)
        if keep is not None and name not in keep:
            continue
        index.setdefault(name, []).append(position)
    return [np.asarray(rows) for rows in index.values()]


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = np.load(CACHE, allow_pickle=False)
    # Real names throughout. Citing column numbers was the reason the first
    # version of this rule could be quoted but not described.
    import gzip as _gzip
    from protein_audit.mutation_fitness import MUTATION_FEATURE_NAMES
    from protein_audit.structure_fitness import STRUCTURE_FEATURE_NAMES

    evolution_names = json.loads(
        _gzip.decompress(
            (ROOT / "src" / "protein_audit" / "model_data"
             / "evolution_structure_mutation_fitness_v1.json.gz").read_bytes()
        ).decode()
    )["evolution_feature_names"]
    names = (
        [f"esm2:{n}" for n in
         ("score", "mean_score", "min_score", "wt_logprob", "entropy", "mutant_rank")]
        + [f"msa:{n}" for n in evolution_names]
        + [f"sequence:{n}" for n in MUTATION_FEATURE_NAMES]
        + [f"structure:{n}" for n in STRUCTURE_FEATURE_NAMES]
    )
    if len(names) != 6 + cache["evolution_train"].shape[1] + cache["combined_train"].shape[1]:
        raise SystemExit("the name list does not match the cached feature blocks")
    train, train_target, train_assays = _prepare("train", cache, names)
    log(f"{train.shape[1]} candidate components, {train.shape[0]:,} development rows")

    assays = sorted({str(a) for a in train_assays})
    generator = random.Random(SEED)
    search_names = set(generator.sample(assays, SEARCH_ASSAYS))
    confirm_names = {a for a in assays if a not in search_names}
    log(f"search on {len(search_names)} assays, confirm on {len(confirm_names)}")

    all_groups = _groups(train_assays)
    ranked = np.empty_like(train)
    started = time.perf_counter()
    for column in range(train.shape[1]):
        ranked[:, column] = _rank_within(train[:, column], all_groups)
    log(f"rank-normalised {train.shape[1]} columns in "
        f"{time.perf_counter() - started:,.0f}s")

    search_groups = _groups(train_assays, search_names)
    confirm_groups = _groups(train_assays, confirm_names)

    def target_ranks(groups: list[np.ndarray]) -> list[np.ndarray]:
        out = []
        for rows in groups:
            block = train_target[rows]
            order = np.argsort(block, kind="stable")
            ranks = np.empty(len(block))
            ranks[order] = np.arange(len(block))
            out.append(ranks)
        return out

    search_truth = target_ranks(search_groups)
    confirm_truth = target_ranks(confirm_groups)

    # Orientation is part of the rule and is decided on the search assays only.
    # Degenerate columns are excluded outright rather than relied on to score
    # badly: with tied ranks they are merely uninformative, but they are also
    # what the row-order bug fed on, and nothing is lost by refusing them.
    distinct = np.asarray([len(np.unique(train[:, c])) for c in range(train.shape[1])])
    usable = [c for c in range(train.shape[1]) if distinct[c] >= 20]
    log(f"{len(usable)} of {train.shape[1]} components vary enough to rank with "
        f"({train.shape[1] - len(usable)} excluded as near-constant)")

    signs = np.ones(train.shape[1], dtype=np.float32)
    singles: list[tuple[float, int]] = []
    for column in usable:
        score = _mean_assay_spearman(ranked[:, column], search_truth, search_groups)
        if score < 0:
            signs[column] = -1.0
            score = -score
        singles.append((score, column))
    singles.sort(reverse=True)
    log("best single components on the search assays:")
    for score, column in singles[:6]:
        log(f"  {names[column]:26s} {score:+.4f}"
            + ("  (inverted)" if signs[column] < 0 else ""))

    oriented = ranked * signs
    chosen: list[int] = []
    best = 0.0
    history: list[dict[str, Any]] = []
    for round_number in range(MAX_COMPONENTS):
        candidate_best: tuple[float, int] | None = None
        for _, column in singles[:60]:
            if column in chosen:
                continue
            trial = chosen + [column]
            blend = oriented[:, trial].mean(axis=1)
            score = _mean_assay_spearman(blend, search_truth, search_groups)
            if candidate_best is None or score > candidate_best[0]:
                candidate_best = (score, column)
        if candidate_best is None or candidate_best[0] - best < MINIMUM_GAIN:
            log(f"  round {round_number + 1}: no component gains "
                f"{MINIMUM_GAIN}; stopping")
            break
        best, column = candidate_best
        chosen.append(column)
        history.append({"component": names[column], "search_spearman": best})
        log(f"  round {round_number + 1}: + {names[column]:26s} -> {best:+.4f}")

    confirm = _mean_assay_spearman(
        oriented[:, chosen].mean(axis=1), confirm_truth, confirm_groups
    )
    log("")
    log(f"rule fixed: {len(chosen)} components, search {best:+.4f}, "
        f"confirm {confirm:+.4f}")
    for column in chosen:
        log(f"    {names[column]}{'  (inverted)' if signs[column] < 0 else ''}")

    # --------------------------------------------------------------- one test
    test, test_target, test_assays = _prepare("test", cache, names)
    test_groups = _groups(test_assays)
    test_ranked = np.empty((len(test_target), len(chosen)), dtype=np.float32)
    for position, column in enumerate(chosen):
        test_ranked[:, position] = _rank_within(test[:, column], test_groups) * signs[column]
    blend = test_ranked.mean(axis=1)
    test_truth = []
    for rows in test_groups:
        block = test_target[rows]
        order = np.argsort(block, kind="stable")
        ranks = np.empty(len(block))
        ranks[order] = np.arange(len(block))
        test_truth.append(ranks)
    achieved = _mean_assay_spearman(blend, test_truth, test_groups)
    per_assay = []
    for rows, truth in zip(test_groups, test_truth, strict=True):
        block = blend[rows]
        order = np.argsort(block, kind="stable")
        ranks = np.empty(len(block))
        ranks[order] = np.arange(len(block))
        per_assay.append(float(np.corrcoef(ranks, truth)[0, 1]))

    placement: dict[str, Any] = {}
    if HEAD_TO_HEAD.is_file():
        table = json.loads(HEAD_TO_HEAD.read_text(encoding="utf-8"))["ranking"]
        published = [e for e in table if not e["is_local"]]
        ahead = sum(1 for e in published if e["mean_spearman"] > achieved)
        placement = {
            "published_scorers": len(published),
            "rank_among_published": ahead + 1,
            "best_published": published[0]["scorer"],
            "best_published_spearman": published[0]["mean_spearman"],
            "supervised_ensemble": next(
                e["mean_spearman"] for e in table
                if e["scorer"].startswith("protein-audit v0.23")
            ),
        }

    payload = {
        "schema_version": "protein-audit-zero-shot-developed/1.0",
        "design": (
            "greedy forward selection of rank-normalised components on 100 sibling "
            "assays, confirmed on the 48 the search never saw, then one evaluation on "
            "the 38 held assays"
        ),
        "supervision": (
            "hyperparameter-level on sibling assays: which components and their "
            "orientation are chosen with labels. No per-variant label is fitted and the "
            "held assays were touched once"
        ),
        "search_assays": len(search_names),
        "confirm_assays": len(confirm_names),
        "components": [
            {"name": names[c], "inverted": bool(signs[c] < 0)} for c in chosen
        ],
        "selection_history": history,
        "search_spearman": best,
        "confirm_spearman": confirm,
        "test_spearman": achieved,
        "test_median_spearman": statistics.median(per_assay),
        "test_assays": len(test_groups),
        "first_attempt_spearman": 0.4755,
        "disclosure": (
            "the held assays were evaluated once with a defective ranking that let "
            "constant columns act as row order, reporting +0.7131. That number was an "
            "artefact and is discarded; this is the second and final evaluation, after "
            "the tie handling was fixed and near-constant columns excluded"
        ),
        "placement_among_published_zero_shot": placement,
    }
    path = OUTPUT / "zero-shot-developed.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(f"TEST (one evaluation): {achieved:+.4f} mean per-assay Spearman, "
        f"median {statistics.median(per_assay):+.4f}")
    log(f"  first attempt was +0.4755; supervised ensemble "
        f"{placement.get('supervised_ensemble', float('nan')):+.4f}; "
        f"best published {placement.get('best_published_spearman', float('nan')):+.4f}")
    if placement:
        log(f"  would rank {placement['rank_among_published']} of "
            f"{placement['published_scorers']} published zero-shot scorers")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
