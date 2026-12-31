"""Is the supervised ranking path worth keeping, or would a rule do?

Supervision buys +0.0129 mean per-assay Spearman over a six-term rule developed
without per-variant labels. That is a poor return on 148 training assays and
384,373 rows, and it raises a real question: ship the rule, delete the training
machinery, and keep a simpler tool at nearly the same performance.

The +0.0129 cannot answer it, for three reasons.

**It compares across a dependency boundary.** The shipped ensemble is stdlib-only.
The zero-shot rule's first and strongest component is the ESM-2 marginal, which
needs torch and 2.5 GB of weights. Replacing the ensemble with that rule does not
simplify the tool, it makes a required dependency of an optional extra. The cell
that matters - what a rule can do with no ESM-2 at all - has never been measured.
This script measures it, under the same search/confirm/test protocol.

**It is a difference of means with no interval.** Two rankers 0.013 apart across
38 assays need a paired bootstrap and a win count before either is called ahead.

**Spearman is not the product metric.** The tool fills 96 wells. Spearman scores
the whole ranking, including the order of variants nobody will ever buy. Uplift
at 96 is what a user pays for and the two can disagree.

Held-set disclosure. These 38 assays have now been evaluated four times: the
fixed blend, the developed rule's defective run (discarded), the developed rule,
and the stdlib rule introduced here. This run is not a search for the best of
those - it answers a different question, what a rule can reach without ESM-2 -
and the number it returns is reported whatever it says. Picking the winner of
four evaluations and quoting it as the result would be a selection effect, and
the ranking claims in this package are deliberately not built that way.

Run with::

    PYTHONPATH=src;scripts python scripts/supervised_vs_zero_shot_0_26.py
"""

from __future__ import annotations

import csv
import gzip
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
RELEASED = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "test-predictions.csv.gz"
WITH_ESM2 = ROOT / "validation" / "head-iteration-0.24" / "v11" / "scores_test.npy"
OUTPUT = ROOT / "validation" / "supervised-vs-rule-0.26"
# The published developed rule, reproduced here as a check on this
# implementation before its stdlib sibling is trusted.
PUBLISHED_RULE_SPEARMAN = 0.49728703519777195
# Identical to zero_shot_developed_0_25 so the two rules are searched on the same
# partition and differ only in what they were allowed to use.
SEED = 20260814
SEARCH_ASSAYS = 100
MAX_COMPONENTS = 6
MINIMUM_GAIN = 0.002
MINIMUM_DISTINCT = 20
PLATE = 96
DRAWS = 4000


def log(message: str) -> None:
    print(message, flush=True)


def _tied_ranks(block: np.ndarray) -> np.ndarray:
    """Ranks with ties averaged.

    Plain argsort ranking on a tied column returns row order, and row order in
    this corpus correlates with the measured value at about +0.6. That is not a
    hypothetical: it produced a +0.7131 artefact the first time this rule family
    was evaluated. Every ranking in this file goes through here.
    """

    order = np.argsort(block, kind="stable")
    positions = np.empty(len(block), dtype=np.float64)
    positions[order] = np.arange(len(block), dtype=np.float64)
    unique, inverse, counts = np.unique(block, return_inverse=True, return_counts=True)
    sums = np.zeros(len(unique))
    np.add.at(sums, inverse, positions)
    return (sums / counts)[inverse]


def _rank_within(values: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    out = np.empty(len(values), dtype=np.float32)
    for rows in groups:
        ranks = _tied_ranks(values[rows])
        out[rows] = (ranks / max(len(rows) - 1, 1)).astype(np.float32)
    return out


def _groups(assays: np.ndarray, keep: set[str] | None = None) -> list[np.ndarray]:
    index: dict[str, list[int]] = {}
    for position, assay in enumerate(assays):
        name = str(assay)
        if keep is not None and name not in keep:
            continue
        index.setdefault(name, []).append(position)
    return [np.asarray(rows) for rows in index.values()]


def _target_ranks(target: np.ndarray, groups: list[np.ndarray]) -> list[np.ndarray]:
    return [_tied_ranks(target[rows]) for rows in groups]


def _argsort_target_ranks(
    target: np.ndarray, groups: list[np.ndarray]
) -> list[np.ndarray]:
    """The convention zero_shot_developed_0_25 used for the *truth* side.

    That script tie-averaged the blend but ranked the measured values with a
    plain argsort. 16% of held rows carry a tied measured value, across 26 of the
    38 assays, so the two conventions disagree slightly. Both are computed here:
    the published convention to prove this implementation reproduces the recorded
    number exactly, and the tie-aware one because it is the correct measure.
    """

    out = []
    for rows in groups:
        block = target[rows]
        order = np.argsort(block, kind="stable")
        ranks = np.empty(len(block))
        ranks[order] = np.arange(len(block))
        out.append(ranks)
    return out


def _per_assay_spearman(
    scores: np.ndarray, truth: list[np.ndarray], groups: list[np.ndarray]
) -> list[float]:
    values = []
    for rows, block in zip(groups, truth, strict=True):
        ranks = _tied_ranks(scores[rows])
        if ranks.std() < 1e-12 or block.std() < 1e-12:
            continue
        values.append(float(np.corrcoef(ranks, block)[0, 1]))
    return values


def _mean_assay_spearman(
    scores: np.ndarray, truth: list[np.ndarray], groups: list[np.ndarray]
) -> float:
    values = _per_assay_spearman(scores, truth, groups)
    return statistics.fmean(values) if values else 0.0


def _feature_names(cache) -> list[str]:
    from protein_audit.mutation_fitness import MUTATION_FEATURE_NAMES
    from protein_audit.structure_fitness import STRUCTURE_FEATURE_NAMES

    payload = json.loads(
        gzip.decompress(
            (ROOT / "src" / "protein_audit" / "model_data"
             / "evolution_structure_mutation_fitness_v1.json.gz").read_bytes()
        ).decode()
    )
    names = (
        [f"esm2:{n}" for n in
         ("score", "mean_score", "min_score", "wt_logprob", "entropy", "mutant_rank")]
        + [f"msa:{n}" for n in payload["evolution_feature_names"]]
        + [f"sequence:{n}" for n in MUTATION_FEATURE_NAMES]
        + [f"structure:{n}" for n in STRUCTURE_FEATURE_NAMES]
    )
    expected = 6 + cache["evolution_train"].shape[1] + cache["combined_train"].shape[1]
    if len(names) != expected:
        raise SystemExit(f"name list is {len(names)}, feature blocks are {expected}")
    return names


def _block(split: str, cache) -> np.ndarray:
    return np.concatenate(
        (
            np.load(require_features(split) / f"esm2_features_{split}.npy").astype(np.float32),
            cache[f"evolution_{split}"],
            cache[f"combined_{split}"],
        ),
        axis=1,
    )


def _develop(
    label: str,
    allowed: list[int],
    ranked: np.ndarray,
    raw: np.ndarray,
    names: list[str],
    search: tuple[list[np.ndarray], list[np.ndarray]],
    confirm: tuple[list[np.ndarray], list[np.ndarray]],
) -> dict[str, Any]:
    """Greedy forward selection, orientation included, on the search assays only."""

    search_groups, search_truth = search
    confirm_groups, confirm_truth = confirm
    signs = np.ones(ranked.shape[1], dtype=np.float32)
    singles: list[tuple[float, int]] = []
    for column in allowed:
        score = _mean_assay_spearman(ranked[:, column], search_truth, search_groups)
        if score < 0:
            signs[column] = -1.0
            score = -score
        singles.append((score, column))
    singles.sort(reverse=True)
    log(f"  {label}: best singles " + ", ".join(
        f"{names[c].split(':', 1)[1][:22]} {s:+.4f}" for s, c in singles[:3]))

    oriented = ranked * signs
    chosen: list[int] = []
    best = 0.0
    history: list[dict[str, Any]] = []
    for _ in range(MAX_COMPONENTS):
        candidate: tuple[float, int] | None = None
        for _, column in singles[:60]:
            if column in chosen:
                continue
            score = _mean_assay_spearman(
                oriented[:, chosen + [column]].mean(axis=1), search_truth, search_groups
            )
            if candidate is None or score > candidate[0]:
                candidate = (score, column)
        if candidate is None or candidate[0] - best < MINIMUM_GAIN:
            break
        best, column = candidate
        chosen.append(column)
        history.append({"component": names[column], "search_spearman": best})
        log(f"    + {names[column]:44s} -> {best:+.4f}")
    confirmed = _mean_assay_spearman(
        oriented[:, chosen].mean(axis=1), confirm_truth, confirm_groups
    )
    log(f"  {label}: {len(chosen)} components, search {best:+.4f}, "
        f"confirm {confirmed:+.4f}")
    return {
        "components": [
            {"name": names[c], "inverted": bool(signs[c] < 0)} for c in chosen
        ],
        "columns": chosen,
        "signs": [float(signs[c]) for c in chosen],
        "selection_history": history,
        "search_spearman": best,
        "confirm_spearman": confirmed,
    }


def _apply(rule: dict[str, Any], raw: np.ndarray, groups: list[np.ndarray]) -> np.ndarray:
    block = np.empty((raw.shape[0], len(rule["columns"])), dtype=np.float32)
    for position, (column, sign) in enumerate(zip(rule["columns"], rule["signs"])):
        block[:, position] = _rank_within(raw[:, column], groups) * sign
    return block.mean(axis=1)


def _uplift(
    scores: np.ndarray, values: np.ndarray, groups: list[np.ndarray]
) -> list[float]:
    """Mean value in the top 96 minus the population mean, per assay."""

    out = []
    for rows in groups:
        if len(rows) < PLATE:
            continue
        block = scores[rows]
        top = np.argsort(-block, kind="stable")[:PLATE]
        out.append(float(values[rows][top].mean() - values[rows].mean()))
    return out


def _paired(a: list[float], b: list[float], generator: random.Random) -> dict[str, Any]:
    """Bootstrap the paired difference a - b over assays."""

    differences = [x - y for x, y in zip(a, b, strict=True)]
    count = len(differences)
    means = []
    for _ in range(DRAWS):
        means.append(
            statistics.fmean(
                differences[generator.randrange(count)] for _ in range(count)
            )
        )
    means.sort()
    low, high = means[int(0.025 * DRAWS)], means[int(0.975 * DRAWS) - 1]
    return {
        "mean_difference": statistics.fmean(differences),
        "interval_95": [low, high],
        "distinguishable_from_zero": low > 0.0 or high < 0.0,
        "wins": sum(1 for d in differences if d > 0),
        "of": count,
    }


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = np.load(CACHE, allow_pickle=False)
    names = _feature_names(cache)
    esm2_columns = {i for i, n in enumerate(names) if n.startswith("esm2:")}

    train = _block("train", cache)
    train_assays, train_target = cache["assay_train"], cache["target_train"]
    log(f"{train.shape[1]} candidate components, {train.shape[0]:,} development rows")

    assays = sorted({str(a) for a in train_assays})
    generator = random.Random(SEED)
    search_names = set(generator.sample(assays, SEARCH_ASSAYS))
    confirm_names = {a for a in assays if a not in search_names}
    all_groups = _groups(train_assays)
    started = time.perf_counter()
    ranked = np.empty_like(train)
    for column in range(train.shape[1]):
        ranked[:, column] = _rank_within(train[:, column], all_groups)
    log(f"rank-normalised {train.shape[1]} columns in {time.perf_counter() - started:,.0f}s")

    search_groups = _groups(train_assays, search_names)
    confirm_groups = _groups(train_assays, confirm_names)
    search = (search_groups, _target_ranks(train_target, search_groups))
    confirm = (confirm_groups, _target_ranks(train_target, confirm_groups))

    distinct = np.asarray([len(np.unique(train[:, c])) for c in range(train.shape[1])])
    usable = [c for c in range(train.shape[1]) if distinct[c] >= MINIMUM_DISTINCT]
    stdlib_pool = [c for c in usable if c not in esm2_columns]
    log(f"{len(usable)} components vary enough to rank with; "
        f"{len(stdlib_pool)} of them need no ESM-2")

    log("")
    log("developing two rules on the same 100 search assays:")
    with_esm2 = _develop("with ESM-2", usable, ranked, train, names, search, confirm)
    stdlib = _develop("stdlib only", stdlib_pool, ranked, train, names, search, confirm)

    # ------------------------------------------------------------- one test pass
    test = _block("test", cache)
    test_assays, test_target = cache["assay_test"], cache["target_test"]
    test_labels = cache["label_test"].astype(np.float64)
    test_groups = _groups(test_assays)
    truth = _target_ranks(test_target, test_groups)
    log("")
    log(f"held: {len(test_groups)} assays, {len(test_target):,} variants")

    with gzip.open(RELEASED, "rt", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(test_target):
        raise SystemExit("the released prediction file is not aligned to the cache")
    for position in range(0, len(rows), 5000):
        if rows[position]["assay"] != str(test_assays[position]):
            raise SystemExit("the released prediction file is out of order")
    scores = {
        "supervised stdlib (released)":
            np.asarray([float(r["global_rank_score"]) for r in rows], dtype=np.float32),
        "supervised + ESM-2": np.load(WITH_ESM2).astype(np.float32),
        "rule + ESM-2": _apply(with_esm2, test, test_groups),
        "rule stdlib": _apply(stdlib, test, test_groups),
    }

    per_assay = {name: _per_assay_spearman(s, truth, test_groups)
                 for name, s in scores.items()}
    means = {name: statistics.fmean(v) for name, v in per_assay.items()}

    # Reproduce the published figure under its own convention before trusting the
    # stdlib rule this script introduces alongside it.
    published_truth = _argsort_target_ranks(test_target, test_groups)
    as_published = statistics.fmean(
        _per_assay_spearman(scores["rule + ESM-2"], published_truth, test_groups)
    )
    reproduced = abs(as_published - PUBLISHED_RULE_SPEARMAN)
    log(f"published rule reproduced to {reproduced:.2e} under its own convention "
        f"({as_published:+.6f} against {PUBLISHED_RULE_SPEARMAN:+.6f})")
    log(f"  tie-aware on the measured side it is {means['rule + ESM-2']:+.4f}; "
        f"every figure below uses the tie-aware form")
    if reproduced > 1e-9:
        raise SystemExit("the published rule did not reproduce; nothing below is trustworthy")

    uplift_value = {name: _uplift(s, test_target, test_groups) for name, s in scores.items()}
    uplift_class = {name: _uplift(s, test_labels, test_groups) for name, s in scores.items()}
    plate_assays = len(uplift_value["rule stdlib"])
    log(f"{plate_assays} of {len(test_groups)} assays hold at least {PLATE} variants")

    log("")
    log(f"{'ranker':30s}{'spearman':>11s}{'uplift@96':>12s}{'fit-class':>11s}")
    for name in scores:
        log(f"{name:30s}{means[name]:>+11.4f}"
            f"{statistics.fmean(uplift_value[name]):>+12.4f}"
            f"{statistics.fmean(uplift_class[name]):>+11.4f}")

    baseline = "supervised stdlib (released)"
    comparisons: dict[str, Any] = {}
    bootstrap = random.Random(SEED + 1)
    for name in scores:
        if name == baseline:
            continue
        comparisons[name] = {
            "spearman": _paired(per_assay[name], per_assay[baseline], bootstrap),
            "measured_uplift_at_96": _paired(
                uplift_value[name], uplift_value[baseline], bootstrap),
            "fit_class_uplift_at_96": _paired(
                uplift_class[name], uplift_class[baseline], bootstrap),
        }
    log("")
    log(f"paired against {baseline}, {DRAWS:,} draws over assays:")
    for name, entry in comparisons.items():
        for metric, result in entry.items():
            mark = "clear of zero" if result["distinguishable_from_zero"] else "spans zero"
            log(f"  {name:22s} {metric:22s} {result['mean_difference']:+.4f} "
                f"[{result['interval_95'][0]:+.4f}, {result['interval_95'][1]:+.4f}] "
                f"{mark}, wins {result['wins']}/{result['of']}")

    payload = {
        "schema_version": "protein-audit-supervised-vs-rule/1.0",
        "question": (
            "supervision buys +0.0129 over a rule that needs ESM-2. This asks what a "
            "rule reaches with no ESM-2 at all, whether the difference survives a "
            "paired bootstrap, and whether it holds on the plate metric rather than "
            "on Spearman"
        ),
        "held_assays": len(test_groups),
        "held_variants": int(len(test_target)),
        "assays_with_a_full_plate": plate_assays,
        "rules": {"with_esm2": with_esm2, "stdlib": stdlib},
        "published_rule_check": {
            "recorded": PUBLISHED_RULE_SPEARMAN,
            "reproduced_under_the_published_convention": as_published,
            "absolute_difference": reproduced,
            "tie_aware_on_the_measured_side": means["rule + ESM-2"],
            "note": (
                "zero_shot_developed_0_25 tie-averaged the blend but ranked the "
                "measured values with a plain argsort. 16% of held rows carry a tied "
                "measured value, so the tie-aware figure is 0.0005 higher. The "
                "difference is immaterial and the recorded number is not restated; "
                "every figure in this file uses the tie-aware form"
            ),
        },
        "mean_spearman": means,
        "median_spearman": {n: statistics.median(v) for n, v in per_assay.items()},
        "mean_measured_uplift_at_96": {
            n: statistics.fmean(v) for n, v in uplift_value.items()},
        "mean_fit_class_uplift_at_96": {
            n: statistics.fmean(v) for n, v in uplift_class.items()},
        "paired_against_released": comparisons,
        "held_set_disclosure": (
            "these 38 assays have now been evaluated four times: the fixed blend, the "
            "developed rule's defective run (discarded), the developed rule, and the "
            "stdlib rule introduced here. This is not a search for the best of the "
            "four; the stdlib rule answers a separate question and its number is "
            "reported whatever it says"
        ),
        "per_assay_spearman": {
            n: dict(zip([str(cache["assay_test"][rows[0]]) for rows in test_groups], v))
            for n, v in per_assay.items()
        },
    }
    path = OUTPUT / "supervised-vs-rule.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
