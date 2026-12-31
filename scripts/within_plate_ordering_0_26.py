"""Does any cheap ordering beat the model score inside the purchased 96?

0.24 asked this on five landscapes and answered no: nothing reliably improved on
the shipped ordering, so the plate is documented as a set rather than a ranking
and `plate_ordering_limit` went into the claim boundary.

Five landscapes is the same base that licensed two second-round conclusions
later overturned by a corpus forty times larger. A user-facing claim resting on
it deserves re-testing before it is trusted further. This re-runs the question on
the 38 held ProteinGym assays, every one of which holds at least 96 variants, on
data that is out of sample for the shipped model.

**This is not a like-for-like re-run of the 0.24 table.** That table's baseline
was the campaign's full composite order clause, tie-breaks included, which cannot
be reconstructed from cached predictions. The baseline here is the model score
that drives selection - closest in 0.24 terms to `primary_fitness_head`, which
scored -0.017 there. What this can settle is the operative question: does any
cheap reordering of the purchased 96 beat leaving them in model-score order.

The candidate set is 0.24's, plus three orderings that did not exist then, plus a
seeded random control. The control is not decoration: a tie-blind ranking in this
corpus once turned constant columns into row order and returned +0.71, and a
harness that cannot return zero on noise cannot be trusted to return zero here.

Run with::

    PYTHONPATH=src;scripts python scripts/within_plate_ordering_0_26.py
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import statistics
from pathlib import Path
from typing import Any

import numpy as np
from esm2_assets import require_features


ROOT = Path(__file__).parents[1]
CACHE = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "feature-cache.npz"
RELEASED = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "test-predictions.csv.gz"
RULE = ROOT / "validation" / "supervised-vs-rule-0.26" / "supervised-vs-rule.json"
OUTPUT = ROOT / "validation" / "within-plate-0.26"
PLATE = 96
DRAWS = 4000
SEED = 20260814
# A difference measured on a handful of assays is not a finding.
MINIMUM_PAIRED = 20
BASELINE = "model_score"
# 0.24's finding, for the record rather than for comparison: the composite order
# clause reached +0.015 across five landscapes and nothing beat it reliably.
PRIOR = {
    "base": "5 landscapes",
    "shipped_order_clause": 0.015,
    "best_alternative": {"name": "blosum_per_mutation", "mean": 0.102,
                         "beat_shipped_with_a_clear_interval_on": "2 of 5"},
    "conclusion": "no available ordering reliably improves on the shipped one",
}


def log(message: str) -> None:
    print(message, flush=True)


def _tied_ranks(block: np.ndarray) -> np.ndarray:
    order = np.argsort(block, kind="stable")
    positions = np.empty(len(block), dtype=np.float64)
    positions[order] = np.arange(len(block), dtype=np.float64)
    unique, inverse, counts = np.unique(block, return_inverse=True, return_counts=True)
    sums = np.zeros(len(unique))
    np.add.at(sums, inverse, positions)
    return (sums / counts)[inverse]


def _spearman(scores: np.ndarray, truth: np.ndarray) -> float | None:
    a, b = _tied_ranks(scores), _tied_ranks(truth)
    if a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def _feature_names() -> list[str]:
    from protein_audit.mutation_fitness import MUTATION_FEATURE_NAMES
    from protein_audit.structure_fitness import STRUCTURE_FEATURE_NAMES

    evolution = json.loads(
        gzip.decompress(
            (ROOT / "src" / "protein_audit" / "model_data"
             / "evolution_structure_mutation_fitness_v1.json.gz").read_bytes()
        ).decode()
    )["evolution_feature_names"]
    return (
        [f"esm2:{n}" for n in
         ("score", "mean_score", "min_score", "wt_logprob", "entropy", "mutant_rank")]
        + [f"msa:{n}" for n in evolution]
        + [f"sequence:{n}" for n in MUTATION_FEATURE_NAMES]
        + [f"structure:{n}" for n in STRUCTURE_FEATURE_NAMES]
    )


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = np.load(CACHE, allow_pickle=False)
    target, assays = cache["target_test"], cache["assay_test"]
    blosum = cache["blosum_test"].astype(np.float64)
    names = _feature_names()
    block = np.concatenate(
        (
            np.load(require_features("test") / "esm2_features_test.npy").astype(np.float32),
            cache["evolution_test"],
            cache["combined_test"],
        ),
        axis=1,
    )
    column = {name: i for i, name in enumerate(names)}

    with gzip.open(RELEASED, "rt", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) != len(target):
        raise SystemExit("the released prediction file is not aligned to the cache")
    for position in range(0, len(rows), 5000):
        if rows[position]["assay"] != str(assays[position]):
            raise SystemExit("the released prediction file is out of order")
    model_score = np.asarray([float(r["global_rank_score"]) for r in rows])

    mutation_count = block[:, column["sequence:mutation_count_capped"]].astype(np.float64)
    safe_count = np.where(mutation_count > 0, mutation_count, 1.0)
    rule = json.loads(RULE.read_text(encoding="utf-8"))["rules"]["stdlib"]

    generator = random.Random(SEED)
    noise = np.asarray([generator.random() for _ in range(len(target))])

    orderings: dict[str, np.ndarray] = {
        BASELINE: model_score,
        "blosum62": blosum,
        "blosum_per_mutation": blosum / safe_count,
        "mutation_count_fewest_first": -mutation_count,
        "esm2_marginal": block[:, column["esm2:score"]].astype(np.float64),
        "msa_sum_log_odds": block[:, column["msa:sum_log_odds_alt_vs_wt"]].astype(np.float64),
        "random_control": noise,
    }

    grouped: dict[str, list[int]] = {}
    for position, assay in enumerate(assays):
        grouped.setdefault(str(assay), []).append(position)

    per_assay: dict[str, dict[str, float]] = {name: {} for name in orderings}
    per_assay["rule_stdlib"] = {}
    plates = 0
    for assay, indices in sorted(grouped.items()):
        rows_index = np.asarray(indices)
        if len(rows_index) < PLATE:
            continue
        plates += 1
        chosen = rows_index[np.argsort(-model_score[rows_index], kind="stable")[:PLATE]]
        truth = target[chosen]
        for name, values in orderings.items():
            score = _spearman(values[chosen], truth)
            if score is not None:
                per_assay[name][assay] = score
        # The stdlib rule is rank-normalised inside the plate, which is where it
        # would have to work if it were used as an ordering.
        blend = np.zeros(PLATE)
        for feature, sign in zip(rule["columns"], rule["signs"], strict=True):
            ranks = _tied_ranks(block[chosen, feature].astype(np.float64))
            blend += sign * ranks / max(PLATE - 1, 1)
        score = _spearman(blend, truth)
        if score is not None:
            per_assay["rule_stdlib"][assay] = score

    log(f"{plates} assays hold a full plate; 0.24 measured 5 landscapes")

    # Never intersect across orderings. An ordering is undefined on an assay when
    # it is constant there - mutation_count is constant on any single-substitution
    # assay, which is most of ProteinGym, and the MSA terms are constant where no
    # profile applies. Intersecting drops to the handful of assays where every
    # ordering happens to vary, which is a pathological subset, not a sample. Each
    # ordering is scored where it is defined and paired against the baseline on the
    # assays where both are.
    for name, scored in sorted(per_assay.items()):
        log(f"  {name:30s} defined on {len(scored):>2d} of {plates} assays")

    bootstrap = random.Random(SEED + 1)
    summary: list[dict[str, Any]] = []
    for name in per_assay:
        values = [per_assay[name][a] for a in sorted(per_assay[name])]
        entry: dict[str, Any] = {
            "ordering": name,
            "mean_spearman": statistics.fmean(values),
            "median_spearman": statistics.median(values),
            "positive_on": sum(1 for v in values if v > 0),
            "assays": len(values),
        }
        if name != BASELINE:
            paired_on = sorted(set(per_assay[name]) & set(per_assay[BASELINE]))
            differences = [
                per_assay[name][a] - per_assay[BASELINE][a] for a in paired_on
            ]
            means = sorted(
                statistics.fmean(
                    differences[bootstrap.randrange(len(differences))]
                    for _ in range(len(differences))
                )
                for _ in range(DRAWS)
            )
            low, high = means[int(0.025 * DRAWS)], means[int(0.975 * DRAWS) - 1]
            entry["versus_baseline"] = {
                "mean_difference": statistics.fmean(differences),
                "interval_95": [low, high],
                "distinguishable_from_zero": low > 0.0 or high < 0.0,
                "better_on": sum(1 for d in differences if d > 0),
                "paired_on": len(differences),
            }
        summary.append(entry)
    summary.sort(key=lambda e: -e["mean_spearman"])

    log("")
    log(f"{'ordering':30s}{'mean':>9s}{'median':>9s}{'positive':>10s}"
        f"{'vs baseline':>14s}   interval")
    for entry in summary:
        versus = entry.get("versus_baseline")
        tail = ""
        if versus:
            mark = "clear" if versus["distinguishable_from_zero"] else "spans 0"
            tail = (f"{versus['mean_difference']:>+14.4f}   "
                    f"[{versus['interval_95'][0]:+.4f}, {versus['interval_95'][1]:+.4f}] "
                    f"{mark}, better on {versus['better_on']}/{versus['paired_on']}")
        log(f"{entry['ordering']:30s}{entry['mean_spearman']:>+9.4f}"
            f"{entry['median_spearman']:>+9.4f}"
            f"{entry['positive_on']:>7d}/{entry['assays']}{tail}")

    # A win has to be measured on enough assays to mean anything. The first run of
    # this script intersected across orderings, collapsed to three assays, and
    # duly declared two winners; MINIMUM_PAIRED exists so that cannot recur
    # silently.
    winners = [
        e for e in summary
        if e["ordering"] not in (BASELINE, "random_control")
        and e.get("versus_baseline", {}).get("distinguishable_from_zero")
        and e["versus_baseline"]["mean_difference"] > 0
        and e["versus_baseline"]["paired_on"] >= MINIMUM_PAIRED
    ]
    underpowered = [
        e["ordering"] for e in summary
        if e.get("versus_baseline", {}).get("paired_on", plates) < MINIMUM_PAIRED
    ]
    control = next(e for e in summary if e["ordering"] == "random_control")
    payload = {
        "schema_version": "protein-audit-within-plate-ordering/2.0",
        "question": (
            "0.24 concluded on five landscapes that no selection-time ordering beats "
            "the shipped one inside the purchased 96. This re-tests that on 38 held "
            "assays, because five landscapes is the base that licensed two "
            "second-round conclusions later overturned"
        ),
        "not_a_like_for_like_rerun": (
            "0.24's baseline was the campaign's composite order clause including "
            "tie-breaks, which cannot be reconstructed from cached predictions. The "
            "baseline here is the model score that drives selection, closest to "
            "0.24's primary_fitness_head at -0.017"
        ),
        "assays_with_a_full_plate": plates,
        "plate_size": PLATE,
        "draws": DRAWS,
        "prior_finding_0_24": PRIOR,
        "orderings": summary,
        "control_is_near_zero": abs(control["mean_spearman"]) < 0.05,
        "orderings_beating_the_baseline": [e["ordering"] for e in winners],
        "per_assay": per_assay,
    }
    payload["underpowered_orderings"] = underpowered
    payload["minimum_paired_assays"] = MINIMUM_PAIRED
    payload["conclusion"] = (
        (f"{len(winners)} ordering(s) beat the model score with an interval clear of "
         f"zero on at least {MINIMUM_PAIRED} assays: "
         f"{', '.join(e['ordering'] for e in winners)}. The 0.24 conclusion does not "
         f"survive a base up to {plates} assays wide and the claim boundary needs "
         f"revisiting.")
        if winners else
        (f"No ordering beats the model score with an interval clear of zero on at "
         f"least {MINIMUM_PAIRED} assays. The 0.24 conclusion, reached on five "
         f"landscapes, holds on a base up to {plates / 5:.1f} times wider: the plate "
         f"is a set, not a ranking, and plate_ordering_limit stands.")
    )
    path = OUTPUT / "within-plate-ordering.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log("")
    log(f"random control: {control['mean_spearman']:+.4f} "
        f"({'near zero as required' if payload['control_is_near_zero'] else 'NOT near zero - the harness is suspect'})")
    log(payload["conclusion"])
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
