"""Does second-round ordering work on real landscapes, and does it know when it does not?

The module is validated here the way it will be used. Buy a plate of 96 with the
shipped selection, assay some of it, fit on those wells, and order the candidates
that were never bought. The measured outcomes of the ordered candidates are then
revealed and scored - they were never visible to the fit.

Three things are worth separating.

**Which wells were assayed?** Two designs are compared, because the choice
turns out to matter more than anything in the model. *Prefix* assays the
best-ranked N wells of the plate, which is what happens if wells are run in the
order the plate lists them. *Random* assays N wells drawn at random. Under the
prefix design every prediction is an extrapolation below everything the model
saw; under the random design the assayed and unassayed wells are exchangeable
and cross-validation estimates the right quantity.

**Which candidates can it order?** Two targets are separated, because they are
not equally hard. The *remainder of the same plate* is what the feature was
proposed for and is in distribution: those wells were selected by the same
score as the wells the model was fitted on. The *unbought pool* ranked just
below the plate is a harder, out-of-distribution ask, and the first run of this
script showed why it matters - on GB1 the model claimed +0.41 by cross-
validation inside the plate and delivered -0.11 on the pool. Cross-validation
inside the plate estimates performance on plate-like candidates, and nothing
else.

**Does the ordering beat what ships?** The comparison is against the shipped
order clause on the same unmeasured candidates, which is what a user would
otherwise fall back on.

**How many wells does it need?** Reported at several budgets, because "assay 24
first" and "assay 72 first" are different experiments and the answer decides
which one to run.

**Does the abstention fire when it should?** The same procedure is run against
shuffled outcomes. A method that produces a confident ordering from noise is
worse than no method, so the abstention rate on shuffled data is the headline
safety number, not a footnote.

Run with::

    PYTHONPATH=src;scripts python scripts/second_round_validation_0_24.py
"""

from __future__ import annotations

import json
import random
import statistics
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
from benchmark_plate_policies_0_24 import (  # noqa: E402
    DATASETS,
    build_candidates,
    policy_rank_profile_top96,
)

from protein_audit.second_round import order_next_round, spearman  # noqa: E402


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "second-round-0.24"
BUDGETS = (24, 48, 72)
ORDER_POOL = 200
SEED = 20260813


def log(message: str) -> None:
    print(message, flush=True)


def _row(candidate: Any, index: int) -> dict[str, Any]:
    """One candidate as the pipeline's CSV would present it."""

    row: dict[str, Any] = {
        "sequence_id": f"cand{index:06d}",
        "blosum_delta": candidate.blosum,
        "protein_sol_score": candidate.protein_sol,
        "mutation_count": float(len(candidate.mutations)),
        "sequence_length": float(len(candidate.sequence)),
        "high_findings": float(candidate.high_findings),
        "medium_findings": float(candidate.medium_findings),
        "low_findings": float(candidate.low_findings),
    }
    for name in (
        "prescreen", "production_rank", "fitness_rank", "fitness_activity",
        "fitness_binding", "fitness_expression", "fitness_stability",
    ):
        value = getattr(candidate, name)
        row[name] = "" if value is None else float(value)
    return row


def _evaluate(
    measured_rows: list[dict[str, Any]],
    outcomes: dict[str, float],
    order_rows: list[dict[str, Any]],
    truth: dict[str, float],
) -> dict[str, Any]:
    result = order_next_round(
        measured_rows, order_rows, outcomes=outcomes, direction="max",
    )
    entry: dict[str, Any] = {"status": result["status"]}
    if result.get("validation"):
        entry["claimed_spearman"] = result["validation"]["nested_out_of_fold_spearman"]
        entry["claimed_interval"] = result["validation"]["interval_95"]
        entry["fold_scheme"] = result["validation"]["fold_scheme"]
    if result.get("rank_shift"):
        entry["share_ranked_below_assayed"] = result["rank_shift"].get("share_below")
    if result.get("fit_quality"):
        entry["fit_interval"] = result["fit_quality"]["interval_95"]
    if result["status"] not in {"ordered", "unvalidated"}:
        entry["reason"] = result.get("reason")
        return entry
    scores = [item["score"] for item in result["ordering"]]
    actual = [truth[item["identifier"]] for item in result["ordering"]]
    entry["achieved_spearman"] = spearman(scores, actual)
    ranked = [truth[item["identifier"]] for item in result["ordering"]]
    entry["top_24_mean"] = statistics.fmean(ranked[:24])
    entry["pool_mean"] = statistics.fmean(ranked)
    entry["top_24_uplift"] = entry["top_24_mean"] - entry["pool_mean"]
    return entry


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    generator = random.Random(SEED)
    results: dict[str, Any] = {
        "schema_version": "protein-audit-second-round-validation/1.0",
        "budgets": list(BUDGETS),
        "order_pool": ORDER_POOL,
        "method": (
            "Buy 96 with the shipped selection, reveal the outcomes of the first N "
            "wells only, fit on those, then order candidates that were never bought "
            "and score against outcomes the fit never saw."
        ),
        "datasets": {},
    }
    honest: dict[tuple[str, int], list[float]] = {}
    shipped_baseline: dict[tuple[str, int], list[float]] = {}
    gaps: dict[str, list[float]] = {}
    shuffled_status: list[str] = []
    for name, filename, _ in DATASETS:
        candidates, _ = build_candidates(name, filename)
        rows = [_row(candidate, index) for index, candidate in enumerate(candidates)]
        truth = {
            rows[index]["sequence_id"]: candidates[index].target
            for index in range(len(candidates))
        }
        selection = policy_rank_profile_top96(candidates, 2024)
        # The rank the selection assigned, which is what a campaign CSV records.
        for place, index in enumerate(
            sorted(range(len(candidates)), key=lambda i: -selection.scores[i]), start=1
        ):
            rows[index]["selection_order"] = float(place)
        plate = list(selection.indices)
        plate_set = set(plate)
        # The pool to order: candidates the campaign ranked next but never bought.
        order_indices = [
            index for index in
            sorted(range(len(candidates)), key=lambda i: -selection.scores[i])
            if index not in plate_set
        ][:ORDER_POOL]
        order_rows = [rows[index] for index in order_indices]
        shipped_scores = [selection.scores[index] for index in order_indices]
        shipped_rho = spearman(
            shipped_scores, [truth[rows[index]["sequence_id"]] for index in order_indices]
        )
        entry: dict[str, Any] = {
            "plate_size": len(plate),
            "ordered_pool": len(order_rows),
            "shipped_order_clause_spearman_on_pool": shipped_rho,
            "budgets": {},
        }
        log(f"== {name}: shipped order clause scores {shipped_rho:+.4f} on the "
            f"{len(order_rows)} unbought candidates")
        for design in ("prefix", "random"):
          for budget in BUDGETS:
            if design == "prefix":
                measured_indices = plate[:budget]
            else:
                picker = random.Random(SEED + budget)
                measured_indices = sorted(picker.sample(plate, budget))
            chosen = set(measured_indices)
            remainder_indices = [index for index in plate if index not in chosen]
            measured_rows = [rows[index] for index in measured_indices]
            remainder_rows = [rows[index] for index in remainder_indices]
            outcomes = {
                rows[index]["sequence_id"]: truth[rows[index]["sequence_id"]]
                for index in measured_indices
            }
            shipped_remainder = spearman(
                [selection.scores[index] for index in remainder_indices],
                [truth[rows[index]["sequence_id"]] for index in remainder_indices],
            ) if len(remainder_indices) >= 3 else None
            remainder = _evaluate(measured_rows, outcomes, remainder_rows, truth)
            pool = _evaluate(measured_rows, outcomes, order_rows, truth)
            shuffled_values = list(outcomes.values())
            generator.shuffle(shuffled_values)
            shuffled = _evaluate(
                measured_rows,
                dict(zip(outcomes, shuffled_values, strict=True)),
                remainder_rows, truth,
            )
            shuffled_status.append(shuffled["status"])
            entry["budgets"][f"{design}-{budget}"] = {
                "design": design,
                "plate_remainder": remainder,
                "plate_remainder_wells": len(remainder_indices),
                "shipped_order_clause_spearman_on_remainder": shipped_remainder,
                "unbought_pool": pool,
                "shuffled_outcomes_on_remainder": shuffled,
            }
            if remainder["status"] in {"ordered", "unvalidated"}:
                key = (design, budget, remainder["status"])
                honest.setdefault(key, []).append(remainder["achieved_spearman"])
                shipped_baseline.setdefault(key, []).append(shipped_remainder or 0.0)
                remainder["calibration_gap"] = (
                    remainder["achieved_spearman"] - remainder["claimed_spearman"]
                )
                gaps.setdefault(design, []).append(remainder["calibration_gap"])
                log(f"   {design:6s} {budget:2d} wells -> "
                    f"{len(remainder_indices):2d} remaining [{remainder['status']}]: "
                    f"claimed {remainder['claimed_spearman']:+.4f}  "
                    f"achieved {remainder['achieved_spearman']:+.4f}  "
                    f"gap {remainder['calibration_gap']:+.4f}  "
                    f"(shipped {shipped_remainder:+.4f}, "
                    f"{remainder.get('fold_scheme', '?')})")
            else:
                log(f"   {design:6s} {budget:2d} wells -> "
                    f"{len(remainder_indices):2d} remaining: {remainder['status']}"
                    f"  | shuffled: {shuffled['status']}")
        results["datasets"][name] = entry

    summary: dict[str, Any] = {"by_budget": {}, "calibration": {}}
    for design in ("prefix", "random"):
        for budget in BUDGETS:
            key = f"{design}-{budget}"
            achieved = (
                honest.get((design, budget, "ordered"), [])
                + honest.get((design, budget, "unvalidated"), [])
            )
            baseline = (
                shipped_baseline.get((design, budget, "ordered"), [])
                + shipped_baseline.get((design, budget, "unvalidated"), [])
            )
            if not achieved:
                summary["by_budget"][key] = {"design": design, "ordered_on": 0}
                continue
            summary["by_budget"][key] = {
                "design": design,
                "target": "remainder of the same plate",
                "ordered_on": len(achieved),
                "of_datasets": len(DATASETS),
                "mean_achieved_spearman": statistics.fmean(achieved),
                "mean_shipped_spearman_on_same_rows": statistics.fmean(baseline),
                "beats_shipped_on": sum(
                    1 for a, b in zip(achieved, baseline, strict=True) if a > b
                ),
            }
    for design, values in gaps.items():
        summary["calibration"][design] = {
            "orderings": len(values),
            "median_gap": statistics.median(values),
            "worst_gap": min(values),
            "overstated_on": sum(1 for value in values if value < 0),
        }
    summary["shuffled_outcome_abstention_rate"] = (
        sum(1 for status in shuffled_status if status != "ordered") / len(shuffled_status)
        if shuffled_status else None
    )
    summary["shuffled_runs"] = len(shuffled_status)
    results["summary"] = summary
    log("")
    log(f"{'design':>8s}{'budget':>8s}{'ordered':>9s}{'achieved':>11s}"
        f"{'shipped':>10s}{'beats':>8s}")
    for design in ("prefix", "random"):
        for budget in BUDGETS:
            entry = summary["by_budget"][f"{design}-{budget}"]
            if not entry.get("ordered_on"):
                log(f"{design:>8s}{budget:>8d}{'0/5':>9s}{'abstained':>11s}")
                continue
            log(f"{design:>8s}{budget:>8d}"
                f"{entry['ordered_on']:>4d}/{entry['of_datasets']:<4d}"
                f"{entry['mean_achieved_spearman']:>+11.4f}"
                f"{entry['mean_shipped_spearman_on_same_rows']:>+10.4f}"
                f"{entry['beats_shipped_on']:>5d}/{entry['ordered_on']}")
    log("")
    for design, entry in sorted(summary["calibration"].items()):
        log(f"{design:>8s} calibration: {entry['orderings']} orderings, "
            f"median gap {entry['median_gap']:+.4f}, worst {entry['worst_gap']:+.4f}, "
            f"overstated on {entry['overstated_on']}/{entry['orderings']}")
    log("")
    log(f"abstention rate on shuffled outcomes: "
        f"{summary['shuffled_outcome_abstention_rate']:.0%} of "
        f"{summary['shuffled_runs']} runs")
    path = OUTPUT / "second-round-validation.json"
    path.write_text(json.dumps(results, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
