"""A real evidence base for second-round ordering: 38 landscapes, not five.

The 0.25 record for this feature rested on five orderings across thirty cases,
four of them from one landscape. That is too thin to support any statement about
when the feature works, and it was recorded as such rather than dressed up.

The material for a better base was already in the repository. The 0.23 baseline
cache holds 119,212 held variants across 38 ProteinGym assays spanning five
endpoint types, each with a measured outcome and the evidence columns the
selection sees. Every assay is a library that can be bought from and assayed,
which is exactly the scenario this feature is for.

The protocol per assay is the one a user runs. Buy the top 96 by the shipped
sequence-ensemble score. Reveal the outcomes of N wells - either the best-ranked
N, which is what happens if wells are run in plate order, or N drawn at random.
Fit on those, order the rest, then reveal the rest and score. The ordered wells'
outcomes are never visible to the fit.

Three budgets, three random draws per budget, and a shuffled-outcome control for
every case: 38 x 3 x 4 real cases and as many controls, against the previous
thirty.

Nothing about the module changes here. This measures what was already shipped
against a base large enough to say something.

Run with::

    PYTHONPATH=src;scripts python scripts/second_round_evidence_0_25.py
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

from protein_audit.second_round import (
    MINIMUM_SUPPORTED_LOWER_BOUND,
    order_next_round,
    spearman,
)


ROOT = Path(__file__).parents[1]
PREDICTIONS = ROOT / "validation" / "major-upgrade-0.23" / "baseline" / "test-predictions.csv.gz"
OUTPUT = ROOT / "validation" / "second-round-0.25"
PLATE = 96
BUDGETS = (24, 48, 72)
RANDOM_DRAWS = 3
SEED = 20260813
# The selection score: the shipped sequence ensemble's global head, which is what
# orders the library before anything is bought.
SELECTION = "sequence_global_score"
# Everything else numeric the selection already knows. raw_dms_score is the
# outcome and label is a binarisation of it; neither is ever a feature.
FEATURES = (
    "blosum_score", "sequence_global_score", "structure_global_score",
    "sequence_endpoint_score", "structure_endpoint_score",
)


def log(message: str) -> None:
    print(message, flush=True)


def load_assays() -> dict[str, dict[str, Any]]:
    """Every held assay as a library of candidates with evidence and an outcome."""

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    endpoints: dict[str, str] = {}
    with gzip.open(PREDICTIONS, "rt", encoding="utf-8", newline="") as handle:
        for index, row in enumerate(csv.DictReader(handle)):
            outcome = str(row.get("raw_dms_score") or "").strip()
            selection = str(row.get(SELECTION) or "").strip()
            if not outcome or not selection:
                continue
            assay = str(row["assay"])
            endpoints[assay] = str(row["endpoint"])
            candidate: dict[str, Any] = {
                "sequence_id": f"{assay}:{index}",
                "outcome": float(outcome),
                "selection": float(selection),
            }
            for name in FEATURES:
                value = str(row.get(name) or "").strip()
                candidate[name] = float(value) if value else ""
            grouped[assay].append(candidate)
    return {
        assay: {"endpoint": endpoints[assay], "rows": rows}
        for assay, rows in grouped.items()
        if len(rows) >= PLATE * 2
    }


def _case(
    rows: list[dict[str, Any]], plate: list[int], measured_indices: list[int],
    truth: dict[str, float], shuffle: random.Random | None = None,
) -> dict[str, Any]:
    chosen = set(measured_indices)
    remainder = [index for index in plate if index not in chosen]
    if len(remainder) < 3:
        return {"status": "nothing_to_order"}
    measured = [rows[index] for index in measured_indices]
    outcomes = {rows[index]["sequence_id"]: truth[rows[index]["sequence_id"]]
                for index in measured_indices}
    if shuffle is not None:
        values = list(outcomes.values())
        shuffle.shuffle(values)
        outcomes = dict(zip(outcomes, values, strict=True))
    result = order_next_round(
        measured, [rows[index] for index in remainder], outcomes=outcomes,
        direction="max", endpoint_column="outcome",
    )
    entry: dict[str, Any] = {"status": result["status"], "remainder": len(remainder)}
    if result.get("validation"):
        entry["claimed"] = result["validation"]["nested_out_of_fold_spearman"]
        entry["lower_bound"] = result["validation"]["expected_spearman_at_least"]
        entry["fold_scheme"] = result["validation"]["fold_scheme"]
    if result["status"] not in {"ordered", "unvalidated"}:
        return entry
    scores = [item["score"] for item in result["ordering"]]
    actual = [truth[item["identifier"]] for item in result["ordering"]]
    entry["achieved"] = spearman(scores, actual)
    entry["calibration_gap"] = entry["achieved"] - entry["claimed"]
    entry["lower_bound_held"] = entry["achieved"] >= entry["lower_bound"]
    return entry


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    assays = load_assays()
    log(f"{len(assays)} assays, "
        f"{sum(len(a['rows']) for a in assays.values()):,} held variants")

    generator = random.Random(SEED)
    cases: list[dict[str, Any]] = []
    controls: list[str] = []
    started = time.perf_counter()
    for number, (assay, payload) in enumerate(sorted(assays.items()), start=1):
        rows = payload["rows"]
        # The plate: top 96 by the selection score, ties broken deterministically.
        order = sorted(range(len(rows)), key=lambda i: (-rows[i]["selection"], i))
        for place, index in enumerate(order, start=1):
            rows[index]["selection_order"] = float(place)
        plate = order[:PLATE]
        truth = {row["sequence_id"]: row["outcome"] for row in rows}
        for budget in BUDGETS:
            designs: list[tuple[str, list[int]]] = [("prefix", plate[:budget])]
            for draw in range(RANDOM_DRAWS):
                picker = random.Random(SEED + budget * 31 + draw)
                designs.append((f"random-{draw}", sorted(picker.sample(plate, budget))))
            for design, measured_indices in designs:
                entry = _case(rows, plate, measured_indices, truth)
                entry.update({
                    "assay": assay, "endpoint": payload["endpoint"],
                    "budget": budget, "design": design.split("-")[0],
                })
                cases.append(entry)
                control = _case(rows, plate, measured_indices, truth, shuffle=generator)
                controls.append(control["status"])
        if number % 8 == 0:
            log(f"  {number}/{len(assays)} assays "
                f"[{time.perf_counter() - started:,.0f}s]")

    offered = [c for c in cases if c["status"] in {"ordered", "unvalidated"}]
    certified = [c for c in offered if c["status"] == "ordered"]
    speculative = [c for c in offered if c["status"] == "unvalidated"]
    gaps = [c["calibration_gap"] for c in offered]
    positive = [c for c in offered if c["achieved"] > 0]

    def summarise(group: list[dict[str, Any]], label: str) -> dict[str, Any]:
        if not group:
            return {"label": label, "cases": 0}
        achieved = [c["achieved"] for c in group]
        return {
            "label": label,
            "cases": len(group),
            "positive": sum(1 for value in achieved if value > 0),
            "mean_achieved": statistics.fmean(achieved),
            "median_achieved": statistics.median(achieved),
            "median_calibration_gap": statistics.median(
                c["calibration_gap"] for c in group
            ),
            "worst_calibration_gap": min(c["calibration_gap"] for c in group),
            "lower_bound_held_on": sum(1 for c in group if c["lower_bound_held"]),
        }

    by_design = {
        design: summarise([c for c in offered if c["design"] == design], design)
        for design in ("prefix", "random")
    }
    by_endpoint = {
        endpoint: summarise(
            [c for c in offered if c["endpoint"] == endpoint], endpoint
        )
        for endpoint in sorted({c["endpoint"] for c in cases})
    }
    by_budget = {
        str(budget): summarise([c for c in offered if c["budget"] == budget], str(budget))
        for budget in BUDGETS
    }
    control_offered = sum(1 for status in controls if status in {"ordered", "unvalidated"})
    results = {
        "schema_version": "protein-audit-second-round-evidence/1.0",
        "supersedes": (
            "validation/second-round-0.24, whose base was five orderings across thirty "
            "cases with four from one landscape"
        ),
        "assays": len(assays),
        "held_variants": sum(len(a["rows"]) for a in assays.values()),
        "cases": len(cases),
        "orderings_offered": len(offered),
        "certified": len(certified),
        "unvalidated": len(speculative),
        "positive_orderings": len(positive),
        "median_calibration_gap": statistics.median(gaps) if gaps else None,
        "worst_calibration_gap": min(gaps) if gaps else None,
        "lower_bound_held_on": sum(1 for c in offered if c["lower_bound_held"]),
        "gate_lower_bound": MINIMUM_SUPPORTED_LOWER_BOUND,
        "shuffled_controls": len(controls),
        "shuffled_controls_offered_an_ordering": control_offered,
        "shuffled_abstention_rate": (
            (len(controls) - control_offered) / len(controls) if controls else None
        ),
        "by_design": by_design,
        "by_budget": by_budget,
        "by_endpoint": by_endpoint,
        "all_cases": cases,
    }
    path = OUTPUT / "second-round-evidence.json"
    path.write_text(json.dumps(results, indent=2, sort_keys=True, default=float) + "\n",
                    encoding="utf-8")

    log("")
    log(f"{len(cases)} cases across {len(assays)} assays in "
        f"{time.perf_counter() - started:,.0f}s")
    log(f"orderings offered: {len(offered)} "
        f"({len(certified)} certified, {len(speculative)} unvalidated)")
    if offered:
        log(f"positive: {len(positive)}/{len(offered)} "
            f"({len(positive) / len(offered):.0%})")
        log(f"calibration gap: median {statistics.median(gaps):+.4f}, "
            f"worst {min(gaps):+.4f}")
        log(f"lower bound held on {results['lower_bound_held_on']}/{len(offered)}")
    log(f"shuffled controls: {control_offered} of {len(controls)} produced an ordering "
        f"({results['shuffled_abstention_rate']:.1%} abstention)")
    log("")
    log(f"{'group':22s}{'cases':>7s}{'positive':>10s}{'mean':>9s}{'gap':>9s}")
    for group in (by_design, by_budget, by_endpoint):
        for entry in group.values():
            if not entry["cases"]:
                log(f"{entry['label']:22s}{0:>7d}")
                continue
            log(f"{entry['label']:22s}{entry['cases']:>7d}"
                f"{entry['positive']:>6d}/{entry['cases']:<3d}"
                f"{entry['mean_achieved']:>+9.4f}"
                f"{entry['median_calibration_gap']:>+9.4f}")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
