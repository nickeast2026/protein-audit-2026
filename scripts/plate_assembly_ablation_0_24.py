"""Does the plate-assembly machinery earn its place?

Everything measured in 0.24 so far concerns *ranking* -- the score that orders
candidates. The product is a *plate*: an allocation of 96 wells across
exploitation, family diversity and coverage-learning roles, with a diversity
gate and a family cap. That machinery is the core idea, and it has never been
measured against the alternative of simply taking the top 96.

It is not supposed to be free. Reserving wells for coverage deliberately trades
plate mean for information about parts of the library the ranking is unsure of.
The question is what the trade actually costs and what it actually buys, with
intervals rather than assertions.

Enrichment is reported with bootstrap intervals, as elsewhere in 0.24, and
alongside it the coverage each policy achieves: distinct mutated positions,
distinct substitutions, strata represented, and how concentrated the plate is.

Run with::

    PYTHONPATH=src python scripts/plate_assembly_ablation_0_24.py
"""

from __future__ import annotations

import gzip
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from protein_audit.plate_evaluation import mutation_jaccard, select_ranked_portfolio
from protein_audit.plate_policy import evaluate_plate, quantile_threshold, rank_profile_order

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_plate_policies_0_24 as harness  # noqa: E402


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "plate-assembly-0.24"
PLATE = 96
BOOTSTRAP = 2000
SEED = 2024


def log(message: str) -> None:
    print(message, flush=True)


# name -> (exploitation, family, coverage, diversity gate, family cap)
LAYOUTS: dict[str, tuple[int, int, int, float | None, int | None]] = {
    "top96_no_assembly": (96, 0, 0, None, None),
    "portfolio_48_24_24": (48, 24, 24, 0.90, None),
    "portfolio_48_24_24_no_diversity": (48, 24, 24, None, None),
    "portfolio_48_24_24_family_cap_6": (48, 24, 24, 0.90, 6),
    "portfolio_77_0_19_adaptive": (77, 0, 19, 0.90, None),
    "portfolio_72_24_0_no_coverage": (72, 24, 0, 0.90, None),
    "coverage_heavy_48_0_48": (48, 0, 48, 0.90, None),
}


def _coverage(candidates: list[Any], indices: list[int]) -> dict[str, Any]:
    """What the plate learns about, independent of what it scores."""

    positions: set[int] = set()
    tokens: set[tuple[int, str]] = set()
    for index in indices:
        for token in candidates[index].mutations:
            tokens.add(token)
            positions.add(token[0])
    strata = Counter(candidates[index].stratum for index in indices)
    similarities = [
        mutation_jaccard(candidates[left].mutations, candidates[right].mutations)
        for offset, left in enumerate(indices)
        for right in indices[offset + 1:]
    ]
    return {
        "distinct_mutated_positions": len(positions),
        "distinct_substitutions": len(tokens),
        "strata_represented": len(strata),
        "largest_stratum_share": max(strata.values()) / len(indices) if indices else 0.0,
        "median_pairwise_similarity": statistics.median(similarities) if similarities else None,
        "maximum_pairwise_similarity": max(similarities) if similarities else None,
    }


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "schema_version": "protein-audit-plate-assembly/1.0",
        "plate_size": PLATE,
        "datasets": [],
    }
    started = time.perf_counter()
    for name, filename, endpoint in harness.DATASETS:
        candidates, consensus = harness.build_candidates(name, filename)
        targets = [item.target for item in candidates]
        threshold = quantile_threshold(targets, 0.90)
        order = rank_profile_order(
            harness._rank_profile_rows(candidates),
            profile="first-plate", first_plate_goal="balanced",
        )
        scores = harness._rank_profile_scores(candidates, order)
        entry: dict[str, Any] = {
            "dataset": name, "endpoint": endpoint,
            "candidates": len(candidates),
            "population_mean": statistics.fmean(targets),
            "layouts": {},
        }
        log(f"== {name} ({len(candidates):,} candidates)")
        for layout, (exploit, family, coverage, diversity, cap) in LAYOUTS.items():
            if layout == "top96_no_assembly":
                chosen = order[:PLATE]
                roles = {"top-ranked": len(chosen)}
            else:
                selected = select_ranked_portfolio(
                    order,
                    plate_size=PLATE,
                    exploitation_slots=exploit,
                    family_slots=family,
                    coverage_slots=coverage,
                    family_ids=["single-construct-family"] * len(candidates),
                    coverage_strata=[item.stratum for item in candidates],
                    similarity=lambda l, r: mutation_jaccard(
                        candidates[l].mutations, candidates[r].mutations
                    ),
                    diversity_threshold=diversity,
                    family_cap=cap,
                )
                chosen = [item.index for item in selected]
                roles = dict(sorted(Counter(item.role for item in selected).items()))
            metrics = evaluate_plate(
                targets, chosen, policy=layout, scores=scores,
                hit_threshold=threshold, seed=SEED, rounds=BOOTSTRAP,
            )
            payload = metrics.to_dict()
            payload["plate_roles"] = roles
            payload["coverage"] = _coverage(candidates, chosen)
            payload["filled"] = len(chosen)
            entry["layouts"][layout] = payload
            log(
                f"   {layout:34s} mean {metrics.plate_mean.point:>8.4g}"
                f"  [{metrics.plate_mean.low:.4g}, {metrics.plate_mean.high:.4g}]"
                f"  hit {metrics.hit_rate.point:>5.1%}"
                f"  positions {payload['coverage']['distinct_mutated_positions']:>4d}"
                f"  filled {len(chosen)}"
            )
        results["datasets"].append(entry)
    results["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    (OUTPUT / "plate-assembly.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    lines = [
        "# Plate assembly ablation (0.24)",
        "",
        "The ranking decides an order. The plate decides which 96 of that order are",
        "bought, and reserves wells for family diversity and coverage learning at a",
        "deliberate cost to the plate mean. This measures that trade.",
        "",
        "`top96_no_assembly` is the whole assembly stage removed: the top 96 of the same",
        "ranking, no roles, no diversity gate, no cap.",
        "",
        "## Plate mean, with 95% bootstrap intervals",
        "",
        "| Layout | " + " | ".join(d["dataset"] for d in results["datasets"]) + " |",
        "| --- | " + " | ".join("---:" for _ in results["datasets"]) + " |",
    ]
    for layout in LAYOUTS:
        cells = []
        for dataset in results["datasets"]:
            block = dataset["layouts"][layout]["plate_mean"]
            cells.append(f"{block['point']:.4g}")
        lines.append(f"| `{layout}` | " + " | ".join(cells) + " |")
    lines += [
        "| *population mean* | "
        + " | ".join(f"*{d['population_mean']:.4g}*" for d in results["datasets"]) + " |",
        "",
        "## What the reserved wells buy: distinct mutated positions covered",
        "",
        "| Layout | " + " | ".join(d["dataset"] for d in results["datasets"]) + " |",
        "| --- | " + " | ".join("---:" for _ in results["datasets"]) + " |",
    ]
    for layout in LAYOUTS:
        cells = [
            str(d["layouts"][layout]["coverage"]["distinct_mutated_positions"])
            for d in results["datasets"]
        ]
        lines.append(f"| `{layout}` | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Cost of assembly against the plain top 96",
        "",
        "| Layout | Mean plate-mean change | Mean extra positions covered |",
        "| --- | ---: | ---: |",
    ]
    for layout in LAYOUTS:
        if layout == "top96_no_assembly":
            continue
        deltas, extra = [], []
        for dataset in results["datasets"]:
            base = dataset["layouts"]["top96_no_assembly"]
            here = dataset["layouts"][layout]
            deltas.append(here["plate_mean"]["point"] - base["plate_mean"]["point"])
            extra.append(
                here["coverage"]["distinct_mutated_positions"]
                - base["coverage"]["distinct_mutated_positions"]
            )
        lines.append(
            f"| `{layout}` | {statistics.fmean(deltas):+.4g} | {statistics.fmean(extra):+.1f} |"
        )
    lines += [
        "",
        "## Limits",
        "",
        "- Five fixed-construct landscapes with one inferred family each, so the",
        "  family-diversity role and the family cap have little to act on here. Their",
        "  value has to be measured on a multi-family library, not this one.",
        "- Ranked against a computed consensus with no structures or evolutionary",
        "  profiles. See validation/enrichment-reconciliation-0.24 for what that costs.",
        "",
    ]
    (OUTPUT / "PLATE_ASSEMBLY.md").write_text("\n".join(lines), encoding="utf-8")
    log("")
    log(f"wrote {OUTPUT / 'PLATE_ASSEMBLY.md'} in {results['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
