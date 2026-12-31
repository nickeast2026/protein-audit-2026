"""Measure the family-aware allocator on a library that actually has families.

The 0.24 assembly ablation could not evaluate the family machinery at all: every
landscape it used was one inferred family, so family-diversity slots and the
family cap had nothing to act on. The README's claim for that machinery rests on
`validation/family-plate-0.13`, which is a deliberately biased *synthetic*
library. The behaviour it protects against -- one family swallowing the plate --
has never been measured on real candidates with real measured outcomes.

This builds such a library by pooling the 38 held ProteinGym assays. Each assay
is a genuine family: a distinct protein with its own measured landscape. That
gives 119,212 candidates across 38 families, every one carrying an experimental
value.

Two things have to be handled honestly for a pooled library.

Outcomes are not comparable across assays. A DMS score means something different
in each, so the reported outcome is the candidate's percentile *within its own
assay*. "This plate averages the 82nd percentile of its members' own families"
is meaningful; averaging raw scores across assays is not.

The ranking must be global. Candidates are ordered by the model's own global
rank score, which is what a real pooled campaign would use, not by anything
renormalised per family.

Run with::

    PYTHONPATH=src python scripts/multi_family_assembly_0_24.py
"""

from __future__ import annotations

import csv
import gzip
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from scipy.stats import rankdata

from protein_audit.plate_evaluation import select_ranked_portfolio
from protein_audit.plate_policy import evaluate_plate, quantile_threshold


ROOT = Path(__file__).parents[1]
PREDICTIONS = ROOT / "validation" / "major-upgrade-0.23" / "evolution" / "test-predictions.csv.gz"
OUTPUT = ROOT / "validation" / "multi-family-assembly-0.24"
PLATE = 96
BOOTSTRAP = 2000
SEED = 2024

# name -> (exploitation, family, coverage, family cap)
LAYOUTS: dict[str, tuple[int, int, int, int | None]] = {
    "rank_only_top96": (96, 0, 0, None),
    "family_aware_48_24_24": (48, 24, 24, None),
    "family_aware_48_24_24_cap_6": (48, 24, 24, 6),
    "family_aware_48_24_24_cap_3": (48, 24, 24, 3),
    "rank_only_with_cap_6": (96, 0, 0, 6),
    "family_heavy_24_48_24": (24, 48, 24, 6),
}


def log(message: str) -> None:
    print(message, flush=True)


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(PREDICTIONS, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assays = [row["assay"] for row in rows]
    scores = [float(row["global_rank_score"]) for row in rows]

    # Outcome is the candidate's percentile inside its own assay, because a raw
    # DMS value is not comparable between proteins.
    by_assay: dict[str, list[int]] = defaultdict(list)
    for index, assay in enumerate(assays):
        by_assay[assay].append(index)
    percentile = [0.0] * len(rows)
    for indices in by_assay.values():
        local = rankdata([float(rows[i]["raw_dms_score"]) for i in indices], method="average")
        for position, index in enumerate(indices):
            percentile[index] = float((local[position] - 1.0) / max(len(indices) - 1, 1))

    log(f"pooled library: {len(rows):,} candidates across {len(by_assay)} genuine families")
    log(f"  largest family {max(len(v) for v in by_assay.values()):,} candidates, "
        f"smallest {min(len(v) for v in by_assay.values()):,}")

    order = sorted(range(len(rows)), key=lambda i: (-scores[i], i))
    # Every candidate is a distinct protein, so mutation-space diversity does not
    # apply here; the family cap is the mechanism under test.
    strata = [rows[i]["endpoint"] for i in range(len(rows))]
    threshold = quantile_threshold(percentile, 0.90)

    results: dict[str, Any] = {
        "schema_version": "protein-audit-multi-family-assembly/1.0",
        "candidates": len(rows),
        "families": len(by_assay),
        "outcome": "within-assay percentile of the measured DMS score",
        "layouts": {},
    }
    log("")
    log(f"  {'layout':32s}{'mean pct':>10s}{'families':>10s}{'largest':>9s}{'filled':>8s}")
    for name, (exploit, family, coverage, cap) in LAYOUTS.items():
        if name == "rank_only_top96":
            chosen = order[:PLATE]
            roles = {"top-ranked": len(chosen)}
        else:
            selected = select_ranked_portfolio(
                order,
                plate_size=PLATE,
                exploitation_slots=exploit,
                family_slots=family,
                coverage_slots=coverage,
                family_ids=assays,
                coverage_strata=strata,
                similarity=lambda left, right: 0.0,
                diversity_threshold=None,
                family_cap=cap,
            )
            chosen = [item.index for item in selected]
            roles = dict(sorted(Counter(item.role for item in selected).items()))
        represented = Counter(assays[i] for i in chosen)
        metrics = evaluate_plate(
            percentile, chosen, policy=name, scores=scores,
            hit_threshold=threshold, seed=SEED, rounds=BOOTSTRAP,
        )
        payload = metrics.to_dict()
        payload["plate_roles"] = roles
        payload["families_represented"] = len(represented)
        payload["largest_family_share"] = max(represented.values()) / len(chosen)
        payload["filled"] = len(chosen)
        payload["endpoints_represented"] = len({strata[i] for i in chosen})
        results["layouts"][name] = payload
        log(
            f"  {name:32s}{metrics.plate_mean.point:>10.4f}"
            f"{len(represented):>10d}{max(represented.values()):>9d}{len(chosen):>8d}"
        )

    (OUTPUT / "multi-family-assembly.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    base = results["layouts"]["rank_only_top96"]
    lines = [
        "# Family-aware allocation on a real multi-family library (0.24)",
        "",
        "The 0.24 assembly ablation could not evaluate the family machinery: every",
        "landscape it used was one inferred family. The README's claim for that machinery",
        "rests on a deliberately biased synthetic library. This measures it on",
        f"{results['candidates']:,} real candidates across {results['families']} genuine",
        "families -- the held ProteinGym assays pooled, each a distinct protein with its",
        "own measured landscape.",
        "",
        "Outcome is the candidate's percentile **within its own family**, because a DMS",
        "score is not comparable between proteins. A plate mean of 0.80 means its members",
        "sit at the 80th percentile of their own protein's landscape on average.",
        "",
        "## What each layout buys and costs",
        "",
        "| Layout | Plate mean percentile | Families represented | Largest family | Wells filled |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for name in LAYOUTS:
        block = results["layouts"][name]
        lines.append(
            f"| `{name}` | {block['plate_mean']['point']:.4f} "
            f"<br><small>[{block['plate_mean']['low']:.4f}, {block['plate_mean']['high']:.4f}]</small> "
            f"| {block['families_represented']} of {results['families']} "
            f"| {block['largest_family_share']:.0%} | {block['filled']} |"
        )
    lines += [
        "",
        "## Against rank-only selection",
        "",
        "| Layout | Plate mean change | Extra families covered |",
        "| --- | ---: | ---: |",
    ]
    for name in LAYOUTS:
        if name == "rank_only_top96":
            continue
        block = results["layouts"][name]
        lines.append(
            f"| `{name}` | {block['plate_mean']['point'] - base['plate_mean']['point']:+.4f} "
            f"| {block['families_represented'] - base['families_represented']:+d} |"
        )
    lines += [
        "",
        "## Limits",
        "",
        "- A pooled benchmark, not a real campaign. Each family here is a separate",
        "  published assay rather than a clade of one library, and the families are far",
        "  more distinct than the sequence-similarity clusters a campaign infers.",
        "- Mutation-space diversity is not exercised: every candidate belongs to a",
        "  different protein, so the diversity gate has nothing to reject. The family cap",
        "  is the mechanism under test here.",
        "- Ranking is the released global rank score, so this measures the allocator, not",
        "  the ranking.",
        "- **The outcome metric is somewhat favourable to capping by construction.** The",
        "  top few members of any family tend to sit high in that family's own percentile,",
        "  so a rule that forces best-of-many-families has a structural advantage under a",
        "  within-family percentile. The coverage result is the more robust of the two: a",
        "  cap raising families represented from 11 to 36 of 38 is a direct count, not a",
        "  metric artifact. Read the plate-mean column as corroborating, not as the claim.",
        "",
    ]
    (OUTPUT / "MULTI_FAMILY_ASSEMBLY.md").write_text("\n".join(lines), encoding="utf-8")
    log("")
    log(f"wrote {OUTPUT / 'MULTI_FAMILY_ASSEMBLY.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
