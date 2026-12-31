"""Does the campaign finding replicate on a second corpus?

Everything the campaign benchmark established came from FireProtDB's ProTherm
subset. S669 is an independent set of 669 single substitutions across 94
structures, curated by Pancotti et al. to be non-redundant with the
ProTherm-derived training sets. This asks the one question that matters:
**does DDGun still beat this package outside the corpus the finding came from?**

The statistics are the campaign benchmark's own, imported rather than
reimplemented, so a difference in result cannot be a difference in method. Only
two things change.

**Campaigns are per structure**, not per ``(parent, publication)``: S669 carries
no citation column, so a chain's variants stand in for a study's. That is a
coarser grouping and it is the one the corpus supports.

**Leakage is by exclusion, not by split.** This package's heads trained on the
full ProTherm export, and 24 of the 94 S669 structures share a PDB entry with a
FireProtDB parent. Scopes named ``clean`` drop every structure belonging to a
parent in this package's train or valid split. DDGun is untrained and has no
such exposure, so a ``clean`` scope is fair to this package and neutral to
DDGun - the conservative direction.

Run with::

    PYTHONPATH=src python scripts/replicate_s669_0_28.py
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from campaign_retrospective_0_27 import (  # noqa: E402
    _auc, _cluster_bootstrap_paired, _cluster_core, _expected_positives_at_k,
    _hypergeometric_tail, _null_precision,
)

RECORD = ROOT / "validation" / "s669-replication-0.28"
SCORES = RECORD / "s669-scores.json"
OUTPUT = RECORD / "s669-replication.json"

SEED = 20260903
DRAWS = 4000
TOP_FRACTION = 0.25
MINIMUM_VARIANTS = 10
# The FireProtDB benchmark calls a change stabilising beyond 0.5 kcal/mol. S669
# uses the opposite sign, so the same magnitude points the other way.
STABILISING_THRESHOLD = 0.5
ARMS = (
    "ddgun_seq", "mutation_stability", "mutation_fitness", "blosum62",
    "hydrophobicity_shift", "random_baseline",
)
SCOPES = (("clean", ("clean",)), ("clean_and_held", ("clean", "held_only")),
          ("all", ("clean", "held_only", "trained")))


def log(message: str) -> None:
    print(message, flush=True)


def _derived(*key: object) -> random.Random:
    material = "|".join(str(part) for part in (SEED, *key))
    return random.Random(int(hashlib.sha256(material.encode()).hexdigest()[:16], 16))


def _score_campaign(chain: str, variants: list[dict[str, Any]]) -> dict[str, Any] | None:
    labels = [int(v["measured_ddg"] > STABILISING_THRESHOLD) for v in variants]
    positives = sum(labels)
    if positives == 0 or positives == len(labels):
        return None
    count = len(labels)
    depth = max(1, round(count * TOP_FRACTION))
    base_rate = positives / count
    metrics: dict[str, Any] = {}
    for arm in ARMS:
        if arm == "random_baseline":
            # Averaged over many orderings, not one draw. A single hash-based
            # ordering is one realisation of the null, and on seven campaigns it
            # wanders far enough to look like a finding - it read -0.10 before
            # this was fixed, which would have discredited the self-check that
            # licenses every other number here.
            null = _null_precision(labels, depth, _derived("null", chain))
            metrics[arm] = {
                "auc": 0.5, "auc_over_chance": 0.0,
                "precision_at_top": null,
                "enrichment_over_chance": null - base_rate,
                "permutation_p": 1.0,
            }
            continue
        raw = [v.get(arm) for v in variants]
        if any(value is None for value in raw):
            metrics[arm] = {k: None for k in
                            ("auc", "auc_over_chance", "precision_at_top",
                             "enrichment_over_chance", "permutation_p")}
            continue
        values = [float(value) for value in raw]
        hits = _expected_positives_at_k(values, labels, depth)
        precision = hits / depth
        area = _auc(values, labels)
        metrics[arm] = {
            "auc": area,
            "auc_over_chance": None if area is None else area - 0.5,
            "precision_at_top": precision,
            "enrichment_over_chance": precision - base_rate,
            "permutation_p": _hypergeometric_tail(
                count, positives, depth, math.ceil(hits - 1e-9)
            ),
        }
    return {
        "campaign_key": chain, "accession": chain, "variant_count": count,
        "stabilizing_count": positives, "base_rate": base_rate,
        "top_depth": depth, "arms": metrics,
    }


def _summary(scored: list[dict[str, Any]], arm: str, metric: str) -> dict[str, Any]:
    values = [
        s["arms"][arm][metric] for s in scored if s["arms"][arm][metric] is not None
    ]
    if not values:
        return {"campaigns": 0, "mean": None, "median": None}
    return {
        "campaigns": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
    }


def _clustered(scored, arm, metric, generator):
    by_parent: dict[str, list[float]] = defaultdict(list)
    for entry in scored:
        value = entry["arms"][arm][metric]
        if value is not None:
            by_parent[entry["accession"]].append(value)
    return _cluster_core(by_parent, generator)


def main() -> int:
    if not SCORES.is_file():
        raise SystemExit(
            f"{SCORES} not found; run scripts/build_s669_scores_0_28.py"
        )
    payload = json.loads(SCORES.read_text(encoding="utf-8"))
    variants = list(payload["scores"].values())
    log(f"  {len(variants)} scored S669 variants")

    results: dict[str, Any] = {}
    for scope_name, statuses in SCOPES:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for variant in variants:
            if variant["leakage"] in statuses:
                grouped[variant["chain"]].append(variant)
        scored = [
            entry for entry in (
                _score_campaign(chain, group)
                for chain, group in sorted(grouped.items())
                if len(group) >= MINIMUM_VARIANTS
            ) if entry
        ]
        if not scored:
            results[scope_name] = {"campaigns": 0}
            continue

        entry: dict[str, Any] = {
            "campaigns": len(scored),
            "structures": len({s["accession"] for s in scored}),
            "variants": sum(s["variant_count"] for s in scored),
            "median_campaign_size": statistics.median(
                s["variant_count"] for s in scored
            ),
            "base_rate": {
                "mean": statistics.fmean(s["base_rate"] for s in scored),
                "median": statistics.median(s["base_rate"] for s in scored),
            },
            "leakage_safe_for_this_package": scope_name == "clean",
            "arms": {},
        }
        for arm in ARMS:
            entry["arms"][arm] = {
                "auc": _summary(scored, arm, "auc"),
                "precision_at_top": _summary(scored, arm, "precision_at_top"),
                "enrichment_over_chance": _summary(
                    scored, arm, "enrichment_over_chance"
                ),
                "enrichment_over_chance_by_structure": _clustered(
                    scored, arm, "enrichment_over_chance",
                    _derived("cluster", scope_name, arm, "enrichment"),
                ),
                "auc_over_chance_by_structure": _clustered(
                    scored, arm, "auc_over_chance",
                    _derived("cluster", scope_name, arm, "auc"),
                ),
                "campaigns_beating_chance_p05": sum(
                    1 for s in scored
                    if s["arms"][arm]["permutation_p"] is not None
                    and s["arms"][arm]["permutation_p"] < 0.05
                ),
            }
        entry["ddgun_versus_package"] = {
            metric: _cluster_bootstrap_paired(
                scored, "ddgun_seq", "mutation_stability", metric,
                _derived("ddgun", scope_name, metric),
            )
            for metric in ("enrichment_over_chance", "auc_over_chance")
        }
        results[scope_name] = entry

        log("")
        log(f"  -- {scope_name}: {entry['campaigns']} campaigns, "
            f"{entry['variants']} variants, base rate "
            f"{entry['base_rate']['mean']:.3f}"
            f"{'' if entry['leakage_safe_for_this_package'] else '  (includes proteins this package trained on)'}")
        log(f"     {'arm':22s} {'AUC':>7s} {'enrich':>8s} "
            f"{'by structure (clustered)':>28s}  beats chance")
        for arm in ARMS:
            values = entry["arms"][arm]
            clustered = values["enrichment_over_chance_by_structure"]
            if values["auc"]["mean"] is None or clustered.get("mean") is None:
                log(f"     {arm:22s} not scored on this scope")
                continue
            text = (f"[{clustered['interval_95'][0]:+.4f}, "
                    f"{clustered['interval_95'][1]:+.4f}]"
                    f"{'*' if clustered['distinguishable_from_zero'] else ' '}")
            log(f"     {arm:22s} {values['auc']['mean']:7.4f} "
                f"{clustered['mean']:+8.4f} {text:>28s}  "
                f"{values['campaigns_beating_chance_p05']:>3d}/{entry['campaigns']}")
        for metric, decision in entry["ddgun_versus_package"].items():
            if decision.get("mean") is None:
                continue
            verdict = "clear" if decision["distinguishable_from_zero"] else "spans zero"
            log(f"     ddgun - mutation_stability, {metric}: {decision['mean']:+.4f} "
                f"[{decision['interval_95'][0]:+.4f}, "
                f"{decision['interval_95'][1]:+.4f}] {verdict}")

    output = {
        "schema_version": "protein-audit-s669-replication/1.0",
        "question": (
            "does the campaign-regime finding - DDGun beats this package - "
            "replicate on a corpus other than the one it came from"
        ),
        "corpus": payload["source"],
        "differences_from_the_fireprotdb_benchmark": {
            "campaign_unit": (
                "one structure, not one (parent, publication); S669 carries no "
                "citation column"
            ),
            "leakage_control": (
                "exclusion of structures belonging to a FireProtDB parent in this "
                "package's train or valid split, rather than a reproduced split"
            ),
            "label": (
                f"stabilising is measured DDG above +{STABILISING_THRESHOLD}, the "
                "same magnitude as the FireProtDB benchmark under the opposite "
                "sign convention"
            ),
            "statistics": "imported from the FireProtDB benchmark, not reimplemented",
        },
        "leakage": payload["leakage"],
        "sign_check": payload["sign_check"],
        "minimum_variants_per_campaign": MINIMUM_VARIANTS,
        "top_fraction": TOP_FRACTION,
        "seed": SEED,
        "scopes": results,
    }
    OUTPUT.write_text(
        json.dumps(output, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    log("")
    log(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
