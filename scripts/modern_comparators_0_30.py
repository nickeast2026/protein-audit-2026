"""Does the campaign-regime finding survive a modern supervised predictor?

The manuscript reports that DDGun - untrained, 2019 - outranks this project's
supervised stability head inside sparse publication-derived campaigns. The
obvious objection is that the comparison never included a *modern* supervised
stability predictor, so the finding might say something about one supervised
model rather than about the regime.

This adds the modern comparators that could be added, on the corpus where a
leakage-clean comparison is possible, and reports what that does and does not
settle.

**Statistics are the existing ones, imported.** The campaign construction, the
metrics, the tie handling and the parent-clustered bootstrap all come from the
S669 replication and the campaign benchmark. Before any new number is accepted
the reference arms are rescored here and checked against the committed payload;
a difference means this analysis is measuring a different population and it
aborts rather than reporting.

**Scope.** S669 only. No modern comparator publishes per-variant predictions on
the FireProtDB campaigns that form the manuscript's primary scope, and running
one there would need a deep-learning stack this analysis does not install. That
is a real limit on what this can answer and it is stated in the record rather
than left for a reader to infer.

Run with::

    PYTHONPATH=src python scripts/modern_comparators_0_30.py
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
    _auc, _cluster_core, _expected_positives_at_k, _hypergeometric_tail,
    _null_precision,
)

RECORD = ROOT / "validation" / "modern-comparators-0.30"
COMPARATORS = RECORD / "modern-comparator-scores.json"
S669_SCORES = ROOT / "validation" / "s669-replication-0.28" / "s669-scores.json"
S669_RESULT = ROOT / "validation" / "s669-replication-0.28" / "s669-replication.json"

SEED = 20260908
DRAWS = 4000
TOP_FRACTION = 0.25
MINIMUM_VARIANTS = 10
STABILISING_THRESHOLD = 0.5

REFERENCE_ARMS = ("ddgun_seq", "mutation_stability", "mutation_fitness",
                  "blosum62", "hydrophobicity_shift")
MODERN_ARMS = ("prostata",)
ARMS = REFERENCE_ARMS + MODERN_ARMS
SCOPES = (("clean", ("clean",)), ("clean_and_held", ("clean", "held_only")),
          ("all", ("clean", "held_only", "trained")))
# Every arm against the two references the question is about, fixed before the
# run. The declared primary contrasts are the two modern-against-reference
# pairs; the rest are context and are reported with the same multiplicity note
# the campaign benchmark uses.
REFERENCES = ("ddgun_seq", "mutation_stability")
CONTRASTS = tuple(
    (arm, reference)
    for reference in REFERENCES
    for arm in ARMS if arm != reference
)
PRIMARY_CONTRASTS = tuple(
    f"{modern}_minus_{reference}"
    for modern in MODERN_ARMS for reference in REFERENCES
)


def log(message: str) -> None:
    print(message, flush=True)


def _derived(*key: object) -> random.Random:
    material = "|".join(str(part) for part in (SEED, *key))
    return random.Random(int(hashlib.sha256(material.encode()).hexdigest()[:16], 16))


def _score_campaign(chain: str, variants: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The S669 replication's own scoring, with the comparator arms added."""
    labels = [int(v["measured_ddg"] > STABILISING_THRESHOLD) for v in variants]
    positives = sum(labels)
    if positives == 0 or positives == len(labels):
        return None
    count = len(labels)
    depth = max(1, round(count * TOP_FRACTION))
    base_rate = positives / count

    metrics: dict[str, Any] = {}
    for arm in ARMS:
        raw = [v.get(arm) for v in variants]
        if any(value is None for value in raw):
            metrics[arm] = {key: None for key in (
                "auc", "auc_over_chance", "precision_at_top",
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
                count, positives, depth, math.ceil(hits - 1e-9)),
        }
    null = _null_precision(labels, depth, _derived("null", chain))
    metrics["random_baseline"] = {
        "auc": 0.5, "auc_over_chance": 0.0, "precision_at_top": null,
        "enrichment_over_chance": null - base_rate, "permutation_p": 1.0,
    }
    return {
        "campaign_key": chain, "accession": chain, "variant_count": count,
        "stabilizing_count": positives, "base_rate": base_rate,
        "top_depth": depth, "arms": metrics,
    }


def _clustered(scored, arm, metric, key) -> dict[str, Any]:
    by_parent: dict[str, list[float]] = defaultdict(list)
    for entry in scored:
        value = entry["arms"][arm][metric]
        if value is not None:
            by_parent[entry["accession"]].append(value)
    return _cluster_core(by_parent, _derived(*key))


def _paired(scored, arm, other, metric, key) -> dict[str, Any]:
    """Restricted to campaigns both arms scored completely."""
    by_parent: dict[str, list[float]] = defaultdict(list)
    paired = 0
    for entry in scored:
        left, right = entry["arms"][arm][metric], entry["arms"][other][metric]
        if left is not None and right is not None:
            by_parent[entry["accession"]].append(left - right)
            paired += 1
    block = _cluster_core(by_parent, _derived(*key))
    block["campaigns_paired"] = paired
    return block


def main() -> int:
    for path in (COMPARATORS, S669_SCORES, S669_RESULT):
        if not path.is_file():
            raise SystemExit(f"{path} not found")

    comparators = json.loads(COMPARATORS.read_text(encoding="utf-8"))
    ours = json.loads(S669_SCORES.read_text(encoding="utf-8"))["scores"]
    published = json.loads(S669_RESULT.read_text(encoding="utf-8"))

    variants = []
    for key, entry in ours.items():
        merged = dict(entry)
        extra = comparators["scores"].get(key)
        for arm in MODERN_ARMS:
            merged[arm] = None if extra is None else extra.get(arm)
        variants.append(merged)
    log(f"  {len(variants)} S669 variants, "
        f"{sum(1 for v in variants if v['prostata'] is not None)} carrying a "
        "modern comparator score")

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
        if len(scored) < 3:
            results[scope_name] = {"campaigns": len(scored), "insufficient": True}
            continue

        coverage = {}
        for arm in ARMS:
            complete = sum(1 for e in scored
                           if e["arms"][arm]["auc"] is not None)
            coverage[arm] = {
                "campaigns_complete": complete,
                "campaigns_in_scope": len(scored),
            }

        arms = {
            arm: {
                "auc": statistics.fmean(
                    e["arms"][arm]["auc"] for e in scored
                    if e["arms"][arm]["auc"] is not None),
                "auc_over_chance": _clustered(
                    scored, arm, "auc_over_chance", (scope_name, arm, "auc")),
                "enrichment_over_chance": _clustered(
                    scored, arm, "enrichment_over_chance",
                    (scope_name, arm, "enrichment")),
            }
            for arm in (*ARMS, "random_baseline")
            if any(e["arms"][arm]["auc"] is not None for e in scored)
        }

        contrasts = {
            f"{modern}_minus_{reference}": {
                metric: _paired(scored, modern, reference, metric,
                                (scope_name, modern, reference, metric))
                for metric in ("auc_over_chance", "enrichment_over_chance")
            }
            for modern, reference in CONTRASTS
        }

        results[scope_name] = {
            "campaigns": len(scored),
            "chains": len({e["accession"] for e in scored}),
            "variants": sum(e["variant_count"] for e in scored),
            "base_rate": statistics.fmean(e["base_rate"] for e in scored),
            "coverage": coverage,
            "arms": arms,
            "contrasts": contrasts,
            "campaign_detail": scored,
        }
        log(f"    {scope_name}: {len(scored)} campaigns, "
            f"{sum(e['variant_count'] for e in scored)} variants")

    # -- does this reproduce the published replication? ---------------------
    agreement = {"compared": 0, "worst_absolute_difference": 0.0}
    for scope_name in ("clean", "clean_and_held", "all"):
        here, there = results.get(scope_name), published["scopes"].get(scope_name)
        if not here or not there or here.get("insufficient"):
            continue
        if here["campaigns"] != there["campaigns"]:
            raise SystemExit(
                f"{scope_name}: {here['campaigns']} campaigns here against "
                f"{there['campaigns']} published; different populations")
        for arm in REFERENCE_ARMS:
            if arm not in here["arms"] or arm not in there["arms"]:
                continue
            a = here["arms"][arm]["enrichment_over_chance"]["mean"]
            b = there["arms"][arm]["enrichment_over_chance_by_structure"]["mean"]
            agreement["worst_absolute_difference"] = max(
                agreement["worst_absolute_difference"], abs(a - b))
            agreement["compared"] += 1
    agreement["reproduces"] = agreement["worst_absolute_difference"] == 0.0
    if not agreement["reproduces"]:
        raise SystemExit(
            "the reference arms do not reproduce the published S669 replication "
            f"(worst difference {agreement['worst_absolute_difference']:.2e}); "
            "this analysis would be comparing against a different population")
    log(f"  reference arms reproduce the S669 replication: worst difference "
        f"{agreement['worst_absolute_difference']:.1e} over "
        f"{agreement['compared']} statistics")

    payload = {
        "schema_version": "protein-audit-modern-comparators/1.0",
        "question": (
            "does the campaign-regime finding - DDGun outranking this project's "
            "supervised stability head - survive a modern supervised stability "
            "predictor"
        ),
        "what_this_cannot_answer": (
            "the manuscript's primary scope is 27 FireProtDB campaigns and this "
            "analysis is on S669, because no modern comparator publishes "
            "per-variant predictions on FireProtDB and none could be run here. "
            "Seven leakage-clean campaigns cannot settle a comparator-panel "
            "objection; they can only say whether the finding survives its one "
            "available modern test"
        ),
        "reproduces_the_s669_replication": agreement,
        "seed": SEED,
        "draws": DRAWS,
        "comparators_included": list(MODERN_ARMS),
        "contrasts_declared": [f"{a}_minus_{b}" for a, b in CONTRASTS],
        "primary_contrasts": list(PRIMARY_CONTRASTS),
        "multiplicity": (
            f"{len(CONTRASTS) * 2} contrasts computed per scope and all of them "
            "reported. The two declared primary ones are the modern comparator "
            "against DDGun and against this project's head; the rest are context"
        ),
        "scopes": results,
    }
    path = RECORD / "modern-comparators.json"
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n",
                    encoding="utf-8")
    log(f"wrote {path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
