"""Does one deep mutational scan carry the campaign-regime result?

The primary scope holds 27 campaigns and 1,527 variants, and **one campaign
holds 812 of those variants** - a saturation study of protein G. That is not a
campaign in the sense this project argues for. It is a scan, which is exactly the
regime the campaign construction was built to get away from, and it accounts for
more than half the variants in the scope.

The design already limits the damage: the unit of analysis is the campaign, so
the scan contributes one twenty-seventh of every mean rather than half of it.
That is an argument, not a measurement. This is the measurement.

Three populations, on the same statistics:

``all``
    every eligible campaign, as reported in the campaign benchmark.

``without_the_largest``
    the single largest campaign dropped.

``without_scans``
    every campaign of 100 variants or more dropped, so that nothing scan-shaped
    remains at any threshold.

Nothing is rescored. The campaign benchmark commits per-campaign metrics for
every arm, so a subset analysis is a re-aggregation of numbers already published
rather than a new run - which also means it needs no development asset and
cannot disagree with the benchmark through a difference in scoring.

Run with::

    PYTHONPATH=src python scripts/campaign_size_sensitivity_0_29.py
"""

from __future__ import annotations

import hashlib
import json
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from campaign_retrospective_0_27 import _bootstrap_mean, _cluster_core  # noqa: E402

CAMPAIGN = ROOT / "validation" / "campaign-retrospective-0.27" / "campaign-retrospective.json"
OUTPUT = ROOT / "validation" / "profile-baselines-0.29"

SEED = 20260906
SCAN_THRESHOLD = 100
PAIRS = (("ddgun", "mutation_stability"), ("ddgun3d", "ddgun"))
METRICS = ("enrichment_over_chance", "auc_over_chance")


def log(message: str) -> None:
    print(message, flush=True)


def _derived(*key: object) -> random.Random:
    material = "|".join(str(part) for part in (SEED, *key))
    return random.Random(int(hashlib.sha256(material.encode()).hexdigest()[:16], 16))


def _paired(detail: list[dict[str, Any]], arm: str, other: str, metric: str,
            key: tuple) -> dict[str, Any]:
    by_parent: dict[str, list[float]] = defaultdict(list)
    for entry in detail:
        left = entry["arms"].get(arm, {}).get(metric)
        right = entry["arms"].get(other, {}).get(metric)
        if left is not None and right is not None:
            by_parent[entry["accession"]].append(left - right)
    return _cluster_core(by_parent, _derived(*key))


def _single(detail: list[dict[str, Any]], arm: str, metric: str,
            key: tuple) -> dict[str, Any]:
    by_parent: dict[str, list[float]] = defaultdict(list)
    for entry in detail:
        value = entry["arms"].get(arm, {}).get(metric)
        if value is not None:
            by_parent[entry["accession"]].append(value)
    return _cluster_core(by_parent, _derived(*key))


def _paired_unclustered(detail: list[dict[str, Any]], arm: str, other: str,
                        metric: str, key: tuple) -> dict[str, Any]:
    """The same contrast, resampling campaigns rather than parents.

    Reported so that the choice of inference unit is visible rather than
    asserted. Clustering by parent is the principled choice - campaigns from one
    protein are not independent observations - but whether it changes an answer
    is a question about this data, not about the principle.
    """
    values = [
        entry["arms"][arm][metric] - entry["arms"][other][metric]
        for entry in detail
        if entry["arms"].get(arm, {}).get(metric) is not None
        and entry["arms"].get(other, {}).get(metric) is not None
    ]
    return _bootstrap_mean(values, _derived(*key))


def main() -> int:
    if not CAMPAIGN.is_file():
        raise SystemExit(f"{CAMPAIGN} not found")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    payload = json.loads(CAMPAIGN.read_text(encoding="utf-8"))

    results: dict[str, Any] = {}
    scans: dict[str, Any] = {}
    for endpoint in payload["endpoints"]:
        for scope_name, scope in payload["endpoints"][endpoint].items():
            if not scope.get("campaign_detail"):
                continue
            detail = scope["campaign_detail"]
            sizes = sorted(entry["variant_count"] for entry in detail)
            largest = max(detail, key=lambda entry: entry["variant_count"])

            populations = {
                "all": detail,
                "without_the_largest": [
                    e for e in detail
                    if e["campaign_key"] != largest["campaign_key"]
                ],
                "without_scans": [
                    e for e in detail if e["variant_count"] < SCAN_THRESHOLD
                ],
            }
            entry_result: dict[str, Any] = {
                "campaigns": len(detail),
                "variants": sum(sizes),
                "largest_campaign": {
                    "campaign_key": largest["campaign_key"],
                    "protein": largest.get("protein"),
                    "variants": largest["variant_count"],
                    "share_of_variants": largest["variant_count"] / sum(sizes),
                },
                "median_campaign_size": statistics.median(sizes),
                "campaigns_at_or_over_the_scan_threshold": sum(
                    1 for size in sizes if size >= SCAN_THRESHOLD
                ),
                "populations": {},
            }
            for name, population in populations.items():
                if len(population) < 3:
                    entry_result["populations"][name] = {
                        "campaigns": len(population), "insufficient": True
                    }
                    continue
                contrasts = {
                    f"{arm}_minus_{other}": {
                        metric: _paired(
                            population, arm, other, metric,
                            (endpoint, scope_name, name, arm, other, metric),
                        )
                        for metric in METRICS
                    }
                    for arm, other in PAIRS
                }
                arms = {
                    arm: {
                        metric: _single(
                            population, arm, metric,
                            (endpoint, scope_name, name, arm, metric),
                        )
                        for metric in METRICS
                    }
                    for arm in ("ddgun", "mutation_stability")
                }
                entry_result["populations"][name] = {
                    "campaigns": len(population),
                    "variants": sum(e["variant_count"] for e in population),
                    "parents": len({e["accession"] for e in population}),
                    "arms": arms,
                    "contrasts": contrasts,
                }
            # Does the inference unit change the answer?
            entry_result["clustering"] = {
                f"{arm}_minus_{other}": {
                    metric: {
                        "by_parent": _paired(
                            detail, arm, other, metric,
                            (endpoint, scope_name, "clustercheck", arm, other, metric),
                        ),
                        "by_campaign": _paired_unclustered(
                            detail, arm, other, metric,
                            (endpoint, scope_name, "unclustered", arm, other, metric),
                        ),
                    }
                    for metric in METRICS
                }
                for arm, other in PAIRS
            }
            results.setdefault(endpoint, {})[scope_name] = entry_result

            if largest["variant_count"] >= SCAN_THRESHOLD:
                scans[f"{endpoint}/{scope_name}"] = {
                    "campaign_key": largest["campaign_key"],
                    "protein": largest.get("protein"),
                    "variants": largest["variant_count"],
                    "base_rate": largest["base_rate"],
                    "arms": {
                        arm: largest["arms"][arm]
                        for arm in ("ddgun", "mutation_stability")
                        if arm in largest["arms"]
                    },
                }

    primary = results["delta_delta_g"]["held_min10"]
    for name, population in primary["populations"].items():
        if population.get("insufficient"):
            continue
        contrast = population["contrasts"]["ddgun_minus_mutation_stability"]
        log(f"  {name:22s} {population['campaigns']:3d} campaigns  "
            f"enrichment {contrast['enrichment_over_chance']['mean']:+.4f}  "
            f"AUC {contrast['auc_over_chance']['mean']:+.4f}")

    # Arm-level sweep: does clustering widen intervals at all in this data?
    widths: list[float] = []
    flips = 0
    total = 0
    for endpoint, scopes in payload["endpoints"].items():
        for scope in scopes.values():
            if not scope.get("campaigns"):
                continue
            for arm, values in scope["arms"].items():
                for plain, clustered in (
                    ("enrichment_over_chance", "enrichment_over_chance_by_parent"),
                    ("auc_over_chance", "auc_over_chance_by_parent"),
                ):
                    one, two = values.get(plain), values.get(clustered)
                    if not one or not two:
                        continue
                    if one.get("interval_95") is None or two.get("interval_95") is None:
                        continue
                    total += 1
                    if one["distinguishable_from_zero"] != two["distinguishable_from_zero"]:
                        flips += 1
                    span = one["interval_95"][1] - one["interval_95"][0]
                    if span > 0 and arm != "random_baseline":
                        widths.append(
                            (two["interval_95"][1] - two["interval_95"][0]) / span
                        )
    arm_level = {
        "comparisons": total,
        "width_ratios_measured_on": len(widths),
        "median_width_ratio": statistics.median(widths),
        "clustered_is_wider_in": sum(1 for w in widths if w > 1),
        "clearing_decision_differs_in": flips,
        "reading": (
            "clustering by parent is the principled choice and in this data it is "
            "close to inconsequential: the median interval is essentially the same "
            "width either way. It is quoted because campaigns from one protein are "
            "not independent observations, not because it rescues an answer"
        ),
    }
    log(f"  arm level: median clustered/unclustered width "
        f"{arm_level['median_width_ratio']:.3f}, wider in "
        f"{arm_level['clustered_is_wider_in']}/{len(widths)}, clearing differs in "
        f"{flips}/{total}")

    disagreements = [
        f"{endpoint}/{scope_name}/{contrast}/{metric}"
        for endpoint, scopes in results.items()
        for scope_name, scope in scopes.items()
        for contrast, metrics in scope.get("clustering", {}).items()
        for metric, both in metrics.items()
        if both["by_parent"].get("distinguishable_from_zero")
        != both["by_campaign"].get("distinguishable_from_zero")
    ]
    log(f"  clustering changes the clearing decision on "
        f"{len(disagreements)} headline contrasts")

    out = {
        "schema_version": "protein-audit-campaign-size-sensitivity/1.1",
        "clustering_question": (
            "clustering by parent is the principled choice because campaigns "
            "from one protein are not independent. Whether it changes an answer "
            "is a separate question, asked here rather than assumed"
        ),
        "clustering_disagreements": disagreements,
        "clustering_at_arm_level": arm_level,
        "question": (
            "the primary scope's largest campaign holds 812 of its 1,527 variants "
            "and is a saturation scan rather than a campaign. Does the "
            "campaign-regime result survive dropping it"
        ),
        "method": (
            "re-aggregation of the per-campaign metrics the campaign benchmark "
            "already commits, under the same parent-clustered bootstrap. Nothing "
            "is rescored, so this cannot disagree with the benchmark through a "
            "difference in scoring"
        ),
        "scan_threshold": SCAN_THRESHOLD,
        "the_scan_itself": scans,
        "seed": SEED,
        "endpoints": results,
    }
    path = OUTPUT / "campaign-size-sensitivity.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
