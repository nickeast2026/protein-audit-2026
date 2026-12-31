"""The pre-registered blend decision: does DDGun belong in the ranking?

Read `validation/blend-preregistration-0.28/PREREGISTRATION.md` first. It fixes
the arms, the blend definition, the primary metric, the primary scope and the
decision rule, and it was committed before this script produced anything.

Three candidates, defined there and implemented here without deviation:

* **A** — the package's blended `stabilizing_score_0_to_1`
* **B** — DDGun-seq
* **C** — an equal-weight average of the two as tie-aware normalised ranks
  within each campaign

The decision turns on one comparison of the twelve computed: **C − B, on
top-quartile enrichment over chance, on FireProtDB held delta-delta-G campaigns
with at least ten variants**, parent-clustered. The other eleven are reported so
the pattern is visible, which is how the earlier blend question was reported and
how it avoided being read off a single interval.

Run with::

    PYTHONPATH=src python scripts/blend_decision_0_28.py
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
    _auc, _cluster_bootstrap_paired, _expected_positives_at_k,
    _hypergeometric_tail, _tied_ranks,
)

CAMPAIGN = ROOT / "validation" / "campaign-retrospective-0.27"
S669 = ROOT / "validation" / "s669-replication-0.28"
OUTPUT = ROOT / "validation" / "blend-preregistration-0.28"
PAYLOAD = OUTPUT / "blend-decision.json"

SEED = 20260904
TOP_FRACTION = 0.25
STABILISING_KCAL = 0.5

# The one comparison the pre-registration says decides anything.
DECIDING = ("fireprotdb_held_min10", "enrichment_over_chance", "blend_minus_ddgun")
CANDIDATES = {"package": "A", "ddgun": "B", "blend": "C"}


def log(message: str) -> None:
    print(message, flush=True)


def _derived(*key: object) -> random.Random:
    material = "|".join(str(part) for part in (SEED, *key))
    return random.Random(int(hashlib.sha256(material.encode()).hexdigest()[:16], 16))


def _normalised(values: list[float]) -> list[float]:
    """Tie-aware ranks scaled to [0, 1], the blend's own definition."""
    ranks = _tied_ranks(values)
    span = max(len(values) - 1, 1)
    return [(rank - 1.0) / span for rank in ranks]


def _campaign(key: str, labels: list[int], package: list[float],
              ddgun: list[float]) -> dict[str, Any] | None:
    positives = sum(labels)
    if positives == 0 or positives == len(labels):
        return None
    count = len(labels)
    depth = max(1, round(count * TOP_FRACTION))
    base_rate = positives / count
    blend = [
        (a + b) / 2.0
        for a, b in zip(_normalised(package), _normalised(ddgun), strict=True)
    ]
    metrics: dict[str, Any] = {}
    for name, values in (("package", package), ("ddgun", ddgun), ("blend", blend)):
        hits = _expected_positives_at_k(values, labels, depth)
        area = _auc(values, labels)
        metrics[name] = {
            "auc": area,
            "auc_over_chance": None if area is None else area - 0.5,
            "precision_at_top": hits / depth,
            "enrichment_over_chance": hits / depth - base_rate,
            "permutation_p": _hypergeometric_tail(
                count, positives, depth, math.ceil(hits - 1e-9)
            ),
        }
    return {
        "campaign_key": key, "accession": key.split("|")[0],
        "variant_count": count, "base_rate": base_rate, "arms": metrics,
    }


def _fireprotdb_campaigns(scope: str) -> list[dict[str, Any]]:
    """Held delta-delta-G campaigns, rebuilt with both scores attached."""
    import campaign_retrospective_0_27 as benchmark

    ddgun = json.loads(
        (CAMPAIGN / "ddgun-scores.json").read_text(encoding="utf-8")
    )["scores"]
    rows = benchmark._load_rows()
    splits = benchmark._family_splits(rows)
    minimum = 20 if scope.endswith("min20") else 10
    scored: list[dict[str, Any]] = []
    for campaign in benchmark._campaigns(rows, splits, "delta_delta_g"):
        if not benchmark._eligible(campaign, "held", minimum):
            continue
        labels, package, values = [], [], []
        complete = True
        for variant in campaign["variants"]:
            entry = ddgun.get(f"{variant['accession']}|{variant['mutation']}")
            result = benchmark.predict_mutation_stability(
                variant["parent"], variant["candidate"]
            )
            score = result.get("stabilizing_score_0_to_1")
            if entry is None or score is None:
                complete = False
                break
            labels.append(variant["label"])
            package.append(float(score))
            values.append(float(entry["ddgun_seq"]))
        if not complete:
            continue
        entry = _campaign(campaign["campaign_key"], labels, package, values)
        if entry:
            scored.append(entry)
    return scored


def _s669_campaigns() -> list[dict[str, Any]]:
    path = S669 / "s669-scores.json"
    if not path.is_file():
        return []
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for variant in json.loads(path.read_text(encoding="utf-8"))["scores"].values():
        if variant["leakage"] == "clean":
            grouped[variant["chain"]].append(variant)
    scored: list[dict[str, Any]] = []
    for chain, group in sorted(grouped.items()):
        if len(group) < 10 or any(
            v.get("mutation_stability") is None for v in group
        ):
            continue
        # S669 runs positive-is-stabilising, the opposite of the FireProtDB
        # column, so the label points the other way for the same magnitude.
        labels = [int(v["measured_ddg"] > STABILISING_KCAL) for v in group]
        entry = _campaign(
            chain, labels,
            [float(v["mutation_stability"]) for v in group],
            [float(v["ddgun_seq"]) for v in group],
        )
        if entry:
            scored.append(entry)
    return scored


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    scopes = {
        "fireprotdb_held_min10": _fireprotdb_campaigns("held_min10"),
        "fireprotdb_held_min20": _fireprotdb_campaigns("held_min20"),
        "s669_clean": _s669_campaigns(),
    }

    results: dict[str, Any] = {}
    for scope, scored in scopes.items():
        if not scored:
            results[scope] = {"campaigns": 0}
            continue
        entry: dict[str, Any] = {
            "campaigns": len(scored),
            "parents": len({s["accession"] for s in scored}),
            "variants": sum(s["variant_count"] for s in scored),
            "base_rate": statistics.fmean(s["base_rate"] for s in scored),
            "arms": {}, "contrasts": {},
        }
        for name in CANDIDATES:
            entry["arms"][name] = {
                metric: statistics.fmean(
                    s["arms"][name][metric] for s in scored
                    if s["arms"][name][metric] is not None
                )
                for metric in ("auc", "enrichment_over_chance")
            }
        for label, left, right in (
            ("blend_minus_ddgun", "blend", "ddgun"),
            ("blend_minus_package", "blend", "package"),
        ):
            entry["contrasts"][label] = {
                metric: _cluster_bootstrap_paired(
                    scored, left, right, metric, _derived(scope, label, metric)
                )
                for metric in ("enrichment_over_chance", "auc_over_chance")
            }
        results[scope] = entry

        log("")
        log(f"  -- {scope}: {entry['campaigns']} campaigns, "
            f"{entry['parents']} parents, base rate {entry['base_rate']:.3f}")
        for name, letter in CANDIDATES.items():
            arm = entry["arms"][name]
            log(f"     {letter}  {name:10s} AUC {arm['auc']:.4f}  "
                f"enrichment {arm['enrichment_over_chance']:+.4f}")
        for label, contrast in entry["contrasts"].items():
            for metric, decision in contrast.items():
                if decision.get("mean") is None:
                    continue
                verdict = (
                    "clear" if decision["distinguishable_from_zero"] else "spans zero"
                )
                mark = " <-- DECIDES" if (scope, metric, label) == DECIDING else ""
                log(f"     {label} {metric}: {decision['mean']:+.4f} "
                    f"[{decision['interval_95'][0]:+.4f}, "
                    f"{decision['interval_95'][1]:+.4f}] {verdict}{mark}")

    # --- the pre-registered rule, applied mechanically ----------------------
    scope, metric, label = DECIDING
    primary = results.get(scope, {}).get("contrasts", {}).get(label, {}).get(metric)
    replication = (
        results.get("s669_clean", {}).get("contrasts", {}).get(label, {}).get(metric)
    )
    rule_one = bool(
        primary and primary.get("mean") is not None
        and primary["distinguishable_from_zero"] and primary["mean"] > 0
    )
    rule_two = bool(
        replication and replication.get("mean") is not None
        and replication["mean"] > 0
    )
    ship = rule_one and rule_two

    payload = {
        "schema_version": "protein-audit-blend-decision/1.0",
        "preregistration": "validation/blend-preregistration-0.28/PREREGISTRATION.md",
        "candidates": {
            "A_package": "stabilizing_score_0_to_1",
            "B_ddgun": "DDGun-seq",
            "C_blend": "equal-weight mean of tie-aware normalised ranks, per campaign",
        },
        "deciding_comparison": {
            "scope": scope, "metric": metric, "contrast": label,
            "result": primary,
        },
        "replication_check": {"scope": "s669_clean", "result": replication},
        "rule": {
            "one_primary_interval_clear_and_positive": rule_one,
            "two_replication_positive_in_sign": rule_two,
            "ship_the_blend": ship,
        },
        "decision": (
            "carry the blend: both pre-registered conditions hold"
            if ship else
            "do not change the ranking: the pre-registered conditions are not met"
        ),
        "comparisons_computed": sum(
            len(entry.get("contrasts", {})) * 2 for entry in results.values()
        ),
        "seed": SEED,
        "scopes": results,
    }
    PAYLOAD.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    log("")
    log(f"  rule 1 (primary interval clear and positive): {rule_one}")
    log(f"  rule 2 (replication positive in sign):        {rule_two}")
    log(f"  DECISION: {payload['decision']}")
    log(f"wrote {PAYLOAD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
