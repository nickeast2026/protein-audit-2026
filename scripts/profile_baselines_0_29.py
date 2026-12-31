"""Is DDGun's advantage the method, or is it the alignment?

The campaign benchmark found that DDGun - untrained, published in 2019 - ranks
variants better than this package's trained stability head inside the sparse sets
a purchase plate is drawn from. That result has an obvious confound and the
benchmark could not address it: **DDGun sees a multiple sequence alignment and
this package's head does not.** Every one of DDGun's three terms is multiplied by
a profile column. If the alignment is doing the work, then the finding is not
"a 2019 method beats a 2025 one" but "evolutionary information beats none", and
the two have completely different implications for what to build next.

So this scores the cheapest thing that uses the same information: an
**independent-site profile model**, computed from the same committed profiles
DDGun was given, with the standard library and no method at all.

Three arms, forming a ladder that isolates what the alignment contributes:

``profile_site_entropy``
    Shannon entropy of the column. Knows only that a site is variable, nothing
    about either residue. The crudest possible "mutate where the family
    tolerates change".

``profile_wt_rarity``
    Minus the wild-type frequency. Knows the residue being replaced is rare in
    the family, nothing about its replacement. Half of consensus design.

``profile_consensus``
    log f(mutant) / f(wild type) in the column. The full directional statement:
    this substitution moves toward what the family prefers. This is **consensus
    design** (Steipe, Schiller, Pluckthun and Steinbacher, J Mol Biol 240:188-192,
    1994; Lehmann and Wyss, Curr Opin Biotechnol 12:371-375, 2001), a
    stabilisation strategy that predates every learned method here and needs no
    training. Both are cited by bibliographic detail rather than DOI: these were
    written offline, and a DOI nobody checked is worse than none.

DDGun is these profiles plus a substitution-matrix term and a hydrophobicity
term. If ``profile_consensus`` matches it, DDGun's machinery is not what earns
the lead; if DDGun stays ahead, the combination is.

**The primary question is one comparison**, declared here before the numbers:
``profile_consensus`` against ``mutation_stability`` on top-quartile enrichment,
held ΔΔG campaigns at ≥10 variants, parent-clustered - the same primary scope and
metric the rest of this project reports on. Everything else in the payload is
descriptive, is reported in full, and decides nothing. Nothing in this record
changes any shipped behaviour: these are baselines, not candidates.

The statistics are the campaign benchmark's own, imported rather than
reimplemented, so a difference in result cannot be a difference in method.

Run with::

    PYTHONPATH=src python scripts/profile_baselines_0_29.py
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
    ENDPOINTS, SCOPES, TOP_FRACTION, _auc, _campaigns, _cluster_core, _eligible,
    _expected_positives_at_k, _family_splits, _hypergeometric_tail, _load_rows,
)

DDGUN_SCORES = ROOT / "validation" / "campaign-retrospective-0.27" / "ddgun-scores.json"
OUTPUT = ROOT / "validation" / "profile-baselines-0.29"
SCORES = OUTPUT / "profile-baseline-scores.json"

SEED = 20260905
DRAWS = 4000
# A pseudocount stops log(0) where a residue is unobserved. 0.01 is the primary;
# the others are run as a sensitivity check, because a conclusion that depends on
# an arbitrary smoothing constant is not a conclusion.
PSEUDOCOUNT = 0.01
SENSITIVITY = (0.001, 0.01, 0.05)

PROFILE_ARMS = ("profile_consensus", "profile_wt_rarity", "profile_site_entropy")
REFERENCE_ARMS = ("ddgun", "mutation_stability")
PRIMARY = {
    "arm": "profile_consensus",
    "against": "mutation_stability",
    "metric": "enrichment_over_chance",
    "endpoint": "delta_delta_g",
    "scope": "held_min10",
    "clustering": "parent",
}


def log(message: str) -> None:
    print(message, flush=True)


def _derived(*key: object) -> random.Random:
    """Per-statistic seeds, so adding an arm cannot move an unrelated interval."""
    material = "|".join(str(part) for part in (SEED, *key))
    return random.Random(int(hashlib.sha256(material.encode()).hexdigest()[:16], 16))


# --------------------------------------------------------------------------
# the committed score table


def _profile_scores(alpha: float) -> tuple[dict[str, dict[str, float]], dict[str, int]]:
    """Per-variant baseline scores, precomputed by score_profile_baselines_0_29.

    Read from a committed table rather than recomputed from the profiles, for the
    same reason the DDGun arm is: the profiles are a 4.7 MB untracked
    intermediate that needs pyhmmer and Swiss-Prot to rebuild, and this analysis
    should run from the repository with nothing but the standard library. The
    scoring step verifies every profile against its committed SHA-256 before
    reading it.
    """
    payload = json.loads(SCORES.read_text(encoding="utf-8"))
    table = payload["scores_by_pseudocount"].get(str(alpha))
    if table is None:
        raise SystemExit(
            f"pseudocount {alpha} is not in {SCORES.name}; rerun "
            "scripts/score_profile_baselines_0_29.py"
        )
    return table, payload["abstentions"]


# --------------------------------------------------------------------------
# the benchmark, on the campaign benchmark's own campaigns


def _ddgun_table() -> dict[str, float]:
    payload = json.loads(DDGUN_SCORES.read_text(encoding="utf-8"))
    return {key: float(entry["ddgun_seq"]) for key, entry in payload["scores"].items()}


def _stability_arm(endpoint: str):
    from protein_audit.mutation_stability import predict_mutation_stability

    def arm(variant: dict[str, Any]) -> float | None:
        result = predict_mutation_stability(variant["parent"], variant["candidate"])
        head = result.get("heads", {}).get(endpoint)
        if not head or not head.get("ranking_eligible"):
            return None
        return float(head["beneficial_training_percentile_0_to_1"])

    return arm


def _score_campaign(
    campaign: dict[str, Any],
    arms: dict[str, Any],
) -> dict[str, Any] | None:
    """Per-campaign metrics for every arm, abstaining rather than subsetting.

    An arm that scores only part of a campaign is not comparable with one that
    scored all of it, so a campaign where any arm is incomplete is dropped for
    every arm. The count of what that costs is reported rather than absorbed.
    """
    variants = campaign["variants"]
    labels = [variant["label"] for variant in variants]
    count = len(variants)
    positives = sum(labels)
    depth = max(1, round(count * TOP_FRACTION))
    base_rate = positives / count

    metrics: dict[str, Any] = {}
    for name, arm in arms.items():
        values = [arm(variant) for variant in variants]
        if any(value is None for value in values):
            return None
        numbers = [float(value) for value in values]
        hits = _expected_positives_at_k(numbers, labels, depth)
        precision = hits / depth
        area = _auc(numbers, labels)
        metrics[name] = {
            "auc": area,
            "auc_over_chance": None if area is None else area - 0.5,
            "precision_at_top": precision,
            "enrichment_over_chance": precision - base_rate,
            "permutation_p": _hypergeometric_tail(
                count, positives, depth, math.ceil(hits - 1e-9)
            ),
        }
    return {
        "campaign_key": campaign["campaign_key"],
        "accession": campaign["accession"],
        "variant_count": count,
        "base_rate": base_rate,
        "arms": metrics,
    }


def _cluster(scored: list[dict[str, Any]], arm: str, metric: str, key: tuple) -> dict:
    by_parent: dict[str, list[float]] = defaultdict(list)
    for entry in scored:
        value = entry["arms"][arm][metric]
        if value is not None:
            by_parent[entry["accession"]].append(value)
    return _cluster_core(by_parent, _derived(*key))


def _cluster_paired(
    scored: list[dict[str, Any]], arm: str, other: str, metric: str, key: tuple
) -> dict:
    by_parent: dict[str, list[float]] = defaultdict(list)
    for entry in scored:
        left, right = entry["arms"][arm][metric], entry["arms"][other][metric]
        if left is not None and right is not None:
            by_parent[entry["accession"]].append(left - right)
    return _cluster_core(by_parent, _derived(*key))


def _reference_agreement(results: dict[str, Any]) -> dict[str, Any]:
    """Compare every reference-arm summary against the campaign benchmark's."""
    path = (ROOT / "validation" / "campaign-retrospective-0.27"
            / "campaign-retrospective.json")
    if not path.is_file():
        return {"reproduces": None, "reason": "the campaign payload is not present"}
    published = json.loads(path.read_text(encoding="utf-8"))["endpoints"]
    worst = 0.0
    compared = 0
    for endpoint, scopes in results.items():
        for scope_name, scope in scopes.items():
            if not scope.get("arms"):
                continue
            reference = published[endpoint][scope_name]
            if scope["campaigns"] != reference["campaigns"]:
                return {"reproduces": False, "reason": "campaign counts differ"}
            if scope["parents"] != reference["parents"]:
                return {"reproduces": False, "reason": "parent counts differ"}
            for arm in REFERENCE_ARMS:
                here, there = scope["arms"][arm], reference["arms"][arm]
                worst = max(worst, abs(here["auc"] - there["auc"]["mean"]))
                compared += 1
                for field in (
                    "enrichment_over_chance_by_parent", "auc_over_chance_by_parent"
                ):
                    worst = max(
                        worst, abs(here[field]["mean"] - there[field]["mean"])
                    )
                    compared += 1
    return {
        "reproduces": worst == 0.0,
        "worst_absolute_difference": worst,
        "statistics_compared": compared,
        "excludes": "bootstrap intervals; each record derives its own seeds",
    }


def main() -> int:
    if not SCORES.is_file():
        raise SystemExit(
            f"{SCORES} not found; run scripts/score_profile_baselines_0_29.py"
        )
    if not DDGUN_SCORES.is_file():
        raise SystemExit(f"{DDGUN_SCORES} not found; run scripts/score_ddgun_0_27.py")
    source = ROOT / "validation" / "training-expansion" / "fireprotdb-protherm-prepared.csv.gz"
    if not source.is_file():
        raise SystemExit(f"{source} not found; the prepared FireProtDB table is a development asset")
    OUTPUT.mkdir(parents=True, exist_ok=True)

    scores, abstained = _profile_scores(PSEUDOCOUNT)
    log(f"  read {len(scores)} scored variants from {SCORES.name}")
    log(f"  abstained: {abstained}")

    ddgun = _ddgun_table()
    rows = _load_rows()
    splits = _family_splits(rows)

    def profile_arm(name: str):
        def arm(variant: dict[str, Any]) -> float | None:
            entry = scores.get(f"{variant['accession']}|{variant['mutation']}")
            return None if entry is None else entry[name]
        return arm

    results: dict[str, Any] = {}
    for endpoint in ENDPOINTS:
        arms: dict[str, Any] = {name: profile_arm(name) for name in PROFILE_ARMS}
        arms["ddgun"] = lambda v: ddgun.get(f"{v['accession']}|{v['mutation']}")
        arms["mutation_stability"] = _stability_arm(endpoint)

        campaigns = _campaigns(rows, splits, endpoint)
        endpoint_result: dict[str, Any] = {}
        for scope_name, scope, minimum in SCOPES:
            eligible = [c for c in campaigns if _eligible(c, scope, minimum)]
            scored = [s for s in (_score_campaign(c, arms) for c in eligible) if s]
            dropped = len(eligible) - len(scored)
            if len(scored) < 3:
                endpoint_result[scope_name] = {
                    "campaigns": len(scored), "dropped_for_incomplete_arms": dropped
                }
                continue

            arm_summaries = {}
            for name in (*PROFILE_ARMS, *REFERENCE_ARMS):
                arm_summaries[name] = {
                    "auc": statistics.fmean(
                        e["arms"][name]["auc"] for e in scored
                        if e["arms"][name]["auc"] is not None
                    ),
                    "enrichment_over_chance_by_parent": _cluster(
                        scored, name, "enrichment_over_chance",
                        (endpoint, scope_name, name, "enrichment"),
                    ),
                    "auc_over_chance_by_parent": _cluster(
                        scored, name, "auc_over_chance",
                        (endpoint, scope_name, name, "auc"),
                    ),
                    # Only the untrained arms are readable on a scope that
                    # includes this package's training parents.
                    "leakage_safe": (
                        name != "mutation_stability" or scope_name.startswith("held")
                    ),
                }

            contrasts: dict[str, Any] = {}
            for name in PROFILE_ARMS:
                for other in REFERENCE_ARMS:
                    contrasts[f"{name}_minus_{other}"] = {
                        metric: _cluster_paired(
                            scored, name, other, metric,
                            (endpoint, scope_name, name, other, metric),
                        )
                        for metric in ("enrichment_over_chance", "auc_over_chance")
                    }

            endpoint_result[scope_name] = {
                "campaigns": len(scored),
                "dropped_for_incomplete_arms": dropped,
                "parents": len({e["accession"] for e in scored}),
                "variants": sum(e["variant_count"] for e in scored),
                "base_rate": statistics.fmean(e["base_rate"] for e in scored),
                "arms": arm_summaries,
                "contrasts": contrasts,
            }
            log(f"    {endpoint} {scope_name}: {len(scored)} campaigns "
                f"(dropped {dropped})")
        results[endpoint] = endpoint_result

    # -- sensitivity to the pseudocount -----------------------------------
    # The smoothing constant is arbitrary, so the primary comparison is
    # recomputed under each candidate rather than argued about. What matters is
    # whether the answer changes, not whether the scores do: comparing the
    # scores would report a difference at every constant and tell you nothing,
    # because a ranking is invariant to any monotone transform and these
    # metrics read only the ranking.
    sensitivity = {}
    for alpha in SENSITIVITY:
        alternate, _ = _profile_scores(alpha)

        def alternate_arm(name: str, table=alternate):
            def arm(variant: dict[str, Any]) -> float | None:
                entry = table.get(f"{variant['accession']}|{variant['mutation']}")
                return None if entry is None else entry[name]
            return arm

        alt_arms: dict[str, Any] = {
            name: alternate_arm(name) for name in PROFILE_ARMS
        }
        alt_arms["ddgun"] = lambda v: ddgun.get(f"{v['accession']}|{v['mutation']}")
        alt_arms["mutation_stability"] = _stability_arm(PRIMARY["endpoint"])
        scope_name, scope, minimum = next(
            entry for entry in SCOPES if entry[0] == PRIMARY["scope"]
        )
        alt_campaigns = _campaigns(rows, splits, PRIMARY["endpoint"])
        alt_scored = [
            s for s in (
                _score_campaign(c, alt_arms) for c in alt_campaigns
                if _eligible(c, scope, minimum)
            ) if s
        ]
        sensitivity[str(alpha)] = _cluster_paired(
            alt_scored, PRIMARY["arm"], PRIMARY["against"], PRIMARY["metric"],
            (PRIMARY["endpoint"], scope_name, PRIMARY["arm"],
             PRIMARY["against"], PRIMARY["metric"]),
        )
        log(f"    pseudocount {alpha}: primary "
            f"{sensitivity[str(alpha)]['mean']:+.4f}")

    primary = results[PRIMARY["endpoint"]][PRIMARY["scope"]]["contrasts"][
        f"{PRIMARY['arm']}_minus_{PRIMARY['against']}"
    ][PRIMARY["metric"]]

    # -- does this reproduce the benchmark it claims to extend? ------------
    # The two reference arms are scored here from the same inputs the campaign
    # benchmark used, so their summaries must come out identical. If they do
    # not, this record is measuring a different population and every contrast in
    # it is against the wrong thing - which would be invisible without checking,
    # because a slightly different campaign set still produces plausible
    # numbers. Bootstrap intervals are excluded: each record derives its own
    # seeds, so intervals differ in the third decimal by construction.
    agreement = _reference_agreement(results)
    log(f"  reference arms reproduce the campaign benchmark: "
        f"worst difference {agreement['worst_absolute_difference']:.1e} over "
        f"{agreement['statistics_compared']} statistics")
    if not agreement["reproduces"]:
        raise SystemExit(
            "the reference arms do not reproduce the campaign benchmark; this "
            "record would be comparing against a different population"
        )

    payload = {
        "schema_version": "protein-audit-profile-baselines/1.0",
        "question": (
            "DDGun sees a multiple sequence alignment and this package's trained "
            "head does not. Is the alignment what earns DDGun its lead in the "
            "campaign regime, or the method built on top of it"
        ),
        "primary_comparison": {**PRIMARY, "result": primary},
        "decides_nothing": (
            "these are baselines, not candidates. No shipped behaviour depends on "
            "this record and none was changed by it"
        ),
        "arms": {
            "profile_site_entropy": "Shannon entropy of the renormalised column; "
                                    "knows only that the site is variable",
            "profile_wt_rarity": "minus the wild-type frequency; knows the residue "
                                 "being replaced is rare, not what replaces it",
            "profile_consensus": "log f(mutant)/f(wild type) in the column - "
                                 "consensus design, Steipe et al. 1994 and Lehmann "
                                 "and Wyss 2001, untrained and older than every "
                                 "learned method here",
        },
        "profiles": {
            "source": "scored by scripts/score_profile_baselines_0_29.py from the "
                      "profiles built for the DDGun run, each verified against its "
                      "committed SHA-256; this analysis reads the committed score "
                      "table and never touches a profile",
            "normalisation": "renormalised over the twenty amino acids per column; "
                             "the profile columns are weighted frequencies over the "
                             "whole alignment and a mostly-gapped column sums far "
                             "below one",
            "pseudocount": PSEUDOCOUNT,
            "pseudocount_sensitivity": {
                "what_was_varied": "the primary comparison, recomputed end to end "
                                   "under each constant",
                "results": sensitivity,
            },
        },
        "reproduces_the_campaign_benchmark": agreement,
        "variants_scored": len(scores),
        "abstentions": abstained,
        "seed": SEED,
        "draws": DRAWS,
        "top_fraction": TOP_FRACTION,
        "unit_of_analysis": "one (parent, publication) group = one campaign, "
                            "identical to the campaign benchmark",
        "endpoints": results,
    }
    path = OUTPUT / "profile-baselines.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
