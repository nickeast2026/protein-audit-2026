"""Does the package discriminate inside a set someone already chose to make?

Every ranking claim in this project rests on deep mutational scans: dense,
near-exhaustive libraries read out by pooled selection. A real engineering
campaign is a different object. Someone designs a handful of variants, builds
them, and assays them one at a time. Two properties of that object are absent
from a DMS benchmark and both make the problem harder:

* the set is **sparse** - tens of variants, not thousands;
* the set is **pre-filtered** - every member already looked reasonable to an
  expert, so the obviously-broken mutants that carry much of a DMS ranking are
  simply not present.

The second is the one that matters. A ranker that only separates "folds" from
"does not fold" scores well on a DMS scan and is worthless on a plate, because
by the time a plate is designed nothing on it is obviously broken. This project
has never measured that regime, and a reviewer is entitled to ask.

FireProtDB's ProTherm subset answers the question without a wet lab. Each row is
a substitution that a published study actually made and measured, with a
thermodynamic endpoint and a citation. Grouping by ``(parent, publication)``
recovers the campaign: one protein, one study, the variants that group chose to
build. Median group size is 6 - sparse by construction - and the stabilising base
rate inside those groups measures directly how pre-filtered they are.

Arms, all scored on identical rows:

``mutation_stability``
    the package's own head **for the endpoint being scored**, not the blended
    score, so each endpoint is judged on the head that claims it. Trained on this
    corpus, so it is only interpretable on the held scopes, where the
    InterPro-disjoint split of ``scripts/train_mutation_stability.py`` is
    reproduced exactly.
``mutation_fitness``
    the ProteinGym-trained substitution-tolerance prior. It has never seen
    FireProtDB and its training endpoint is DMS fitness rather than thermodynamic
    stability, so every scope is a clean cross-dataset, cross-endpoint transfer
    test - the closest thing to a prospective result available offline.
``blosum62`` and ``hydrophobicity_shift``
    the two baselines every lab already has for free.

The comparison that matters is against **chance**, computed exactly rather than
simulated: picking at random from a set you had already decided to build has
expected precision equal to that set's base rate, and expected AUC of one half.
Enrichment over that null is the primary quantity, and it is reported as mean
**and** median across campaigns, because three separate times in this project a
mean over a whole ranking has moved opposite to the metric the product is judged
on. ``random_baseline`` is retained purely as a self-check on the machinery: its
enrichment must land on zero, and a test asserts that it does.

BLOSUM62 is deliberately not the reference. It is included because it is what a
lab would reach for, and it turns out to rank at or below chance for
stabilisation - conservative substitutions are not the stabilising ones - so
scoring "better than BLOSUM62" would flatter every other arm for the wrong
reason.

Run with::

    PYTHONPATH=src python scripts/campaign_retrospective_0_27.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

from protein_audit.constants import KYTE_DOOLITTLE
from protein_audit.first_plate import _BLOSUM62
from protein_audit.mutation_fitness import predict_mutation_fitness
from protein_audit.mutation_stability import predict_mutation_stability


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "validation" / "training-expansion" / "fireprotdb-protherm-prepared.csv.gz"
OUTPUT = ROOT / "validation" / "campaign-retrospective-0.27"

DRAWS = 4000
NULL_DRAWS = 2000
SEED = 20260902
TOP_FRACTION = 0.25
CONTRAST_ARM = "blosum62"
INTERPRO_RE = re.compile(r"IPR\d+")

# Thresholds and directions are taken from scripts/train_mutation_stability.py so
# that "stabilising" means here exactly what it means everywhere else in the repo.
ENDPOINTS: dict[str, dict[str, Any]] = {
    "delta_delta_g": {
        "column": "delta_delta_g_kcal_mol",
        "unit": "kcal/mol",
        "neutral_threshold": 0.5,
        "beneficial_direction": "lower",
    },
    "delta_tm": {
        "column": "delta_tm_c",
        "unit": "degrees C",
        "neutral_threshold": 1.0,
        "beneficial_direction": "higher",
    },
}

SCOPES: tuple[tuple[str, str, int], ...] = (
    ("all_min10", "all", 10),
    ("held_min10", "held", 10),
    ("all_min20", "all", 20),
    ("held_min20", "held", 20),
)

# Arms trained on FireProtDB may only be read on a held scope.
FIREPROTDB_TRAINED = frozenset({"mutation_stability"})
DDGUN_SCORES = OUTPUT / "ddgun-scores.json"
DDGUN3D_SCORES = OUTPUT / "ddgun3d-scores.json"
CANDIDATE_ORDER = (
    "ddgun",
    "ddgun3d",
    "ddgun3d_as_published",
    "shipped_blend",
    "delta_delta_g_only",
    "delta_tm_only",
)
ARM_ORDER = (
    "mutation_stability",
    "mutation_fitness",
    "blosum62",
    "hydrophobicity_shift",
    "random_baseline",
)


def log(message: str) -> None:
    print(message, flush=True)


def _derived(*key: object) -> random.Random:
    """A generator seeded from what is being estimated, not from call order.

    A single shared stream makes every interval depend on how many arms happen
    to be scored before it, so adding an arm silently moves unrelated numbers.
    Seeding each statistic from its own identity removes that coupling: the
    intervals below are a function of the question, not of the running order.
    """
    material = "|".join(str(part) for part in (SEED, *key))
    return random.Random(int(hashlib.sha256(material.encode()).hexdigest()[:16], 16))


# --------------------------------------------------------------------------
# split reproduction


def _family_splits(rows: list[dict[str, str]]) -> dict[str, str]:
    """Reproduce the InterPro-component split of the mutation-stability trainer.

    Deliberately identical to ``_family_splits`` in
    ``scripts/train_mutation_stability.py``, including the regex, so that "held"
    here means exactly the parents the released head never trained on. A test
    pins the reproduced counts against the published validation record.
    """
    accessions = {str(row["accession"]) for row in rows}
    parent = {accession: accession for accession in accessions}

    def find(value: str) -> str:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    def union(left: str, right: str) -> None:
        left, right = find(left), find(right)
        if left != right:
            parent[right] = left

    memberships: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        for interpro in INTERPRO_RE.findall(str(row.get("interpro") or "")):
            memberships[interpro].append(str(row["accession"]))
    for members in memberships.values():
        ordered = sorted(set(members))
        for member in ordered[1:]:
            union(ordered[0], member)

    components: dict[str, list[str]] = defaultdict(list)
    for accession in sorted(accessions):
        components[find(accession)].append(accession)

    assignment: dict[str, str] = {}
    for members in components.values():
        component_id = min(members)
        digest = hashlib.sha256(
            ("fireprotdb-interpro-component-v1:" + component_id).encode()
        ).hexdigest()
        bucket = int(digest[:8], 16) % 100
        split = "train" if bucket < 70 else "valid" if bucket < 85 else "test"
        for accession in members:
            assignment[accession] = split
    return assignment


# --------------------------------------------------------------------------
# tie-aware statistics


def _tied_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        stop = position
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[position]]:
            stop += 1
        shared = (position + stop) / 2.0 + 1.0
        for index in range(position, stop + 1):
            ranks[order[index]] = shared
        position = stop + 1
    return ranks


def _auc(scores: list[float], labels: list[int]) -> float | None:
    positives = sum(labels)
    negatives = len(labels) - positives
    if not positives or not negatives:
        return None
    ranks = _tied_ranks(scores)
    total = sum(rank for rank, label in zip(ranks, labels, strict=True) if label)
    return (total - positives * (positives + 1) / 2) / (positives * negatives)


def _expected_positives_at_k(scores: list[float], labels: list[int], k: int) -> float:
    """Positives in the top ``k`` under random tie-breaking.

    A plain descending sort resolves ties by row order, and row order in this
    corpus is not random. Taking the expectation over the tied stratum removes
    that artefact instead of hiding it.
    """
    strata: dict[float, list[int]] = defaultdict(list)
    for score, label in zip(scores, labels, strict=True):
        strata[score].append(label)
    remaining = k
    expected = 0.0
    for score in sorted(strata, reverse=True):
        if remaining <= 0:
            break
        members = strata[score]
        take = min(remaining, len(members))
        expected += take * (sum(members) / len(members))
        remaining -= take
    return expected


def _hypergeometric_tail(total: int, positives: int, draw: int, observed: int) -> float:
    """P(at least ``observed`` positives) when drawing ``draw`` of ``total``."""
    observed = max(0, min(observed, draw, positives))
    denominator = math.comb(total, draw)
    tail = sum(
        math.comb(positives, hits) * math.comb(total - positives, draw - hits)
        for hits in range(observed, min(draw, positives) + 1)
        if draw - hits <= total - positives
    )
    return tail / denominator


# --------------------------------------------------------------------------
# arms


def _build_arms(endpoint: str) -> dict[str, Callable[[dict[str, Any]], float | None]]:
    """Arms for one endpoint. Higher always means "more likely stabilising"."""

    def stability(variant: dict[str, Any]) -> float | None:
        result = predict_mutation_stability(variant["parent"], variant["candidate"])
        head = result.get("heads", {}).get(endpoint)
        if not head or not head.get("ranking_eligible"):
            return None
        # The endpoint-specific percentile, not the blended stabilizing score:
        # each endpoint is judged on the head that actually claims it.
        return float(head["beneficial_training_percentile_0_to_1"])

    def fitness(variant: dict[str, Any]) -> float | None:
        result = predict_mutation_fitness(variant["parent"], variant["candidate"])
        return result.get("fitness_probability_0_to_1")

    def blosum(variant: dict[str, Any]) -> float | None:
        return float(_BLOSUM62.get((variant["source_aa"], variant["target_aa"]), -4))

    def hydrophobicity(variant: dict[str, Any]) -> float | None:
        source = KYTE_DOOLITTLE.get(variant["source_aa"])
        target = KYTE_DOOLITTLE.get(variant["target_aa"])
        if source is None or target is None:
            return None
        return -abs(target - source)

    return {
        "mutation_stability": stability,
        "mutation_fitness": fitness,
        "blosum62": blosum,
        "hydrophobicity_shift": hydrophobicity,
    }


def _load_ddgun() -> dict[str, float]:
    """DDGun predictions, precomputed by scripts/score_ddgun_0_27.py.

    DDGun is the only published stability predictor evaluated here, and the only
    arm that is clean on every scope: it is untrained, so it has no split. It is
    read from a table rather than called directly because the package is an
    unmaintained 2021 release needing pandas, biopython and two compatibility
    shims, none of which may touch this project's stdlib-only runtime.
    """
    if not DDGUN_SCORES.is_file():
        return {}
    payload = json.loads(DDGUN_SCORES.read_text(encoding="utf-8"))
    return {
        key: float(entry["ddgun_seq"]) for key, entry in payload["scores"].items()
    }


def _load_ddgun3d(column: str) -> dict[str, float]:
    """DDGun3D, from scripts/score_ddgun3d_0_27.py.

    Two columns exist because the published structural term indexes a
    one-based profile positionally: it reads the row after each neighbour
    and raises when a neighbour is the C-terminal residue. Reporting only
    the degraded one would flatter this package, so both are scored.
    """
    if not DDGUN3D_SCORES.is_file():
        return {}
    payload = json.loads(DDGUN3D_SCORES.read_text(encoding="utf-8"))
    return {
        key: float(entry[column])
        for key, entry in payload["scores"].items()
        if entry.get(column) is not None
    }


def _build_candidate_arms() -> dict[str, Callable[[dict[str, Any]], float | None]]:
    """The three things the shipped `stabilizing_score_0_to_1` could be.

    These are scored but never decide whether a campaign is eligible. One
    variant in 3,758 has a head that abstains where the other does not, and
    letting that drop a campaign would move the population these arms are being
    compared on.
    """

    def percentile(variant: dict[str, Any], heads: tuple[str, ...]) -> float | None:
        result = predict_mutation_stability(variant["parent"], variant["candidate"])
        values = []
        for name in heads:
            head = result.get("heads", {}).get(name)
            if not head or not head.get("ranking_eligible"):
                return None
            values.append(float(head["beneficial_training_percentile_0_to_1"]))
        return statistics.fmean(values)

    ddgun = _load_ddgun()
    ddgun3d = _load_ddgun3d("ddgun_3d_corrected")
    ddgun3d_published = _load_ddgun3d("ddgun_3d")

    def ddgun_arm(variant: dict[str, Any]) -> float | None:
        # DDGun predicts a free energy of unfolding, so positive is stabilising,
        # which is already the direction every arm here is read in.
        return ddgun.get(f"{variant['accession']}|{variant['mutation']}")

    def ddgun3d_arm(variant: dict[str, Any]) -> float | None:
        return ddgun3d.get(f"{variant['accession']}|{variant['mutation']}")

    def ddgun3d_published_arm(variant: dict[str, Any]) -> float | None:
        return ddgun3d_published.get(
            f"{variant['accession']}|{variant['mutation']}"
        )

    return {
        "ddgun": ddgun_arm,
        "ddgun3d": ddgun3d_arm,
        "ddgun3d_as_published": ddgun3d_published_arm,
        # Exactly what predict_mutation_stability returns today.
        "shipped_blend": lambda v: percentile(v, ("delta_delta_g", "delta_tm")),
        "delta_delta_g_only": lambda v: percentile(v, ("delta_delta_g",)),
        "delta_tm_only": lambda v: percentile(v, ("delta_tm",)),
    }


# --------------------------------------------------------------------------
# campaign assembly


def _load_rows() -> list[dict[str, str]]:
    with gzip.open(SOURCE, "rt", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _campaigns(
    rows: list[dict[str, str]], splits: dict[str, str], endpoint: str
) -> list[dict[str, Any]]:
    """One campaign per (parent, publication), deduplicated by substitution."""
    spec = ENDPOINTS[endpoint]
    column = str(spec["column"])
    grouped: dict[tuple[str, str], dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    for row in rows:
        raw = str(row.get(column) or "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        publication = (
            str(row.get("publication_pmid") or "").strip()
            or str(row.get("publication_doi") or "").strip()
            or "unattributed"
        )
        key = (str(row["accession"]), publication)
        grouped[key][str(row["mutation"])].append({"value": value, "row": row})

    threshold = float(spec["neutral_threshold"])
    higher = spec["beneficial_direction"] == "higher"
    campaigns: list[dict[str, Any]] = []
    for (accession, publication), mutations in grouped.items():
        campaign_key = f"{accession}|{publication}"
        variants: list[dict[str, Any]] = []
        for mutation, entries in sorted(mutations.items()):
            # Replicates and repeated conditions collapse to one variant so that a
            # heavily re-measured substitution does not outvote the rest.
            value = statistics.median(entry["value"] for entry in entries)
            row = entries[0]["row"]
            variants.append({
                "campaign_key": campaign_key,
                "accession": accession,
                "mutation": mutation,
                "parent": str(row["parent_sequence"]),
                "candidate": str(row["candidate_sequence"]),
                "source_aa": str(row["source_aa"]),
                "target_aa": str(row["target_aa"]),
                "value": value,
                "label": int(value > threshold if higher else value < -threshold),
                "replicates": len(entries),
            })
        first = mutations[sorted(mutations)[0]][0]["row"]
        campaigns.append({
            "campaign_key": campaign_key,
            "accession": accession,
            "publication": publication,
            "split": splits.get(accession, "unassigned"),
            "protein": str(first.get("protein") or ""),
            "organism": str(first.get("organism") or ""),
            "variants": variants,
        })
    return campaigns


def _eligible(campaign: dict[str, Any], scope: str, minimum: int) -> bool:
    variants = campaign["variants"]
    if len(variants) < minimum:
        return False
    positives = sum(variant["label"] for variant in variants)
    if positives == 0 or positives == len(variants):
        return False
    return scope == "all" or campaign["split"] == "test"


# --------------------------------------------------------------------------
# scoring


def _null_precision(
    labels: list[int], depth: int, generator: random.Random
) -> float:
    """Mean precision@depth over independent random orderings.

    The analytic answer is the base rate; this estimates it by simulation so that
    a disagreement exposes a bug in the ranking or aggregation code.
    """
    total = 0.0
    order = list(range(len(labels)))
    for _ in range(NULL_DRAWS):
        generator.shuffle(order)
        total += sum(labels[i] for i in order[:depth]) / depth
    return total / NULL_DRAWS


def _score_campaign(
    campaign: dict[str, Any],
    arms: dict[str, Callable[[dict[str, Any]], float | None]],
    candidates: dict[str, Callable[[dict[str, Any]], float | None]],
    endpoint: str,
) -> dict[str, Any] | None:
    variants = campaign["variants"]
    labels = [variant["label"] for variant in variants]
    scored: dict[str, list[float]] = {}
    for name, arm in arms.items():
        values = [arm(variant) for variant in variants]
        if any(value is None for value in values):
            # An arm that abstains on part of a campaign cannot be compared on
            # identical rows, so the whole campaign is dropped rather than
            # silently scored on a subset.
            return None
        scored[name] = [float(value) for value in values]

    count = len(variants)
    positives = sum(labels)
    depth = max(1, round(count * TOP_FRACTION))
    base_rate = positives / count

    metrics: dict[str, Any] = {}
    for name, values in scored.items():
        hits = _expected_positives_at_k(values, labels, depth)
        precision = hits / depth
        area = _auc(values, labels)
        metrics[name] = {
            "auc": area,
            "auc_over_chance": None if area is None else area - 0.5,
            "precision_at_top": precision,
            "enrichment_over_chance": precision - base_rate,
            "lift_over_base_rate": precision / base_rate if base_rate else None,
            "permutation_p": _hypergeometric_tail(
                count, positives, depth, math.ceil(hits - 1e-9)
            ),
        }
    for name, arm in candidates.items():
        values = [arm(variant) for variant in variants]
        if any(value is None for value in values):
            metrics[name] = {
                key: None for key in
                ("auc", "auc_over_chance", "precision_at_top",
                 "enrichment_over_chance", "lift_over_base_rate", "permutation_p")
            }
            continue
        numbers = [float(value) for value in values]
        hits = _expected_positives_at_k(numbers, labels, depth)
        precision = hits / depth
        area = _auc(numbers, labels)
        metrics[name] = {
            "auc": area,
            "auc_over_chance": None if area is None else area - 0.5,
            "precision_at_top": precision,
            "enrichment_over_chance": precision - base_rate,
            "lift_over_base_rate": precision / base_rate if base_rate else None,
            "permutation_p": _hypergeometric_tail(
                count, positives, depth, math.ceil(hits - 1e-9)
            ),
        }

    null_precision = _null_precision(
        labels, depth, _derived("null", endpoint, campaign["campaign_key"])
    )
    metrics["random_baseline"] = {
        "auc": 0.5,
        "auc_over_chance": 0.0,
        "precision_at_top": null_precision,
        "enrichment_over_chance": null_precision - base_rate,
        "lift_over_base_rate": null_precision / base_rate if base_rate else None,
        "permutation_p": 1.0,
    }
    return {
        "campaign_key": campaign["campaign_key"],
        "accession": campaign["accession"],
        "publication": campaign["publication"],
        "split": campaign["split"],
        "protein": campaign["protein"],
        "variant_count": count,
        "stabilizing_count": positives,
        "base_rate": base_rate,
        "top_depth": depth,
        "arms": metrics,
    }


def _bootstrap_mean(
    values: list[float], generator: random.Random
) -> dict[str, Any]:
    """Bootstrap the mean over campaigns; the campaign is the unit of analysis."""
    if len(values) < 3:
        return {"campaigns": len(values), "mean": None}
    means = []
    count = len(values)
    for _ in range(DRAWS):
        means.append(
            statistics.fmean(values[generator.randrange(count)] for _ in range(count))
        )
    means.sort()
    low = means[int(0.025 * DRAWS)]
    high = means[int(0.975 * DRAWS) - 1]
    return {
        "campaigns": count,
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "interval_95": [low, high],
        "distinguishable_from_zero": low > 0 or high < 0,
        "resolution": (high - low) / 2.0,
    }


def _cluster_bootstrap(
    scored: list[dict[str, Any]], arm: str, metric: str, generator: random.Random
) -> dict[str, Any]:
    """Bootstrap resampling **parents**, not campaigns.

    Campaigns are not independent: several publications may study the same
    protein, so 27 campaigns can come from 17 parents. Resampling campaigns
    treats correlated rows as fresh evidence and reports an interval that is too
    narrow. Resampling whole parents and pooling their campaigns is the honest
    inference, and it is the one the conclusion is stated on.
    """
    by_parent: dict[str, list[float]] = defaultdict(list)
    for entry in scored:
        value = entry["arms"][arm][metric]
        if value is not None:
            by_parent[entry["accession"]].append(value)
    return _cluster_core(by_parent, generator)


def _cluster_bootstrap_paired(
    scored: list[dict[str, Any]], arm: str, other: str, metric: str,
    generator: random.Random,
) -> dict[str, Any]:
    """The same clustering, applied to a per-campaign difference of two arms."""
    by_parent: dict[str, list[float]] = defaultdict(list)
    for entry in scored:
        left, right = entry["arms"][arm][metric], entry["arms"][other][metric]
        if left is not None and right is not None:
            by_parent[entry["accession"]].append(left - right)
    return _cluster_core(by_parent, generator)


def _cluster_core(
    by_parent: dict[str, list[float]], generator: random.Random
) -> dict[str, Any]:
    parents = sorted(by_parent)
    if len(parents) < 3:
        return {"parents": len(parents), "mean": None}
    pooled = [value for parent in parents for value in by_parent[parent]]
    means = []
    for _ in range(DRAWS):
        drawn: list[float] = []
        for _ in range(len(parents)):
            drawn.extend(by_parent[parents[generator.randrange(len(parents))]])
        means.append(statistics.fmean(drawn))
    means.sort()
    low = means[int(0.025 * DRAWS)]
    high = means[int(0.975 * DRAWS) - 1]
    return {
        "parents": len(parents),
        "campaigns": len(pooled),
        "mean": statistics.fmean(pooled),
        "interval_95": [low, high],
        "distinguishable_from_zero": low > 0 or high < 0,
        "resolution": (high - low) / 2.0,
    }


def _paired_values(
    scored: list[dict[str, Any]], arm: str, other: str, metric: str
) -> list[float]:
    return [
        entry["arms"][arm][metric] - entry["arms"][other][metric]
        for entry in scored
        if entry["arms"][arm][metric] is not None
        and entry["arms"][other][metric] is not None
    ]


def _summarise(scored: list[dict[str, Any]], arm: str, metric: str) -> dict[str, Any]:
    values = [
        entry["arms"][arm][metric] for entry in scored
        if entry["arms"][arm][metric] is not None
    ]
    if not values:
        return {"campaigns": 0, "mean": None, "median": None}
    return {
        "campaigns": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
    }


# --------------------------------------------------------------------------


def main() -> int:
    if not SOURCE.is_file():
        raise SystemExit(
            f"{SOURCE} not found; the prepared FireProtDB table is a development asset"
        )
    OUTPUT.mkdir(parents=True, exist_ok=True)

    rows = _load_rows()
    splits = _family_splits(rows)
    candidates = _build_candidate_arms()
    log(f"  {len(rows)} prepared rows, {len(splits)} parents, "
        f"{sum(1 for s in splits.values() if s == 'test')} in the held split")

    results: dict[str, Any] = {}
    for endpoint, spec in ENDPOINTS.items():
        arms = _build_arms(endpoint)
        assembled = _campaigns(rows, splits, endpoint)
        results[endpoint] = {}
        log("")
        log(f"== {endpoint} ({spec['unit']}, {spec['beneficial_direction']} stabilises) ==")
        log(f"  {len(assembled)} (parent, publication) groups carry this endpoint")

        for scope_name, scope, minimum in SCOPES:
            selected = [c for c in assembled if _eligible(c, scope, minimum)]
            scored = [
                s for s in (
                    _score_campaign(c, arms, candidates, endpoint) for c in selected
                ) if s
            ]
            if not scored:
                results[endpoint][scope_name] = {"campaigns": 0}
                continue

            entry: dict[str, Any] = {
                "campaigns": len(scored),
                "parents": len({s["accession"] for s in scored}),
                "publications": len({s["publication"] for s in scored}),
                "variants": sum(s["variant_count"] for s in scored),
                "median_campaign_size": statistics.median(
                    s["variant_count"] for s in scored
                ),
                "base_rate": {
                    "mean": statistics.fmean(s["base_rate"] for s in scored),
                    "median": statistics.median(s["base_rate"] for s in scored),
                },
                "arms": {},
                "versus_blosum62": {},
            }
            for name in ARM_ORDER + CANDIDATE_ORDER:
                entry["arms"][name] = {
                    "leakage_safe": not (
                        name in FIREPROTDB_TRAINED and scope != "held"
                    ),
                    "auc": _summarise(scored, name, "auc"),
                    "precision_at_top": _summarise(scored, name, "precision_at_top"),
                    "enrichment_over_chance": _bootstrap_mean(
                        [
                            s["arms"][name]["enrichment_over_chance"] for s in scored
                            if s["arms"][name]["enrichment_over_chance"] is not None
                        ],
                        _derived("bootstrap", endpoint, scope_name, name, "enrichment"),
                    ),
                    "auc_over_chance": _bootstrap_mean(
                        [
                            s["arms"][name]["auc_over_chance"] for s in scored
                            if s["arms"][name]["auc_over_chance"] is not None
                        ],
                        _derived("bootstrap", endpoint, scope_name, name, "auc"),
                    ),
                    "enrichment_over_chance_by_parent": _cluster_bootstrap(
                        scored, name, "enrichment_over_chance",
                        _derived("cluster", endpoint, scope_name, name, "enrichment"),
                    ),
                    "auc_over_chance_by_parent": _cluster_bootstrap(
                        scored, name, "auc_over_chance",
                        _derived("cluster", endpoint, scope_name, name, "auc"),
                    ),
                    "campaigns_beating_chance_p05": sum(
                        1 for s in scored
                        if s["arms"][name]["permutation_p"] is not None
                        and s["arms"][name]["permutation_p"] < 0.05
                    ),
                }
                if name != CONTRAST_ARM:
                    entry["versus_blosum62"][name] = _bootstrap_mean(
                        _paired_values(scored, name, CONTRAST_ARM, "precision_at_top"),
                        _derived("contrast", endpoint, scope_name, name),
                    )

            # The decision this benchmark was extended to make: does keeping the
            # delta-Tm head in the shipped blend cost anything on a plate?
            # The comparison the paper turns on: a published untrained method
            # against this package's own head, paired on identical campaigns.
            entry["ddgun_versus_package"] = {
                metric: _cluster_bootstrap_paired(
                    scored, "ddgun", "mutation_stability", metric,
                    _derived("ddgun", endpoint, scope_name, metric),
                )
                for metric in ("enrichment_over_chance", "auc_over_chance")
            }
            # Same authors, same profiles, same three sequence terms: the
            # only difference is the structural term, so this isolates
            # whether knowing the structure helps in this regime.
            entry["structure_versus_sequence"] = {
                metric: _cluster_bootstrap_paired(
                    scored, "ddgun3d", "ddgun", metric,
                    _derived("ddgun3d", endpoint, scope_name, metric),
                )
                for metric in ("enrichment_over_chance", "auc_over_chance")
            }
            entry["blend_decision"] = {
                metric: _cluster_bootstrap_paired(
                    scored, "shipped_blend", "delta_delta_g_only", metric,
                    _derived("blend", endpoint, scope_name, metric),
                )
                for metric in ("enrichment_over_chance", "auc_over_chance")
            }
            entry["campaign_detail"] = scored if scope_name == "held_min10" else []
            results[endpoint][scope_name] = entry

            log("")
            log(f"  -- {scope_name}: {entry['campaigns']} campaigns, "
                f"{entry['parents']} parents, {entry['variants']} variants, "
                f"median size {entry['median_campaign_size']:.0f}")
            log(f"     stabilising base rate: mean {entry['base_rate']['mean']:.3f}, "
                f"median {entry['base_rate']['median']:.3f}")
            log(f"     {'arm':22s} {'AUC':>7s} {'AUC-0.5 95% interval':>26s} "
                f"{'enrich':>8s} {'by campaign':>26s} {'by parent (clustered)':>26s} "
                f"{'beats chance':>13s}")
            for name in ARM_ORDER + CANDIDATE_ORDER:
                a = entry["arms"][name]
                if a["auc"]["mean"] is None:
                    log(f"     {name:22s} no campaign has this arm on every variant")
                    continue
                mark = "" if a["leakage_safe"] else "  (trained on this corpus)"
                lift, enrich = a["auc_over_chance"], a["enrichment_over_chance"]
                lift_text = (
                    f"[{lift['interval_95'][0]:+.4f}, {lift['interval_95'][1]:+.4f}]"
                    f"{'*' if lift['distinguishable_from_zero'] else ' '}"
                    if lift.get("mean") is not None else "n/a"
                )
                enrich_text = (
                    f"[{enrich['interval_95'][0]:+.4f}, {enrich['interval_95'][1]:+.4f}]"
                    f"{'*' if enrich['distinguishable_from_zero'] else ' '}"
                    if enrich.get("mean") is not None else "n/a"
                )
                parent_enrich = a["enrichment_over_chance_by_parent"]
                parent_text = (
                    f"[{parent_enrich['interval_95'][0]:+.4f}, "
                    f"{parent_enrich['interval_95'][1]:+.4f}]"
                    f"{'*' if parent_enrich['distinguishable_from_zero'] else ' '}"
                    if parent_enrich.get("mean") is not None else "n/a"
                )
                log(f"     {name:22s} {a['auc']['mean']:7.4f} {lift_text:>26s} "
                    f"{enrich['mean']:+8.4f} {enrich_text:>26s} {parent_text:>26s} "
                    f"{a['campaigns_beating_chance_p05']:>6d}/{entry['campaigns']:<5d}{mark}")
            for metric, decision in entry["structure_versus_sequence"].items():
                if decision.get("mean") is None:
                    continue
                verdict = (
                    "clear" if decision["distinguishable_from_zero"] else "spans zero"
                )
                log(f"     ddgun3d - ddgun, {metric}: "
                    f"{decision['mean']:+.4f} "
                    f"[{decision['interval_95'][0]:+.4f}, "
                    f"{decision['interval_95'][1]:+.4f}] {verdict}")
            for metric, decision in entry["ddgun_versus_package"].items():
                if decision.get("mean") is None:
                    continue
                verdict = (
                    "clear" if decision["distinguishable_from_zero"] else "spans zero"
                )
                log(f"     ddgun - mutation_stability, {metric}: "
                    f"{decision['mean']:+.4f} "
                    f"[{decision['interval_95'][0]:+.4f}, "
                    f"{decision['interval_95'][1]:+.4f}] {verdict}")
            for metric, decision in entry["blend_decision"].items():
                if decision.get("mean") is None:
                    continue
                verdict = (
                    "clear" if decision["distinguishable_from_zero"] else "spans zero"
                )
                log(f"     shipped_blend - delta_delta_g_only, {metric}: "
                    f"{decision['mean']:+.4f} "
                    f"[{decision['interval_95'][0]:+.4f}, "
                    f"{decision['interval_95'][1]:+.4f}] {verdict}")

    payload = {
        "schema_version": "protein-audit-campaign-retrospective/1.5",
        "question": (
            "does the package rank variants inside a set a published study "
            "already chose to build, which is the regime a purchase plate is "
            "drawn from and which no deep mutational scan reproduces"
        ),
        "unit_of_analysis": "one (parent, publication) group = one campaign",
        "null": (
            "chance is picking at random from a set already chosen for "
            "construction: expected precision is the campaign base rate and "
            "expected AUC is 0.5, both exact rather than simulated. "
            "random_baseline is a self-check on the machinery and must land on "
            "zero enrichment. blosum62 is a contrast arm, never the reference, "
            "because it ranks at or below chance here"
        ),
        "source": {
            "file": SOURCE.name,
            "rows": len(rows),
            "parents": len(splits),
            "provenance": (
                "FireProtDB 2.0 restricted to DATASET = ProTherm; every row is a "
                "substitution a published study made and measured, carrying its "
                "own citation"
            ),
        },
        "leakage_control": (
            "mutation_stability was trained on this corpus and is only "
            "interpretable on the held scopes, which reproduce the "
            "InterPro-component split of the trainer exactly (139 train, 37 "
            "valid, 117 test parents). mutation_fitness was trained on "
            "ProteinGym and has seen none of it on any scope"
        ),
        "thresholds": {
            name: {
                "neutral_threshold": spec["neutral_threshold"],
                "unit": spec["unit"],
                "beneficial_direction": spec["beneficial_direction"],
            }
            for name, spec in ENDPOINTS.items()
        },
        "blend_decision_question": (
            "predict_mutation_stability averages the beneficial percentile of "
            "every eligible head into stabilizing_score_0_to_1, and "
            "_order_clause in campaign.py sorts on that for the "
            "folding-stability goal. blend_decision is "
            "shipped_blend minus delta_delta_g_only on identical campaigns, "
            "parent-clustered: a negative value means carrying the delta-Tm head "
            "in the blend costs plate precision"
        ),
        "top_fraction": TOP_FRACTION,
        "contrast_arm": CONTRAST_ARM,
        "draws": DRAWS,
        "null_draws": NULL_DRAWS,
        "seed": SEED,
        "endpoints": results,
    }
    path = OUTPUT / "campaign-retrospective.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    log("")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
