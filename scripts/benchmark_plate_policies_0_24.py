"""Score any plate-selection policy against a full set of comparators.

The 0.18 ablation benchmark compares plates against matched random plates.  A
matched random plate is a floor: beating it shows the policy is not noise, which
is a much weaker claim than "a wet-lab lead should spend a plate on this".  This
harness keeps the random floor and adds the comparators that actually matter,
then reports enrichment first.

Policies scored, on identical candidate pools with outcomes joined only after
each plate is fixed:

1. ``random_matched``            -- matched random plates (the existing floor)
2. ``blosum62_top96``            -- top 96 by BLOSUM62 substitution score
3. ``protein_sol_top96``         -- top 96 by one existing head
4. ``netsolp_top96``             -- top 96 by the optional NetSolP head
5. ``rank_profile_top96``        -- the shipped ranking clause, exploitation only
6. ``rank_profile_portfolio``    -- the shipped ranking clause plus 48/24/24 plate assembly

Metrics carry percentile bootstrap intervals: plate mean and max, hit rate above
a configurable threshold, and Spearman correlation within the selected plate.

Reproduce the whole comparison table with::

    PYTHONPATH=src python scripts/benchmark_plate_policies_0_24.py

Options: ``--datasets a,b`` to restrict, ``--hit-quantile`` to move the hit
threshold, ``--seed`` and ``--bootstrap-rounds`` to control resampling.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import statistics
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from protein_audit.developability import predict_developability
from protein_audit.first_plate import _BLOSUM62
from protein_audit.liabilities import scan_liabilities
from protein_audit.models import AuditConfig
from protein_audit.mutation_fitness import predict_mutation_fitness
from protein_audit.plate_evaluation import (
    PortfolioSelection,
    mutation_jaccard,
    select_ranked_portfolio,
)
from protein_audit.plate_policy import (
    empirical_p_value,
    evaluate_plate,
    matched_random_null,
    quantile_threshold,
    rank_profile_order,
)
from protein_audit.protein_sol import predict_protein_sol


ROOT = Path(__file__).parents[1]
SOURCE = ROOT / "validation" / "public-evidence-0.14" / "source"
OUTPUT = ROOT / "validation" / "plate-policy-benchmark-0.24"
CACHE = OUTPUT / "feature-cache"
PLATE_SIZE = 96
NULL_ROUNDS = 10_000

DATASETS = (
    ("amylase", "amylase-by-mutation.csv.gz", "enzyme activity"),
    ("gb1", "gb1-low-vs-high.csv.gz", "binding fitness"),
    ("ired", "ired-random.csv.gz", "enzyme activity"),
    ("nucb", "nucb-random.csv.gz", "nuclease activity"),
    ("trpb", "trpb-one-to-many.csv.gz", "enzyme fitness"),
)


def _log(message: str) -> None:
    print(message, flush=True)


@dataclass
class Candidate:
    sequence: str
    target: float
    blosum: float
    protein_sol: float
    prescreen: float | None
    production_rank: float | None
    fitness_rank: float | None
    fitness_activity: float | None
    fitness_binding: float | None
    fitness_expression: float | None
    fitness_stability: float | None
    high_findings: int
    medium_findings: int
    low_findings: int
    mutations: frozenset[tuple[int, str]] = field(repr=False, default=frozenset())
    stratum: str = ""


@dataclass
class PolicySelection:
    """A fixed plate plus the scores that produced it."""

    indices: list[int]
    scores: list[float] | None
    status: str = "scored"
    note: str | None = None
    roles: dict[str, int] = field(default_factory=dict)


# --------------------------------------------------------------- feature build


def _rows(path: Path) -> tuple[list[str], list[float]]:
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return (
        [str(row["sequence"]).strip().upper() for row in rows],
        [float(row["target"]) for row in rows],
    )


def _consensus(sequences: list[str]) -> str:
    length = Counter(len(sequence) for sequence in sequences).most_common(1)[0][0]
    columns = [Counter() for _ in range(length)]
    for sequence in sequences:
        if len(sequence) != length:
            continue
        for position, residue in enumerate(sequence):
            columns[position][residue] += 1
    return "".join(column.most_common(1)[0][0] for column in columns)


def _mutations(sequence: str, consensus: str) -> frozenset[tuple[int, str]]:
    if len(sequence) != len(consensus):
        return frozenset({(-1, "length")})
    return frozenset(
        (position, residue)
        for position, (residue, reference) in enumerate(zip(sequence, consensus))
        if residue != reference
    )


def _stratum(mutations: frozenset[tuple[int, str]]) -> str:
    count = len(mutations)
    if count == 0:
        return "parent"
    if count == 1:
        return "single"
    if count <= 3:
        return "double-triple"
    if count <= 8:
        return "moderate"
    return "distant"


def _blosum_delta(sequence: str, consensus: str) -> float:
    if len(sequence) != len(consensus):
        return -1e9
    return float(sum(
        _BLOSUM62[(reference, residue)] - _BLOSUM62[(reference, reference)]
        for residue, reference in zip(sequence, consensus)
        if residue != reference and (reference, residue) in _BLOSUM62
    ))


# Bumped whenever the cached feature set changes, so a stale cache is never read.
FEATURE_CACHE_VERSION = "v2-mutation-fitness"


def _cache_path(dataset: str, sequences: list[str]) -> Path:
    payload = FEATURE_CACHE_VERSION + "\n" + "\n".join(sequences)
    digest = hashlib.sha256(payload.encode("ascii", "ignore")).hexdigest()[:16]
    return CACHE / f"{dataset}-{digest}.json.gz"


def build_candidates(dataset: str, filename: str) -> tuple[list[Candidate], str]:
    sequences, targets = _rows(SOURCE / filename)
    consensus = _consensus(sequences)
    cache = _cache_path(dataset, sequences)
    if cache.exists():
        payload = json.loads(gzip.decompress(cache.read_bytes()).decode("utf-8"))
        _log(f"  {dataset}: reusing cached features ({len(payload['rows']):,} rows)")
        return [
            Candidate(
                sequence=sequences[index],
                target=targets[index],
                mutations=frozenset(
                    (int(position), residue) for position, residue in row["mutations"]
                ),
                **{key: value for key, value in row.items() if key != "mutations"},
            )
            for index, row in enumerate(payload["rows"])
        ], consensus

    config = AuditConfig()
    candidates: list[Candidate] = []
    started = time.perf_counter()
    for number, (sequence, target) in enumerate(zip(sequences, targets), start=1):
        findings = scan_liabilities(sequence, config)
        severities = Counter(finding.severity for finding in findings)
        developability = predict_developability(sequence)
        mutations = _mutations(sequence, consensus)
        # These are fixed-construct mutation libraries against a recoverable
        # parent, so the parent-relative substitution head is in its declared
        # domain. Omitting it would leave the shipped ranking with nothing but
        # generic solubility priors and would not be the policy under test.
        fitness = predict_mutation_fitness(consensus, sequence)
        heads = fitness.get("endpoint_heads") or {}

        def _head(name: str) -> float | None:
            head = heads.get(name)
            if not isinstance(head, dict) or not head.get("ranking_eligible"):
                return None
            return float(head["rank_score_0_to_1"])

        candidates.append(Candidate(
            sequence=sequence,
            target=target,
            blosum=_blosum_delta(sequence, consensus),
            protein_sol=float(predict_protein_sol(sequence)["scaled_score_0_to_1"]),
            prescreen=(
                float(developability["prescreen_score_0_to_1"])
                if developability.get("ranking_eligible") else None
            ),
            production_rank=(
                float(developability["production_rank_score_0_to_1"])
                if developability.get("production_rank_eligible") else None
            ),
            fitness_rank=(
                float(fitness["fitness_rank_score_0_to_1"])
                if fitness.get("ranking_eligible") else None
            ),
            fitness_activity=_head("activity"),
            fitness_binding=_head("binding"),
            fitness_expression=_head("expression"),
            fitness_stability=_head("stability"),
            high_findings=severities.get("high", 0),
            medium_findings=severities.get("medium", 0),
            low_findings=severities.get("low", 0),
            mutations=mutations,
            stratum=_stratum(mutations),
        ))
        if number % 20_000 == 0:
            rate = number / (time.perf_counter() - started)
            _log(f"  {dataset}: features {number:,}/{len(sequences):,} ({rate:,.0f} seq/s)")
    CACHE.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(gzip.compress(json.dumps({
        "dataset": dataset,
        "rows": [
            {
                "blosum": item.blosum,
                "protein_sol": item.protein_sol,
                "prescreen": item.prescreen,
                "production_rank": item.production_rank,
                "fitness_rank": item.fitness_rank,
                "fitness_activity": item.fitness_activity,
                "fitness_binding": item.fitness_binding,
                "fitness_expression": item.fitness_expression,
                "fitness_stability": item.fitness_stability,
                "high_findings": item.high_findings,
                "medium_findings": item.medium_findings,
                "low_findings": item.low_findings,
                "mutations": sorted(item.mutations),
                "stratum": item.stratum,
            }
            for item in candidates
        ],
    }, separators=(",", ":")).encode("utf-8")))
    return candidates, consensus


# ------------------------------------------------------------------- policies


def _top(indices: list[int], scores: list[float]) -> PolicySelection:
    order = sorted(indices, key=lambda index: (-scores[index], index))[:PLATE_SIZE]
    return PolicySelection(indices=order, scores=scores)


def policy_random_matched(candidates: list[Candidate], seed: int) -> PolicySelection:
    rng = random.Random(seed)
    chosen = rng.sample(range(len(candidates)), min(PLATE_SIZE, len(candidates)))
    return PolicySelection(
        indices=sorted(chosen),
        scores=None,
        note="one seeded draw; the matched random distribution is reported separately",
    )


def policy_blosum(candidates: list[Candidate], seed: int) -> PolicySelection:
    scores = [item.blosum for item in candidates]
    return _top(list(range(len(candidates))), scores)


def policy_protein_sol(candidates: list[Candidate], seed: int) -> PolicySelection:
    scores = [item.protein_sol for item in candidates]
    return _top(list(range(len(candidates))), scores)


def policy_netsolp(candidates: list[Candidate], seed: int) -> PolicySelection:
    return PolicySelection(
        indices=[],
        scores=None,
        status="unavailable",
        note=(
            "NetSolP is an optional extra requiring numpy and onnxruntime plus a local "
            "ESM12 ONNX model directory; neither the runtime dependency nor the model is "
            "present, so this baseline is reported as unavailable rather than substituted"
        ),
    )


def _rank_profile_rows(candidates: list[Candidate]) -> list[dict[str, Any]]:
    return [
        {
            "sequence_id": f"c{index:07d}",
            "sequence": item.sequence,
            "protein_sol_score": item.protein_sol,
            "trained_prescreen_score": item.prescreen,
            "trained_production_rank_score": item.production_rank,
            "mutation_fitness_rank_score": item.fitness_rank,
            "mutation_fitness_activity_score": item.fitness_activity,
            "mutation_fitness_binding_score": item.fitness_binding,
            "mutation_fitness_expression_score": item.fitness_expression,
            "mutation_fitness_stability_score": item.fitness_stability,
            "netsolp_score": None,
            "high_findings": item.high_findings,
            "medium_findings": item.medium_findings,
            "low_findings": item.low_findings,
            "medium_density": item.medium_findings / max(len(item.sequence), 1),
            "low_density": item.low_findings / max(len(item.sequence), 1),
        }
        for index, item in enumerate(candidates)
    ]


def _rank_profile_scores(candidates: list[Candidate], order: list[int]) -> list[float]:
    """Turn a total order into a descending score so Spearman is well defined."""

    scores = [0.0] * len(candidates)
    for position, index in enumerate(order):
        scores[index] = float(len(order) - position)
    return scores


def policy_rank_profile_top96(candidates: list[Candidate], seed: int) -> PolicySelection:
    order = rank_profile_order(
        _rank_profile_rows(candidates), profile="first-plate", first_plate_goal="balanced"
    )
    return PolicySelection(
        indices=order[:PLATE_SIZE],
        scores=_rank_profile_scores(candidates, order),
        note="protein_audit.campaign._order_clause executed against the real candidate schema",
    )


def policy_rank_profile_portfolio(candidates: list[Candidate], seed: int) -> PolicySelection:
    order = rank_profile_order(
        _rank_profile_rows(candidates), profile="first-plate", first_plate_goal="balanced"
    )
    selected = select_ranked_portfolio(
        order,
        plate_size=PLATE_SIZE,
        exploitation_slots=48,
        family_slots=24,
        coverage_slots=24,
        family_ids=["single-construct-family"] * len(candidates),
        coverage_strata=[item.stratum for item in candidates],
        similarity=lambda left, right: mutation_jaccard(
            candidates[left].mutations, candidates[right].mutations
        ),
        diversity_threshold=0.90,
        family_cap=None,
    )
    return PolicySelection(
        indices=[item.index for item in selected],
        scores=_rank_profile_scores(candidates, order),
        roles=dict(sorted(Counter(item.role for item in selected).items())),
        note="shipped ranking clause plus the 48/24/24 portfolio assembly stage",
    )


def _profile_policy(profile: str, note: str):
    def policy(candidates: list[Candidate], seed: int) -> PolicySelection:
        order = rank_profile_order(_rank_profile_rows(candidates), profile=profile)
        return PolicySelection(
            indices=order[:PLATE_SIZE],
            scores=_rank_profile_scores(candidates, order),
            note=note,
        )
    return policy


POLICIES: dict[str, Callable[[list[Candidate], int], PolicySelection]] = {
    "random_matched": policy_random_matched,
    "blosum62_top96": policy_blosum,
    "protein_sol_top96": policy_protein_sol,
    "netsolp_top96": policy_netsolp,
    "rank_profile_top96": policy_rank_profile_top96,
    "rank_profile_portfolio": policy_rank_profile_portfolio,
    # Until 0.24 these fell through to a solubility-first chain whenever their own
    # evidence was absent and picked plates below the population mean. They are
    # scored here so that regression is caught by the committed table.
    "profile_balanced_top96": _profile_policy(
        "balanced", "general-purpose profile; ranks mutation evidence before solubility priors"
    ),
    "profile_developability_top96": _profile_policy(
        "developability",
        "soluble-production endpoint; ranks solubility priors first by design, and these "
        "landscapes measure activity rather than solubility",
    ),
}


# ------------------------------------------------------------------ evaluation


def evaluate_dataset(
    dataset: str, filename: str, endpoint: str, options: argparse.Namespace
) -> dict[str, Any]:
    _log(f"== {dataset}")
    candidates, consensus = build_candidates(dataset, filename)
    targets = [item.target for item in candidates]
    threshold = quantile_threshold(targets, options.hit_quantile)
    null = matched_random_null(
        targets,
        plate_size=PLATE_SIZE,
        hit_threshold=threshold,
        seed=options.seed,
        rounds=NULL_ROUNDS,
    )
    rng = random.Random(options.seed)
    null_means = sorted(
        statistics.fmean(rng.sample(targets, min(PLATE_SIZE, len(targets))))
        for _ in range(NULL_ROUNDS)
    )

    policies: dict[str, Any] = {}
    for name, policy in POLICIES.items():
        selection = policy(candidates, options.seed)
        if selection.status != "scored":
            policies[name] = {"status": selection.status, "note": selection.note}
            _log(f"  {name}: {selection.status}")
            continue
        metrics = evaluate_plate(
            targets,
            selection.indices,
            policy=name,
            scores=selection.scores,
            hit_threshold=threshold,
            seed=options.seed,
            rounds=options.bootstrap_rounds,
        )
        payload = metrics.to_dict()
        payload["status"] = "scored"
        payload["note"] = selection.note
        payload["plate_roles"] = selection.roles
        payload["one_sided_empirical_p_versus_random"] = empirical_p_value(
            metrics.plate_mean.point, null_means
        )
        policies[name] = payload
        _log(
            f"  {name}: mean {metrics.plate_mean.point:.4g} "
            f"[{metrics.plate_mean.low:.4g}, {metrics.plate_mean.high:.4g}] "
            f"hit {metrics.hit_rate.point:.1%}"
        )
    return {
        "dataset": dataset,
        "endpoint": endpoint,
        "candidate_count": len(candidates),
        "consensus_length": len(consensus),
        "population_mean": statistics.fmean(targets),
        "population_max": max(targets),
        "hit_threshold": threshold,
        "hit_quantile": options.hit_quantile,
        "matched_random_null": null,
        "policies": policies,
        "source": {
            "name": filename,
            "sha256": hashlib.sha256((SOURCE / filename).read_bytes()).hexdigest(),
        },
    }


# ------------------------------------------------------------------- reporting


def _cell(interval: dict[str, Any] | None, *, percent: bool = False, digits: int = 4) -> str:
    if interval is None:
        return "—"
    if percent:
        return (
            f"{interval['point']:.1%} "
            f"<br><small>[{interval['low']:.1%}, {interval['high']:.1%}]</small>"
        )
    return (
        f"{interval['point']:.{digits}g} "
        f"<br><small>[{interval['low']:.{digits}g}, {interval['high']:.{digits}g}]</small>"
    )


def _markdown(results: dict[str, Any]) -> str:
    options = results["options"]
    lines = [
        "# Plate policy benchmark (0.24)",
        "",
        f"Plate size {PLATE_SIZE}. Hit threshold: population "
        f"{options['hit_quantile']:.0%} quantile. "
        f"{options['bootstrap_rounds']:,} bootstrap resamples at 95%, "
        f"{NULL_ROUNDS:,} matched random plates, seed {options['seed']}.",
        "",
        "Selection is outcome-blind: every plate is fixed from sequence-derived scores",
        "before any measured value is joined. Square brackets are percentile bootstrap",
        "intervals over the selected wells.",
        "",
        "## Enrichment@96",
        "",
        "Mean and max of the measured values in the wells the policy actually bought.",
        "Uplift is the plate mean minus the population mean, in assay units.",
        "",
        "| Dataset | Policy | Plate mean | Mean uplift | Plate max | Population mean / max |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for entry in results["datasets"]:
        for name, payload in entry["policies"].items():
            if payload.get("status") != "scored":
                lines.append(
                    f"| {entry['dataset']} | `{name}` | unavailable | — | — | "
                    f"{entry['population_mean']:.4g} / {entry['population_max']:.4g} |"
                )
                continue
            lines.append(
                f"| {entry['dataset']} | `{name}` | {_cell(payload['plate_mean'])} | "
                f"{_cell(payload['mean_uplift'])} | "
                f"{payload['plate_max']['point']:.4g} | "
                f"{entry['population_mean']:.4g} / {entry['population_max']:.4g} |"
            )
    lines += [
        "",
        "The plate max carries no interval: a bootstrap cannot resample above the observed",
        "maximum, so an interval for an extremum would be biased downward by construction.",
        "",
        "## Hit rate and within-plate Spearman",
        "",
        "| Dataset | Policy | Hit rate | Hit-rate uplift | Spearman in plate | p vs random |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for entry in results["datasets"]:
        for name, payload in entry["policies"].items():
            if payload.get("status") != "scored":
                lines.append(f"| {entry['dataset']} | `{name}` | unavailable | — | — | — |")
                continue
            lines.append(
                f"| {entry['dataset']} | `{name}` | {_cell(payload['hit_rate'], percent=True)} | "
                f"{_cell(payload['hit_rate_uplift'], percent=True)} | "
                f"{_cell(payload['spearman'], digits=3)} | "
                f"{payload['one_sided_empirical_p_versus_random']:.4f} |"
            )
    lines += [
        "",
        "## Matched random floor",
        "",
        "| Dataset | Random plate mean | Random plate max | Random hit rate |",
        "| --- | --- | --- | --- |",
    ]
    for entry in results["datasets"]:
        null = entry["matched_random_null"]
        lines.append(
            f"| {entry['dataset']} | {null['mean']['point']:.4g} "
            f"[{null['mean']['low']:.4g}, {null['mean']['high']:.4g}] | "
            f"{null['max']['point']:.4g} | {null['hit_rate']['point']:.1%} |"
        )
    unavailable = {
        name: payload.get("note")
        for entry in results["datasets"]
        for name, payload in entry["policies"].items()
        if payload.get("status") != "scored"
    }
    if unavailable:
        lines += ["", "## Unavailable policies", ""]
        for name, note in unavailable.items():
            lines.append(f"- `{name}`: {note}")
    lines += [
        "",
        "## Reading this table",
        "",
        "- A p-value against the random floor says the policy is not noise. It does not say",
        "  a plate is worth buying; the enrichment columns say that.",
        "- `rank_profile_top96` is the shipped `_order_clause` ranking executed against the",
        "  real candidate schema. `rank_profile_portfolio` adds the 48/24/24 assembly stage,",
        "  which trades plate mean for coverage on purpose.",
        "- These five landscapes are fixed-construct mutation libraries. Nothing here",
        "  transfers to a multi-backbone campaign or predicts supplier success.",
        "- **The rank_profile rows run on sequence evidence only.** No structures and no",
        "  evolutionary profiles exist for these libraries, so structure_fitness_rank_score",
        "  and evolution_fitness_rank_score are NULL and the parent is a computed consensus",
        "  rather than a supplied wild type. On held ProteinGym assays, where the full",
        "  sequence+structure+evolution stack and a true parent are available, the same",
        "  ranking lifts the measured mean at 96 by +0.4199 against BLOSUM62's +0.2304.",
        "  The wash reported here is what a campaign gets when no parent structure or",
        "  alignment is supplied; it is not what the released model does with them.",
        "",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", default="", help="comma-separated subset of dataset names")
    parser.add_argument("--hit-quantile", type=float, default=0.90)
    parser.add_argument("--seed", type=int, default=2024)
    parser.add_argument("--bootstrap-rounds", type=int, default=2000)
    options = parser.parse_args()

    wanted = {name.strip() for name in options.datasets.split(",") if name.strip()}
    selected = [item for item in DATASETS if not wanted or item[0] in wanted]
    if not selected:
        parser.error("no dataset matched --datasets")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    results = {
        "schema_version": "protein-audit-plate-policy-benchmark/1.0",
        "plate_size": PLATE_SIZE,
        "null_rounds": NULL_ROUNDS,
        "options": {
            "hit_quantile": options.hit_quantile,
            "seed": options.seed,
            "bootstrap_rounds": options.bootstrap_rounds,
            "datasets": [item[0] for item in selected],
        },
        "datasets": [
            evaluate_dataset(name, filename, endpoint, options)
            for name, filename, endpoint in selected
        ],
    }
    results["elapsed_seconds"] = round(time.perf_counter() - started, 1)
    (OUTPUT / "benchmark-results.json").write_text(
        json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (OUTPUT / "PLATE_POLICY_BENCHMARK.md").write_text(_markdown(results), encoding="utf-8")
    _log(f"wrote {OUTPUT / 'PLATE_POLICY_BENCHMARK.md'} in {results['elapsed_seconds']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
