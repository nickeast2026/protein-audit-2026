"""Leakage-safe baselines and ablations for first-plate selection.

This script contains two deliberately separate evaluations:

1. cold-start selection over complete measured landscapes, where selectors see
   candidate sequences only and outcomes are joined after each plate is fixed;
2. warm-start prediction on publisher train/test splits, compared only with
   published FLIP/FLIP2 results for the exact same split.

The measured TAPE/Rocklin miniprotein test collection is used for family-slot and
family-cap ablations because the five fixed-construct landscapes each contain one
mutation family and therefore cannot identify those effects.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import os
import random
import re
import statistics
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

from protein_audit.developability import _as_float32, _head_prediction, _load_model
from protein_audit.first_plate import _BLOSUM62
from protein_audit.plate_evaluation import (
    PortfolioSelection,
    mutation_jaccard,
    select_ranked_portfolio,
)
from protein_audit.protein_sol import predict_protein_sol
from protein_audit.stability import stability_features


ROOT = Path(__file__).parents[1]
PUBLIC = ROOT / "validation" / "public-evidence-0.14"
SOURCE = PUBLIC / "source"
MODELS = PUBLIC / "models"
OUTPUT = ROOT / "validation" / os.environ.get(
    "PROTEIN_AUDIT_BENCHMARK_OUTPUT", "baseline-ablation-0.18"
)
PACKAGE_VERSION = os.environ.get("PROTEIN_AUDIT_BENCHMARK_VERSION", "0.18.0")
MINIPROTEIN = ROOT / "validation" / "first-plate-0.15" / "miniprotein-end-to-end"
MINIPROTEIN_SOURCE = (
    ROOT / "validation" / "design-tolerance-benchmark" / "source" / "stability" /
    "stability_test.json"
)
PLATE_SIZE = 96
RANDOM_ROUNDS = 10_000
CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
HYDROPHOBIC = frozenset("AVILMFWY")

DATASETS = (
    ("amylase", "amylase-by-mutation.csv.gz", "enzyme activity"),
    ("gb1", "gb1-low-vs-high.csv.gz", "binding fitness"),
    ("ired", "ired-random.csv.gz", "enzyme activity"),
    ("nucb", "nucb-random.csv.gz", "nuclease activity"),
    ("trpb", "trpb-one-to-many.csv.gz", "enzyme fitness"),
)


@dataclass(slots=True)
class SequenceFeatures:
    sequence: str
    mutations: frozenset[tuple[int, str]]
    blosum: float
    protein_sol: float
    empirical_score: float | None
    empirical_support: str
    medium_findings: int
    low_findings: int
    stratum: str
    stable_hash: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _rows(path: Path) -> tuple[list[str], list[float]]:
    sequences: list[str] = []
    targets: list[float] = []
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sequence = "".join(str(row["sequence"]).split()).upper()
            if sequence and not set(sequence) - CANONICAL:
                sequences.append(sequence)
                targets.append(float(row["target"]))
    return sequences, targets


def _consensus(sequences: Iterable[str]) -> str:
    values = list(sequences)
    if not values:
        raise ValueError("cannot derive consensus from an empty collection")
    length = len(values[0])
    if any(len(sequence) != length for sequence in values):
        raise ValueError("mutation landscape contains mixed sequence lengths")
    columns = [Counter() for _ in range(length)]
    for sequence in values:
        for index, residue in enumerate(sequence):
            columns[index][residue] += 1
    return "".join(
        sorted(column.items(), key=lambda item: (-item[1], item[0]))[0][0]
        for column in columns
    )


def _mutations(sequence: str, consensus: str) -> frozenset[tuple[int, str]]:
    return frozenset(
        (index, residue)
        for index, (residue, reference) in enumerate(zip(sequence, consensus, strict=True))
        if residue != reference
    )


def _distance_bin(distance: int) -> str:
    if distance <= 2:
        return str(distance)
    if distance <= 4:
        return "3-4"
    if distance <= 8:
        return "5-8"
    return "9+"


def _coverage_stratum(mutations: frozenset[tuple[int, str]], length: int) -> str:
    chemistry: Counter[str] = Counter()
    regions: Counter[str] = Counter()
    for position, residue in mutations:
        if residue in "AVILMFWY":
            chemistry["hydrophobic"] += 1
        elif residue in "STNQ":
            chemistry["polar"] += 1
        elif residue in "KRH":
            chemistry["positive"] += 1
        elif residue in "DE":
            chemistry["negative"] += 1
        else:
            chemistry["special"] += 1
        regions[("N", "M", "C")[min(2, 3 * position // max(length, 1))]] += 1
    return "|".join((
        _distance_bin(len(mutations)),
        "".join(f"{name}{regions[name]}" for name in ("N", "M", "C") if regions[name]) or "none",
        ",".join(f"{name}:{chemistry[name]}" for name in sorted(chemistry)) or "none",
    ))


def _merged_window_count(flags: list[int], window: int) -> int:
    if not flags:
        return 0
    count = 1
    end = flags[0] + window
    for start in flags[1:]:
        if start <= end:
            end = max(end, start + window)
        else:
            count += 1
            end = start + window
    return count


def _liability_counts(sequence: str) -> tuple[int, int]:
    """Return the production sequence-rule medium/low finding counts.

    The implementation is equivalent for canonical, unmasked raw sequences but
    uses incremental windows so the 305k-sequence benchmark remains tractable.
    No sequence-only liability rule currently emits a high-severity finding.
    """

    medium = len(re.findall("NG", sequence))
    medium += len(re.findall("DG", sequence))
    medium += len(re.findall(r"N[^P][ST]", sequence))
    medium += int(sequence.count("C") % 2 == 1)
    if len(sequence) >= 9:
        hydrophobic = sum(residue in HYDROPHOBIC for residue in sequence[:9])
        flags = [0] if hydrophobic >= 7 else []
        for start in range(1, len(sequence) - 8):
            hydrophobic += int(sequence[start + 8] in HYDROPHOBIC)
            hydrophobic -= int(sequence[start - 1] in HYDROPHOBIC)
            if hydrophobic >= 7:
                flags.append(start)
        medium += _merged_window_count(flags, 9)

    low = len(re.findall(r"N[ST]", sequence))
    low += len(re.findall(r"D[ST]", sequence))
    low += len(re.findall("DP", sequence))
    low += sequence.count("M") + sequence.count("W")
    low += int(sequence[0] in "QE")
    low += len(re.findall(r"(.)\1{4,}", sequence))
    low += len(re.findall(r"[KR]{4,}", sequence))
    if len(sequence) >= 12:
        counts = Counter(sequence[:12])
        contribution = [0.0] * 13
        for count in range(1, 13):
            contribution[count] = count * math.log2(count)
        entropy = math.log2(12) - sum(contribution[value] for value in counts.values()) / 12
        flags = [0] if entropy < 2.0 else []
        for start in range(1, len(sequence) - 11):
            leaving, entering = sequence[start - 1], sequence[start + 11]
            before = counts[leaving]
            counts[leaving] -= 1
            if counts[leaving] == 0:
                del counts[leaving]
            after = counts.get(entering, 0)
            counts[entering] = after + 1
            entropy += (contribution[before] - contribution[before - 1]) / 12
            entropy -= (contribution[after + 1] - contribution[after]) / 12
            if entropy < 2.0:
                flags.append(start)
        low += _merged_window_count(flags, 12)
    return medium, low


def _sequence_features(sequences: list[str], consensus: str, dataset: str) -> list[SequenceFeatures]:
    model = _load_model()
    soluble_head = model["heads"]["soluble_expression"]
    result: list[SequenceFeatures] = []
    started = time.perf_counter()
    for number, sequence in enumerate(sequences, start=1):
        mutations = _mutations(sequence, consensus)
        blosum = float(sum(
            _BLOSUM62[(consensus[position], residue)]
            - _BLOSUM62[(consensus[position], consensus[position])]
            for position, residue in mutations
        ))
        protein_sol = float(predict_protein_sol(sequence)["scaled_score_0_to_1"])
        feature_values = [_as_float32(value) for value in stability_features(sequence)]
        empirical = _head_prediction(feature_values, len(sequence), soluble_head)
        empirical_score = (
            float(empirical["training_percentile_0_to_1"])
            if empirical["ranking_eligible"] else None
        )
        medium, low = _liability_counts(sequence)
        result.append(SequenceFeatures(
            sequence=sequence,
            mutations=mutations,
            blosum=blosum,
            protein_sol=protein_sol,
            empirical_score=empirical_score,
            empirical_support=str(empirical["support"]),
            medium_findings=medium,
            low_findings=low,
            stratum=_coverage_stratum(mutations, len(consensus)),
            stable_hash=hashlib.sha256(sequence.encode("ascii")).hexdigest(),
        ))
        if number % 25_000 == 0:
            print(
                f"{dataset}: features {number:,}/{len(sequences):,} "
                f"({number / (time.perf_counter() - started):,.0f} seq/s)",
                flush=True,
            )
    return result


def _random_null(population: list[float], seed: int) -> list[float]:
    rng = random.Random(seed)
    return sorted(
        statistics.fmean(rng.sample(population, min(PLATE_SIZE, len(population))))
        for _ in range(RANDOM_ROUNDS)
    )


def _selection_stats(
    population: list[float], selected_indices: list[int], random_means: list[float]
) -> dict[str, Any]:
    selected = [population[index] for index in selected_indices]
    if not selected:
        return {"selected_count": 0, "selected_mean": None}
    mean = statistics.fmean(selected)
    population_mean = statistics.fmean(population)
    population_std = statistics.pstdev(population)
    threshold = sorted(population)[math.ceil(0.75 * len(population)) - 1]
    return {
        "selected_count": len(selected),
        "selected_mean": mean,
        "population_mean": population_mean,
        "random_mean": statistics.fmean(random_means),
        "random_95pct": [random_means[250], random_means[9749]],
        "one_sided_empirical_p": (
            (1 + sum(value >= mean for value in random_means)) / (RANDOM_ROUNDS + 1)
        ),
        "standardized_mean_uplift": (
            (mean - population_mean) / population_std if population_std else None
        ),
        "top_quartile_fraction": sum(value >= threshold for value in selected) / len(selected),
    }


def _diversity_stats(features: list[SequenceFeatures], indices: list[int]) -> dict[str, Any]:
    similarities = [
        mutation_jaccard(features[left].mutations, features[right].mutations)
        for offset, left in enumerate(indices)
        for right in indices[offset + 1:]
    ]
    return {
        "unique_mutation_positions": len({
            position for index in indices for position, _ in features[index].mutations
        }),
        "unique_mutation_tokens": len({
            token for index in indices for token in features[index].mutations
        }),
        "mean_mutation_count": statistics.fmean(
            len(features[index].mutations) for index in indices
        ) if indices else None,
        "median_pairwise_mutation_jaccard": statistics.median(similarities) if similarities else None,
        "maximum_pairwise_mutation_jaccard": max(similarities, default=None),
    }


def _portfolio(
    order: list[int], features: list[SequenceFeatures], *,
    exploitation: int, family: int, coverage: int,
    diversity: bool = True, eligible: list[bool] | None = None,
) -> list[PortfolioSelection]:
    return select_ranked_portfolio(
        order,
        plate_size=PLATE_SIZE,
        exploitation_slots=exploitation,
        family_slots=family,
        coverage_slots=coverage,
        family_ids=["single-mutation-family"] * len(features),
        coverage_strata=[item.stratum for item in features],
        similarity=lambda left, right: mutation_jaccard(
            features[left].mutations, features[right].mutations
        ),
        diversity_threshold=0.90 if diversity else None,
        family_cap=None,
        eligible=eligible,
    )


def _evaluate_cold_dataset(
    dataset: str, filename: str, endpoint: str, number: int,
    selection_rows: list[dict[str, Any]],
) -> dict[str, Any]:
    path = SOURCE / filename
    sequences, targets = _rows(path)
    consensus = _consensus(sequences)
    identity = statistics.fmean(
        sum(left == right for left, right in zip(sequence, consensus, strict=True)) / len(consensus)
        for sequence in sequences[:500]
    )
    if identity < 0.70:
        raise ValueError(f"{dataset} was not a fixed-construct mutation landscape")
    print(f"{dataset}: computing sequence-only features for {len(sequences):,} candidates", flush=True)
    features = _sequence_features(sequences, consensus, dataset)
    indices = list(range(len(features)))
    random_means = _random_null(targets, 1800 + number)

    blosum_order = sorted(indices, key=lambda index: (-features[index].blosum, index))
    protein_sol_order = sorted(indices, key=lambda index: (-features[index].protein_sol, index))
    empirical_order = sorted(indices, key=lambda index: (
        features[index].empirical_score is None,
        -(features[index].empirical_score or 0.0),
        index,
    ))
    v017_developability_first_order = sorted(indices, key=lambda index: (
        features[index].empirical_score is None,
        -(features[index].empirical_score or 0.0),
        -features[index].blosum,
        features[index].medium_findings / len(features[index].sequence),
        features[index].low_findings / len(features[index].sequence),
        -features[index].protein_sol,
        index,
    ))
    revised_order = sorted(indices, key=lambda index: (
        -features[index].blosum,
        features[index].empirical_score is None,
        -(features[index].empirical_score or 0.0),
        features[index].medium_findings / len(features[index].sequence),
        features[index].low_findings / len(features[index].sequence),
        -features[index].protein_sol,
        index,
    ))
    revised_no_empirical_order = sorted(indices, key=lambda index: (
        -features[index].blosum,
        features[index].medium_findings / len(features[index].sequence),
        features[index].low_findings / len(features[index].sequence),
        -features[index].protein_sol,
        index,
    ))
    current_no_solubility_order = sorted(indices, key=lambda index: (
        -features[index].blosum,
        features[index].medium_findings / len(features[index].sequence),
        features[index].low_findings / len(features[index].sequence),
        index,
    ))
    revised_no_liability_order = sorted(indices, key=lambda index: (
        -features[index].blosum,
        features[index].empirical_score is None,
        -(features[index].empirical_score or 0.0),
        -features[index].protein_sol,
        index,
    ))
    hash_order = sorted(indices, key=lambda index: (features[index].stable_hash, index))
    strict_medium_eligible = [item.medium_findings == 0 for item in features]

    selections: dict[str, list[PortfolioSelection]] = {
        "blosum_alone": [PortfolioSelection(index, "top-ranked") for index in blosum_order[:PLATE_SIZE]],
        "protein_sol_alone": [PortfolioSelection(index, "top-ranked") for index in protein_sol_order[:PLATE_SIZE]],
        "empirical_prescreen_without_diversity": [
            PortfolioSelection(index, "top-ranked") for index in empirical_order[:PLATE_SIZE]
        ],
        "diversity_without_empirical_ranking": _portfolio(
            hash_order, features, exploitation=0, family=0, coverage=PLATE_SIZE
        ),
        "legacy_blosum_protein_sol_portfolio": _portfolio(
            blosum_order, features, exploitation=48, family=24, coverage=24
        ),
        "v0_17_developability_first_48_24_24": _portfolio(
            v017_developability_first_order, features, exploitation=48, family=24, coverage=24
        ),
        "v0_18_specificity_first_48_24_24": _portfolio(
            revised_order, features, exploitation=48, family=24, coverage=24
        ),
        "v0_19_adaptive_activity_77_0_19": _portfolio(
            revised_order, features, exploitation=77, family=0, coverage=19
        ),
        "ablate_trained_prescreen": _portfolio(
            revised_no_empirical_order, features, exploitation=48, family=24, coverage=24
        ),
        "ablate_all_solubility_prescreens": _portfolio(
            current_no_solubility_order, features, exploitation=48, family=24, coverage=24
        ),
        "ablate_mutation_space_diversity": _portfolio(
            revised_order, features, exploitation=48, family=24, coverage=24, diversity=False
        ),
        "ablate_coverage_allocation": _portfolio(
            revised_order, features, exploitation=72, family=24, coverage=0
        ),
        "exploitation_only_96_0_0": _portfolio(
            revised_order, features, exploitation=96, family=0, coverage=0
        ),
        "allocation_48_0_48": _portfolio(
            revised_order, features, exploitation=48, family=0, coverage=48
        ),
        "ablate_liability_ordering": _portfolio(
            revised_no_liability_order, features, exploitation=48, family=24, coverage=24
        ),
        "strict_optional_medium_liability_gate": _portfolio(
            revised_order, features, exploitation=48, family=24, coverage=24,
            eligible=strict_medium_eligible,
        ),
    }

    methods: dict[str, Any] = {}
    for method, selected in selections.items():
        chosen = [item.index for item in selected]
        roles = Counter(item.role for item in selected)
        methods[method] = {
            "plate": _selection_stats(targets, chosen, random_means),
            "plate_roles": dict(sorted(roles.items())),
            "diversity": _diversity_stats(features, chosen),
        }
        for position, item in enumerate(selected, start=1):
            selection_rows.append({
                "collection": "cold-start-landscape",
                "dataset": dataset,
                "method": method,
                "selection_order": position,
                "plate_role": item.role,
                "candidate_index": item.index,
                "sequence_sha256": hashlib.sha256(
                    features[item.index].sequence.encode("ascii")
                ).hexdigest(),
                "experimental_target_opened_after_selection": targets[item.index],
            })
    result = {
        "dataset": dataset,
        "endpoint": endpoint,
        "candidate_count": len(sequences),
        "sequence_length": len(consensus),
        "sample_mean_identity_to_consensus": identity,
        "consensus_sha256": hashlib.sha256(consensus.encode("ascii")).hexdigest(),
        "rankable_empirical_count": sum(item.empirical_score is not None for item in features),
        "strict_medium_gate_eligible_count": sum(strict_medium_eligible),
        "high_severity_sequence_finding_count": 0,
        "random_plate_null": {
            "rounds": RANDOM_ROUNDS,
            "mean": statistics.fmean(random_means),
            "95pct": [random_means[250], random_means[9749]],
        },
        "methods": methods,
        "source": {"name": filename, "bytes": path.stat().st_size, "sha256": _sha256(path)},
    }
    print(
        f"{dataset}: revised {methods['v0_18_specificity_first_48_24_24']['plate']['selected_mean']:.4g}; "
        f"random {statistics.fmean(random_means):.4g}",
        flush=True,
    )
    return result


def _miniprotein_source_rows() -> list[dict[str, Any]]:
    return json.loads(MINIPROTEIN_SOURCE.read_text(encoding="utf-8"))


def _family_consensus(family_ids: list[str], sequences: list[str]) -> dict[str, str]:
    grouped: dict[str, list[str]] = {}
    for family, sequence in zip(family_ids, sequences, strict=True):
        grouped.setdefault(family, []).append(sequence)
    result: dict[str, str] = {}
    for family, sequences in grouped.items():
        result[family] = _consensus(sequences)
    return result


def _evaluate_family_ablation(selection_rows: list[dict[str, Any]]) -> dict[str, Any]:
    with (MINIPROTEIN / "ranked.csv").open(encoding="utf-8", newline="") as handle:
        rows = sorted(csv.DictReader(handle), key=lambda row: int(row["campaign_rank"]))
    source_rows = _miniprotein_source_rows()
    if len(rows) != len(source_rows):
        raise ValueError("miniprotein ranked rows do not match the retained test split")
    source_indices = [
        int(row["sequence_id"].rsplit("_", 1)[1]) - 1
        for row in rows
    ]
    if sorted(source_indices) != list(range(len(source_rows))):
        raise ValueError("miniprotein sequence identifiers do not form a complete source-row mapping")
    targets = [float(source_rows[index]["stability_score"][0]) for index in source_indices]
    family_ids = [row["sequence_family_id"] for row in rows]
    strata = [row["first_plate_stratum"] for row in rows]
    sequences = [str(source_rows[index]["primary"]) for index in source_indices]
    eligible = [row["eligible_for_purchase"].lower() == "true" for row in rows]
    consensus = _family_consensus(family_ids, sequences)
    mutation_sets = [
        _mutations(sequence, consensus[family])
        for sequence, family in zip(sequences, family_ids, strict=True)
    ]

    def similarity(left: int, right: int) -> float:
        if family_ids[left] == family_ids[right]:
            return mutation_jaccard(mutation_sets[left], mutation_sets[right])
        return 0.0

    ranked = list(range(len(rows)))
    stable_hash = sorted(
        ranked,
        key=lambda index: (hashlib.sha256(sequences[index].encode("ascii")).hexdigest(), index),
    )
    support_order = {"low": 0, "moderate": 1}

    def optional_float(value: str) -> float | None:
        text = str(value or "").strip()
        return float(text) if text else None

    coverage_order = sorted(ranked, key=lambda index: (
        optional_float(rows[index]["stability_validation_error_80"]) is None,
        -(optional_float(rows[index]["stability_validation_error_80"]) or 0.0),
        support_order.get(rows[index]["stability_support"], 2),
        -float(rows[index]["unknown_fraction"] or 0.0),
        int(rows[index]["campaign_rank"]),
    ))
    configurations = {
        "current_48_24_24_cap6": (ranked, 48, 24, 24, 0.90, 6),
        "v0_19_adaptive_balanced_55_17_24_cap6": (ranked, 55, 17, 24, 0.90, 6),
        "ablate_family_slots_72_0_24": (ranked, 72, 0, 24, 0.90, 6),
        "ablate_family_slots_without_cap": (ranked, 72, 0, 24, 0.90, None),
        "ablate_coverage_slots_72_24_0": (ranked, 72, 24, 0, 0.90, 6),
        "exploitation_only_96_0_0": (ranked, 96, 0, 0, 0.90, 6),
        "exploitation_only_without_cap": (ranked, 96, 0, 0, 0.90, None),
        "ablate_family_cap": (ranked, 48, 24, 24, 0.90, None),
        "family_cap_12": (ranked, 48, 24, 24, 0.90, 12),
        "ablate_mutation_space_diversity": (ranked, 48, 24, 24, None, 6),
        "diversity_without_empirical_ranking": (stable_hash, 48, 24, 24, 0.90, 6),
    }
    random_means = _random_null(targets, 2017)
    methods: dict[str, Any] = {}
    chosen_by_method: dict[str, set[str]] = {}
    for method, (order, exploitation, family, coverage, threshold, cap) in configurations.items():
        selected = select_ranked_portfolio(
            order,
            plate_size=PLATE_SIZE,
            exploitation_slots=exploitation,
            family_slots=family,
            coverage_slots=coverage,
            family_ids=family_ids,
            coverage_strata=strata,
            similarity=similarity,
            diversity_threshold=threshold,
            family_cap=cap,
            eligible=eligible,
            coverage_ranked_indices=coverage_order,
        )
        chosen = [item.index for item in selected]
        chosen_by_method[method] = {rows[index]["sequence_id"] for index in chosen}
        counts = Counter(family_ids[index] for index in chosen)
        fractions = [count / len(chosen) for count in counts.values()] if chosen else []
        methods[method] = {
            "plate": _selection_stats(targets, chosen, random_means),
            "plate_roles": dict(sorted(Counter(item.role for item in selected).items())),
            "selected_family_count": len(counts),
            "maximum_selected_from_one_family": max(counts.values(), default=0),
            "effective_family_count": (
                math.exp(-sum(fraction * math.log(fraction) for fraction in fractions))
                if fractions else 0.0
            ),
            "family_simpson_concentration": sum(fraction * fraction for fraction in fractions),
            "selected_family_counts": dict(sorted(counts.items())),
            "configuration": {
                "exploitation_slots": exploitation,
                "family_slots": family,
                "coverage_slots": coverage,
                "diversity_threshold": threshold,
                "family_cap": cap,
            },
        }
        for position, item in enumerate(selected, start=1):
            selection_rows.append({
                "collection": "mixed-family-miniprotein",
                "dataset": "tape-rocklin-test",
                "method": method,
                "selection_order": position,
                "plate_role": item.role,
                "candidate_index": item.index,
                "sequence_sha256": hashlib.sha256(sequences[item.index].encode("ascii")).hexdigest(),
                "experimental_target_opened_after_selection": targets[item.index],
            })
    with (MINIPROTEIN / "plate-96.csv").open(encoding="utf-8", newline="") as handle:
        retained_production_ids = {row["sequence_id"] for row in csv.DictReader(handle)}
    current_ids = chosen_by_method["current_48_24_24_cap6"]
    overlap = len(current_ids & retained_production_ids)
    if overlap != PLATE_SIZE or len(retained_production_ids) != PLATE_SIZE:
        raise AssertionError(
            f"standalone evaluator reproduced {overlap}/{PLATE_SIZE} retained production wells"
        )
    return {
        "dataset": "TAPE/Rocklin designed miniprotein official test split",
        "endpoint": "protease-resistance-derived stability score",
        "candidate_count": len(rows),
        "sequence_family_count": len(set(family_ids)),
        "selection_information": (
            "retained outcome-blind v0.15 empirical ranking and sequence-derived families; "
            "experimental test outcomes joined after each ablation plate was fixed"
        ),
        "production_equivalence": {
            "retained_plate_size": len(retained_production_ids),
            "standalone_plate_size": len(current_ids),
            "exact_sequence_id_overlap": overlap,
        },
        "methods": methods,
        "source": {
            "ranked_csv": {"bytes": (MINIPROTEIN / "ranked.csv").stat().st_size, "sha256": _sha256(MINIPROTEIN / "ranked.csv")},
            "retained_plate_csv": {"bytes": (MINIPROTEIN / "plate-96.csv").stat().st_size, "sha256": _sha256(MINIPROTEIN / "plate-96.csv")},
            "test_json": {"bytes": MINIPROTEIN_SOURCE.stat().st_size, "sha256": _sha256(MINIPROTEIN_SOURCE)},
        },
        "claim_limit": "short 43-50 residue designed proteins with one assay-specific model; not arbitrary de novo proteins",
    }


def _published_split_comparison() -> dict[str, Any]:
    local = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))
        for path in MODELS.glob("*.json")
    }
    manuscript = ROOT / "validation" / "baseline-ablation-0.18" / "source" / "FLIP2_manuscript.pdf"
    return {
        "metric": "Spearman correlation on the complete publisher test split",
        "comparisons": [
            {
                "dataset": "Amylase", "split": "by-mutation", "exact_split_match": True,
                "protein_audit_hashed_additive_pairwise": local["amylase"]["held_out_test_metrics"]["spearman"],
                "published": {
                    "ridge_one_hot": 0.648,
                    "ridge_one_hot_plus_plm_likelihoods": 0.681,
                    "best_zero_shot_plm": {"model": "ESM2-650M likelihood", "spearman": 0.540},
                    "best_supervised_plm": {"model": "CARP-640M supervised", "spearman": 0.551, "sd": 0.239},
                },
                "source_table": "FLIP2 Table A4",
            },
            {
                "dataset": "TrpB", "split": "one-to-many", "exact_split_match": True,
                "protein_audit_hashed_additive_pairwise": local["trpb"]["held_out_test_metrics"]["spearman"],
                "published": {
                    "ridge_one_hot": 0.441,
                    "ridge_one_hot_plus_plm_likelihoods": 0.453,
                    "best_zero_shot_plm": {"model": "ESM2-650M likelihood", "spearman": 0.430},
                    "best_supervised_plm": {"model": "CARP-640M supervised", "spearman": 0.451, "sd": 0.022},
                },
                "source_table": "FLIP2 Table A7",
            },
            {
                "dataset": "GB1", "split": "low-vs-high", "exact_split_match": True,
                "protein_audit_hashed_additive_pairwise": local["gb1"]["held_out_test_metrics"]["spearman"],
                "published": {
                    "blosum62": -0.13,
                    "ridge_one_hot": 0.34,
                    "best_published_plm": {"model": "ESM-1b per-AA supervised", "spearman": 0.59},
                },
                "source_table": "FLIP Table 4",
            },
        ],
        "not_compared": {
            "IRED": "retained file is a random split; current FLIP2 table reports two-to-many",
            "NucB": "retained file is a random split; current FLIP2 table reports two-to-many",
        },
        "sources": {
            "flip2_manuscript": {
                "url": "https://flip.protein.properties/assets/FLIP_manuscipt.pdf",
                "local_path": "validation/baseline-ablation-0.18/source/FLIP2_manuscript.pdf",
                "bytes": manuscript.stat().st_size,
                "sha256": _sha256(manuscript),
            },
            "flip2_project": "https://flip.protein.properties/",
            "flip_manuscript": "https://flip.protein.properties/assets/FLIP_2021_manuscript.pdf",
            "official_code": "https://github.com/J-SNACKKB/FLIP",
        },
        "interpretation": (
            "These are warm-start sequence-to-fitness prediction comparisons, not cold-start first-plate comparisons. "
            "Published supervised methods receive measured training labels and cannot be treated as zero-label purchasing baselines."
        ),
    }


def _aggregate(cold: list[dict[str, Any]]) -> dict[str, Any]:
    methods = sorted(cold[0]["methods"])
    summary: dict[str, Any] = {}
    for method in methods:
        plates = [dataset["methods"][method]["plate"] for dataset in cold]
        complete = [
            plate for plate in plates
            if plate.get("selected_mean") is not None and plate.get("random_mean") is not None
        ]
        summary[method] = {
            "datasets_with_complete_plate": sum(
                int(plate.get("selected_count") or 0) == PLATE_SIZE for plate in plates
            ),
            "datasets_with_any_selection": len(complete),
            "datasets_above_random_mean": sum(
                plate["selected_mean"] > plate["random_mean"] for plate in complete
            ),
            "datasets_significant_above_random_p_le_0_05": sum(
                plate["one_sided_empirical_p"] <= 0.05 for plate in complete
            ),
            "median_standardized_mean_uplift": statistics.median(
                plate["standardized_mean_uplift"] for plate in complete
                if plate.get("standardized_mean_uplift") is not None
            ) if complete else None,
            "median_top_quartile_fraction": statistics.median(
                plate["top_quartile_fraction"] for plate in complete
            ) if complete else None,
        }
    return summary


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    selection_rows: list[dict[str, Any]] = []
    checkpoint_dir = OUTPUT / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    cold: list[dict[str, Any]] = []
    for number, dataset in enumerate(DATASETS, start=1):
        checkpoint = checkpoint_dir / f"{dataset[0]}.json"
        if checkpoint.is_file():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            cold.append(saved["result"])
            selection_rows.extend(saved["selections"])
            print(f"{dataset[0]}: loaded completed checkpoint", flush=True)
            continue
        dataset_selections: list[dict[str, Any]] = []
        result = _evaluate_cold_dataset(*dataset, number, dataset_selections)
        checkpoint.write_text(
            json.dumps({"result": result, "selections": dataset_selections}, sort_keys=True) + "\n",
            encoding="utf-8", newline="",
        )
        cold.append(result)
        selection_rows.extend(dataset_selections)
    family = _evaluate_family_ablation(selection_rows)
    payload = {
        "schema_version": "protein-audit-baseline-ablation-benchmark/1.0",
        "package_version": PACKAGE_VERSION,
        "generated_utc": "2026-08-09",
        "protocol": {
            "cold_start": (
                "all candidate sequences in each complete landscape; no outcomes, split labels, or same-campaign "
                "fitness model supplied until after every 96-member plate was fixed"
            ),
            "random_null": f"{RANDOM_ROUNDS:,} random plates without replacement on each identical candidate pool",
            "allocation": (
                "48 exploitation, up to 24 previously unrepresented families, and 24 new coverage strata; "
                "unfillable reservations are recovered by ranked backfill; v0.19 adaptive methods use the "
                "allocation emitted by the outcome-blind planner for the observed library class and goal"
            ),
            "endpoint_separation": "raw assay endpoints are evaluated separately and are never pooled into a universal target",
        },
        "cold_start_landscapes": cold,
        "cold_start_summary": _aggregate(cold),
        "mixed_family_ablation": family,
        "published_split_comparison": _published_split_comparison(),
        "non_estimable_ablations": {
            "functional_site_preservation": (
                "the retained publisher landscape files do not contain curated residue-level functional-site annotations; "
                "scoring this would require a separately provenance-tracked site map and is not inferred from outcomes"
            ),
            "high_severity_liability_gate": (
                "canonical sequence-only liability rules currently emit medium/low findings, not high findings; "
                "the production max-high=0 gate is therefore invariant on these raw datasets. An explicitly stricter "
                "medium-finding gate is reported as a sensitivity analysis, not as the default policy."
            ),
            "family_caps_on_fixed_construct_landscapes": (
                "each landscape is one mutation family and production intentionally relaxes the sequence-family cap "
                "to permit a complete plate; family-cap effects are evaluated on the mixed miniprotein collection instead"
            ),
        },
        "citations": {
            "flip": "Dallago et al. (2021), FLIP, NeurIPS Datasets and Benchmarks",
            "flip2": "Didi et al. (2026), FLIP2, ICML; official manuscript Tables A4 and A7",
            "protein_sol": "Hebditch et al. (2017), Bioinformatics 33:3098-3100",
            "blosum62": "Henikoff and Henikoff (1992), PNAS 89:10915-10919",
            "miniprotein": "Rocklin et al. (2017), Science 357:168-175",
        },
        "claim_limit": (
            "retrospective evidence over related mutation landscapes and short designed miniproteins; activity endpoints "
            "do not measure supplier delivery, expression, purification yield, or arbitrary de novo success, and warm-start "
            "published baselines are not evidence for a zero-label first plate"
        ),
    }
    (OUTPUT / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline=""
    )
    fields = [
        "collection", "dataset", "method", "selection_order", "plate_role",
        "candidate_index", "sequence_sha256", "experimental_target_opened_after_selection",
    ]
    with (OUTPUT / "selections.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(selection_rows)
    print(json.dumps(payload["cold_start_summary"], indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
