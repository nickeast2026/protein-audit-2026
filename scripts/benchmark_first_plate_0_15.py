"""Retrospective cold-start benchmark for the first-plate sequence policy.

Selection receives candidate sequences only. Experimental targets are opened only
after the 96 members have been fixed and are used solely for evaluation.
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import math
import random
import statistics
from collections import Counter
from pathlib import Path

from protein_audit.first_plate import _BLOSUM62
from protein_audit.protein_sol import predict_protein_sol


ROOT = Path(__file__).parents[1]
SOURCE = ROOT / "validation" / "public-evidence-0.14" / "source"
OUTPUT = ROOT / "validation" / "first-plate-0.15"
PLATE_SIZE = 96
RANDOM_ROUNDS = 10_000
CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
DATASETS = (
    ("amylase", "amylase-by-mutation.csv.gz", "enzyme activity"),
    ("gb1", "gb1-low-vs-high.csv.gz", "binding fitness"),
    ("ired", "ired-random.csv.gz", "enzyme activity"),
    ("nucb", "nucb-random.csv.gz", "nuclease activity"),
    ("trpb", "trpb-one-to-many.csv.gz", "enzyme fitness"),
)


def _rows(path: Path) -> list[tuple[str, float]]:
    rows = []
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sequence = "".join(str(row["sequence"]).split()).upper()
            if sequence and not set(sequence) - CANONICAL:
                rows.append((sequence, float(row["target"])))
    return rows


def _consensus(sequences: list[str]) -> str:
    length = len(sequences[0])
    columns = [Counter() for _ in range(length)]
    for sequence in sequences:
        for index, residue in enumerate(sequence):
            columns[index][residue] += 1
    return "".join(max(column.items(), key=lambda item: (item[1], item[0]))[0] for column in columns)


def _mutation_set(sequence: str, consensus: str) -> frozenset[tuple[int, str]]:
    return frozenset(
        (index, residue)
        for index, (residue, reference) in enumerate(zip(sequence, consensus, strict=True))
        if residue != reference
    )


def _similarity(left: frozenset, right: frozenset) -> float:
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def _distance_bin(distance: int) -> str:
    if distance <= 2:
        return str(distance)
    if distance <= 4:
        return "3-4"
    if distance <= 8:
        return "5-8"
    return "9+"


def _coverage_stratum(mutations: frozenset[tuple[int, str]], length: int) -> str:
    chemistry = Counter()
    regions = Counter()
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


def _select(rows: list[tuple[str, float]]) -> tuple[list[int], dict[str, object]]:
    sequences = [sequence for sequence, _ in rows]
    consensus = _consensus(sequences)
    mean_identity = statistics.fmean(
        sum(left == right for left, right in zip(sequence, consensus, strict=True)) / len(consensus)
        for sequence in sequences[:500]
    )
    if mean_identity < 0.70:
        raise ValueError("benchmark landscape was not a detected fixed-construct library")
    scored = []
    for index, sequence in enumerate(sequences):
        mutations = _mutation_set(sequence, consensus)
        plausibility = sum(
            _BLOSUM62[(consensus[position], residue)]
            - _BLOSUM62[(consensus[position], consensus[position])]
            for position, residue in mutations
        )
        protein_sol = float(predict_protein_sol(sequence)["scaled_score_0_to_1"])
        scored.append((index, float(plausibility), protein_sol, mutations))
    scored.sort(key=lambda item: (-item[1], -item[2], item[0]))
    selected: list[tuple[int, frozenset]] = []
    seen_sequences: set[str] = set()

    def add(item) -> bool:
        index, _, _, mutations = item
        sequence = sequences[index]
        if sequence in seen_sequences:
            return False
        if any(_similarity(mutations, existing) >= 0.90 for _, existing in selected):
            return False
        selected.append((index, mutations))
        seen_sequences.add(sequence)
        return True

    for item in scored:
        if len(selected) >= 48:
            break
        add(item)
    represented = {_coverage_stratum(mutations, len(consensus)) for _, mutations in selected}
    learning_count = 0
    for item in scored:
        if len(selected) >= 72:
            break
        stratum = _coverage_stratum(item[3], len(consensus))
        if stratum not in represented and add(item):
            represented.add(stratum)
            learning_count += 1
    for item in scored:
        if len(selected) >= PLATE_SIZE:
            break
        add(item)
    return [index for index, _ in selected], {
        "consensus_sha256": hashlib.sha256(consensus.encode("ascii")).hexdigest(),
        "sequence_length": len(consensus),
        "sample_mean_identity_to_consensus": mean_identity,
        "coverage_learning_count": learning_count,
        "ranking": "BLOSUM62 substitution plausibility then Protein-Sol tie-break",
        "diversity": "mutation-set Jaccard < 0.90",
    }


def _stats(population: list[float], selected: list[float], seed: int) -> dict[str, object]:
    rng = random.Random(seed)
    means = sorted(
        statistics.fmean(rng.sample(population, len(selected)))
        for _ in range(RANDOM_ROUNDS)
    )
    selected_mean = statistics.fmean(selected)
    threshold = sorted(population)[math.ceil(0.75 * len(population)) - 1]
    return {
        "selected_count": len(selected),
        "selected_mean": selected_mean,
        "population_mean": statistics.fmean(population),
        "random_mean": statistics.fmean(means),
        "random_95pct": [means[250], means[9749]],
        "one_sided_empirical_p": (1 + sum(value >= selected_mean for value in means)) / (RANDOM_ROUNDS + 1),
        "top_quartile_fraction": sum(value >= threshold for value in selected) / len(selected),
    }


def main() -> None:
    results = []
    for number, (name, filename, endpoint) in enumerate(DATASETS, start=1):
        rows = _rows(SOURCE / filename)
        selected_indices, method = _select(rows)
        targets = [target for _, target in rows]
        results.append({
            "dataset": name, "endpoint": endpoint, "landscape_sequence_count": len(rows),
            "selection_information": "all valid landscape candidate sequences only; no assay targets, split labels or fitted campaign model",
            "method": method,
            "plate": _stats(targets, [targets[index] for index in selected_indices], seed=1500 + number),
        })
        print(name, results[-1]["plate"])
    payload = {
        "schema_version": "protein-audit-first-plate-benchmark/1.0",
        "package_version": "0.15.0",
        "dataset_count": len(results),
        "experimental_sequence_count": sum(item["landscape_sequence_count"] for item in results),
        "datasets": results,
        "claim_limit": (
            "retrospective sequence-only cold-start benchmark over complete retained mutation landscapes; selection did not see outcomes or split labels, "
            "but results are not prospective and do not validate arbitrary de novo proteins or expression success"
        ),
        "citations": {
            "blosum62": "Henikoff and Henikoff (1992), PNAS 89:10915-10919",
            "flip": "Dallago et al. (2021), FLIP",
            "flip2": "Didi et al. (2026), FLIP2, doi:10.5281/zenodo.18433203",
        },
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline=""
    )


if __name__ == "__main__":
    main()
