"""Evaluate the actual adaptive 77/0/19 first-plate policy on held-out ProteinGym proteins."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
import zipfile
from pathlib import Path
from typing import Any

from scipy.stats import hypergeom

from protein_audit.first_plate import _BLOSUM62
from protein_audit.mutation_fitness import (
    FEATURE_DIMENSION,
    mutation_fitness_features,
    parse_proteingym_mutations,
    reconstruct_reference,
)
from protein_audit.plate_evaluation import mutation_jaccard, select_ranked_portfolio


CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
PLATE_SIZE = 96


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _protein_group(filename: str) -> str:
    fields = Path(filename).stem.split("_")
    return "_".join(fields[:2]) if len(fields) >= 2 else fields[0]


def _split(group: str) -> str:
    bucket = int(hashlib.sha256(("proteingym-v1.3-protein-group:" + group).encode()).hexdigest()[:8], 16) % 100
    return "train" if bucket < 70 else "valid" if bucket < 85 else "test"


def _stratum(mutations: list[tuple[int, str, str]], length: int) -> str:
    count = len(mutations)
    distance = str(count) if count <= 2 else "3-4" if count <= 4 else "5-8" if count <= 8 else "9+"
    regions = set()
    chemistry = set()
    for position, _, residue in mutations:
        regions.add(("N", "M", "C")[min(2, 3 * (position - 1) // max(length, 1))])
        chemistry.add(
            "hydrophobic" if residue in "AVILMFWY" else "polar" if residue in "STNQ"
            else "positive" if residue in "KRH" else "negative" if residue in "DE" else "special"
        )
    return "|".join((distance, "".join(sorted(regions)), ",".join(sorted(chemistry))))


def _probability(model: dict[str, Any], features: dict[int, float]) -> float:
    score = float(model["intercept"])
    coefficients = model["coefficients"]
    for index, value in features.items():
        score += float(coefficients[index]) * value
    return 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, score))))


def _plate(labels: list[int], targets: list[float], indices: list[int]) -> dict[str, Any]:
    successes = sum(labels[index] for index in indices)
    population_successes = sum(labels)
    threshold = sorted(targets)[math.ceil(0.75 * len(targets)) - 1]
    return {
        "selected_count": len(indices),
        "selected_fit_fraction": successes / len(indices),
        "population_fit_fraction": population_successes / len(labels),
        "fit_fraction_uplift": successes / len(indices) - population_successes / len(labels),
        "top_quartile_fraction": sum(targets[index] >= threshold for index in indices) / len(indices),
        "one_sided_hypergeometric_p": float(
            hypergeom.sf(successes - 1, len(labels), population_successes, len(indices))
        ),
    }


def _portfolio(order: list[int], mutation_sets: list[frozenset], strata: list[str]) -> list[int]:
    selected = select_ranked_portfolio(
        order,
        plate_size=PLATE_SIZE,
        exploitation_slots=77,
        family_slots=0,
        coverage_slots=19,
        family_ids=["fixed-construct"] * len(order),
        coverage_strata=strata,
        similarity=lambda left, right: mutation_jaccard(mutation_sets[left], mutation_sets[right]),
        diversity_threshold=0.90,
        family_cap=None,
    )
    return [item.index for item in selected]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proteingym", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    model = json.loads(gzip.decompress(args.model.read_bytes()).decode("utf-8"))
    if int(model.get("feature_dimension", -1)) != FEATURE_DIMENSION:
        raise ValueError("model feature dimension does not match the benchmark")
    assays: list[dict[str, Any]] = []
    with zipfile.ZipFile(args.proteingym) as archive:
        infos = sorted((item for item in archive.infolist() if item.filename.endswith(".csv")), key=lambda item: item.filename)
        for info in infos:
            group = _protein_group(info.filename)
            if _split(group) != "test":
                continue
            labels: list[int] = []
            targets: list[float] = []
            probabilities: list[float] = []
            blosum: list[float] = []
            mutation_sets: list[frozenset] = []
            strata: list[str] = []
            with archive.open(info) as binary:
                with io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as handle:
                    for row in csv.DictReader(handle):
                        sequence = str(row.get("mutated_sequence") or "").strip().upper()
                        mutations = parse_proteingym_mutations(str(row.get("mutant") or ""))
                        if not sequence or set(sequence) - CANONICAL or not mutations:
                            continue
                        reference = reconstruct_reference(sequence, mutations)
                        if reference is None:
                            continue
                        try:
                            label = int(float(row["DMS_score_bin"]))
                            target = float(row["DMS_score"])
                        except (KeyError, TypeError, ValueError):
                            continue
                        features = mutation_fitness_features(reference, sequence, mutation_label=row["mutant"])
                        if not features:
                            continue
                        labels.append(label)
                        targets.append(target)
                        probabilities.append(_probability(model, features))
                        blosum.append(float(sum(
                            _BLOSUM62[(left, right)] - _BLOSUM62[(left, left)]
                            for _, left, right in mutations
                        )))
                        mutation_sets.append(frozenset((position, residue) for position, _, residue in mutations))
                        strata.append(_stratum(mutations, len(reference)))
            if len(labels) < PLATE_SIZE:
                continue
            model_order = sorted(range(len(labels)), key=lambda index: (-probabilities[index], -blosum[index], index))
            blosum_order = sorted(range(len(labels)), key=lambda index: (-blosum[index], index))
            methods = {
                "proteinGym_prior_adaptive_77_0_19": _plate(labels, targets, _portfolio(model_order, mutation_sets, strata)),
                "proteinGym_prior_top_96": _plate(labels, targets, model_order[:PLATE_SIZE]),
                "blosum_adaptive_77_0_19": _plate(labels, targets, _portfolio(blosum_order, mutation_sets, strata)),
                "blosum_top_96": _plate(labels, targets, blosum_order[:PLATE_SIZE]),
            }
            assays.append({
                "assay": Path(info.filename).stem,
                "protein_group": group,
                "endpoint_stratum": "folding-stability" if "Tsuboyama_2023" in info.filename else "other-dms-fitness",
                "candidate_count": len(labels),
                "methods": methods,
            })
            print(f"{Path(info.filename).stem}: {len(labels):,}", flush=True)
    method_names = sorted(assays[0]["methods"])
    summary = {}
    for method in method_names:
        rows = [assay["methods"][method] for assay in assays]
        summary[method] = {
            "assay_count": len(rows),
            "assays_above_population_fit_fraction": sum(row["fit_fraction_uplift"] > 0 for row in rows),
            "assays_significant_p_le_0_05": sum(row["one_sided_hypergeometric_p"] <= 0.05 for row in rows),
            "median_fit_fraction_uplift": statistics.median(row["fit_fraction_uplift"] for row in rows),
            "median_top_quartile_fraction": statistics.median(row["top_quartile_fraction"] for row in rows),
        }
    payload = {
        "schema_version": "protein-audit-large-evidence-first-plate/1.0",
        "package_version": "0.20.0",
        "protocol": (
            "entire held-protein assay candidate pools; outcomes joined only after each adaptive 77/0/19 "
            "or top-96 selection was fixed; raw DMS scores never pooled across assays"
        ),
        "source": {"name": args.proteingym.name, "bytes": args.proteingym.stat().st_size, "sha256": _sha256(args.proteingym)},
        "model": {"name": args.model.name, "bytes": args.model.stat().st_size, "sha256": _sha256(args.model)},
        "summary": summary,
        "assays": assays,
        "claim_limit": "protein-group-held retrospective DMS; not supplier delivery, expression yield or arbitrary de novo validation",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="")
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
