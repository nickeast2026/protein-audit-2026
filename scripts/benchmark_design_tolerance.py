"""Benchmark mutation-aware and reference-free design handling on TAPE/Rocklin data.

The experimental stability score is kept outside Protein Audit until evaluation.  This
prevents the benchmark label from leaking into the package ranking.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sqlite3
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

from protein_audit.analysis import analyze_record
from protein_audit.campaign import (
    CampaignConfig,
    add_candidate,
    initialize_candidate_table,
    rank_and_select_campaign,
)
from protein_audit.models import AnalysisResult, AuditConfig, SequenceRecord
from protein_audit.reporting import build_summary_rows


MUTATION_FIELDS = (
    "sequence_id", "parent", "topology", "stability_score", "parent_stability_score",
    "observed_stability_delta", "protein_sol_delta", "variant_class", "delta_applicable",
    "substitution_count", "insertion_count", "deletion_count", "architecture_status",
    "unknown_fraction",
)
DE_NOVO_FIELDS = (
    "sequence_id", "split", "topology", "stability_score", "protein_sol_score",
    "review_status", "high_findings", "medium_findings", "low_findings",
    "mutation_effect_status", "variant_class", "architecture_status", "unknown_fraction",
    "plate_selected", "plate_well", "campaign_rank",
)
FUSION_FIELDS = (
    "sequence_id", "left_parent", "left_length", "right_length", "fusion_length",
    "with_parent_variant_class", "with_parent_delta_applicable",
    "with_parent_predicted_delta_count", "with_parent_architecture_status",
    "with_parent_unknown_fraction", "reference_free_variant_class",
    "reference_free_architecture_status", "reference_free_unknown_fraction",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _metric(result: AnalysisResult, metric_id: str) -> Any:
    return next(item.value for item in result.metrics if item.metric_id == metric_id)


def _average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        average = (cursor + 1 + end) / 2.0
        for index in order[cursor:end]:
            ranks[index] = average
        cursor = end
    return ranks


def _pearson(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(right) != len(left):
        return None
    left_mean, right_mean = statistics.fmean(left), statistics.fmean(right)
    numerator = sum((x - left_mean) * (y - right_mean) for x, y in zip(left, right, strict=True))
    left_ss = sum((x - left_mean) ** 2 for x in left)
    right_ss = sum((y - right_mean) ** 2 for y in right)
    denominator = math.sqrt(left_ss * right_ss)
    return numerator / denominator if denominator else None


def _spearman(left: Iterable[float], right: Iterable[float]) -> float | None:
    x, y = list(left), list(right)
    if len(x) < 2 or len(y) != len(x):
        return None
    return _pearson(_average_ranks(x), _average_ranks(y))


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def _bootstrap_plate_mean(
    population: list[float], observed_mean: float, *, size: int, rounds: int = 10_000
) -> dict[str, float]:
    generator = random.Random(20260808)
    means = [statistics.fmean(generator.sample(population, size)) for _ in range(rounds)]
    return {
        "random_mean": statistics.fmean(means),
        "random_95pct_low": _quantile(means, 0.025),
        "random_95pct_high": _quantile(means, 0.975),
        "one_sided_empirical_p": (1 + sum(value >= observed_mean for value in means)) / (rounds + 1),
        "rounds": rounds,
    }


def _load_splits(source: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    splits: dict[str, list[dict[str, Any]]] = {}
    provenance: dict[str, Any] = {}
    for split in ("train", "valid", "test"):
        path = source / f"stability_{split}.json"
        splits[split] = json.loads(path.read_text(encoding="utf-8"))
        provenance[path.name] = {"bytes": path.stat().st_size, "sha256": _sha256(path)}
    return splits, provenance


def _mutation_benchmark(
    test_rows: list[dict[str, Any]], destination: Path, config: AuditConfig
) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in test_rows:
        grouped[str(row["parent"])].append(row)
    landscapes = {key: value for key, value in grouped.items() if len(value) >= 700}
    output_rows: list[dict[str, Any]] = []
    per_parent: list[dict[str, Any]] = []
    classification_counts: Counter[str] = Counter()
    start = time.perf_counter()

    for parent_id, rows in sorted(landscapes.items()):
        parent_row = next(item for item in rows if item["id"] == f"{parent_id}.pdb")
        reference = SequenceRecord(parent_id, str(parent_row["primary"]))
        parent_score = float(parent_row["stability_score"][0])
        parent_points: list[tuple[str, float, float]] = []
        for row in rows:
            result = analyze_record(
                SequenceRecord(str(row["id"]), str(row["primary"])),
                config=config,
                reference=reference,
            )
            mutation = _metric(result, "parent_relative_mutation_effect")
            architecture = _metric(result, "reference_free_construct_architecture")
            predicted = mutation["predicted_deltas"]
            protein_sol_delta = next(
                (float(item["delta"]) for item in predicted if item["metric_id"] == "protein_sol_sequence_solubility"),
                None,
            )
            stability = float(row["stability_score"][0])
            observed_delta = stability - parent_score
            classification_counts[str(mutation["variant_class"])] += 1
            output_rows.append({
                "sequence_id": row["id"], "parent": parent_id, "topology": row["topology"],
                "stability_score": stability, "parent_stability_score": parent_score,
                "observed_stability_delta": observed_delta, "protein_sol_delta": protein_sol_delta,
                "variant_class": mutation["variant_class"], "delta_applicable": mutation["delta_applicable"],
                "substitution_count": mutation["substitution_count"],
                "insertion_count": mutation["insertion_count"], "deletion_count": mutation["deletion_count"],
                "architecture_status": architecture["status"], "unknown_fraction": architecture["unknown_fraction"],
            })
            if row is not parent_row and protein_sol_delta is not None:
                parent_points.append((str(row["id"]), protein_sol_delta, observed_delta))

        predicted_values = [item[1] for item in parent_points]
        observed_values = [item[2] for item in parent_points]
        count = len(parent_points)
        top_count = max(1, math.ceil(0.10 * count))
        predicted_top = {item[0] for item in sorted(parent_points, key=lambda item: (-item[1], item[0]))[:top_count]}
        observed_top = {item[0] for item in sorted(parent_points, key=lambda item: (-item[2], item[0]))[:top_count]}
        per_parent.append({
            "parent": parent_id, "topology": parent_row["topology"], "variant_count": count,
            "spearman_protein_sol_delta_vs_stability_delta": _spearman(predicted_values, observed_values),
            "top_decile_recall": len(predicted_top & observed_top) / top_count,
            "experimental_beneficial_count": sum(value > 0 for value in observed_values),
            "predicted_positive_count": sum(value > 0 for value in predicted_values),
            "direction_accuracy_nonzero": (
                sum((x > 0) == (y > 0) for x, y in zip(predicted_values, observed_values, strict=True) if x != 0 and y != 0)
                / max(sum(x != 0 and y != 0 for x, y in zip(predicted_values, observed_values, strict=True)), 1)
            ),
        })

    with (destination / "mutation_variants.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=MUTATION_FIELDS)
        writer.writeheader()
        writer.writerows(output_rows)
    all_variants = [row for row in output_rows if row["variant_class"] != "parent_identical"]
    correlations = [item["spearman_protein_sol_delta_vs_stability_delta"] for item in per_parent]
    correlations = [float(item) for item in correlations if item is not None]
    return {
        "landscape_count": len(landscapes),
        "analyzed_sequence_count": len(output_rows),
        "mutant_count": len(all_variants),
        "classification_counts": dict(sorted(classification_counts.items())),
        "single_substitution_fraction": (
            sum(row["substitution_count"] == 1 and row["insertion_count"] == 0 and row["deletion_count"] == 0 for row in all_variants)
            / max(len(all_variants), 1)
        ),
        "delta_applicable_fraction": sum(bool(row["delta_applicable"]) for row in output_rows) / len(output_rows),
        "median_per_parent_spearman": statistics.median(correlations),
        "mean_per_parent_spearman": statistics.fmean(correlations),
        "mean_top_decile_recall": statistics.fmean(item["top_decile_recall"] for item in per_parent),
        "mean_direction_accuracy_nonzero": statistics.fmean(item["direction_accuracy_nonzero"] for item in per_parent),
        "interpretation": (
            "Protein-Sol delta is a solubility-model delta, not a folding-stability predictor; "
            "correlation is reported to test overreach, not to relabel the model."
        ),
        "per_parent": per_parent,
        "elapsed_seconds": time.perf_counter() - start,
    }


def _de_novo_benchmark(
    splits: dict[str, list[dict[str, Any]]], destination: Path, config: AuditConfig
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    designs = [
        {**row, "split": split}
        for split in ("train", "valid")
        for row in splits[split]
        if row["id"] == f"{row['parent']}.pdb"
    ]
    database = sqlite3.connect(":memory:")
    initialize_candidate_table(database)
    evaluated: list[dict[str, Any]] = []
    start = time.perf_counter()
    for number, row in enumerate(designs, start=1):
        # TAPE can reuse an identifier within or across dataset splits. Campaign
        # identifiers are unique, so retain every record with a stable row namespace.
        record = SequenceRecord(
            f"{row['split']}::{number:05d}::{row['id']}", str(row["primary"])
        )
        result = analyze_record(record, config=config)
        summary = build_summary_rows([result], None)[0]
        add_candidate(
            database,
            sequence_number=number,
            sequence_id=record.identifier,
            sequence=record.sequence,
            description=f"TAPE/Rocklin {row['split']} {row['topology']}",
            summary=summary,
        )
        mutation = _metric(result, "parent_relative_mutation_effect")
        architecture = _metric(result, "reference_free_construct_architecture")
        evaluated.append({
            "sequence_id": record.identifier, "split": row["split"], "topology": row["topology"],
            "stability_score": float(row["stability_score"][0]),
            "protein_sol_score": summary.get("protein_sol_score"), "review_status": summary.get("review_status"),
            "high_findings": summary.get("high_findings"), "medium_findings": summary.get("medium_findings"),
            "low_findings": summary.get("low_findings"), "mutation_effect_status": mutation["status"],
            "variant_class": mutation["variant_class"], "architecture_status": architecture["status"],
            "unknown_fraction": architecture["unknown_fraction"],
        })
        if number % 5000 == 0:
            print(f"de novo: analyzed {number:,}/{len(designs):,}", flush=True)
    database.commit()

    campaign = CampaignConfig(
        rank_profile="developability", plate_size=96, diversity_identity=0.90,
        relax_diversity_to_fill=False, maximum_high_findings=0,
    )
    campaign_directory = destination / "de-novo-campaign"
    campaign_directory.mkdir(parents=True, exist_ok=True)
    campaign_outcome = rank_and_select_campaign(database, campaign_directory, campaign)
    with Path(campaign_outcome["plate"]).open(encoding="utf-8", newline="") as handle:
        plate_rows = list(csv.DictReader(handle))
    database.close()

    selected = {row["sequence_id"]: row for row in plate_rows}
    for row in evaluated:
        chosen = selected.get(str(row["sequence_id"]))
        row["plate_selected"] = chosen is not None
        row["plate_well"] = chosen.get("well") if chosen else None
        row["campaign_rank"] = int(chosen["campaign_rank"]) if chosen else None
    with (destination / "de_novo_designs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=DE_NOVO_FIELDS)
        writer.writeheader()
        writer.writerows(evaluated)

    stability = [float(row["stability_score"]) for row in evaluated]
    predictions = [float(row["protein_sol_score"]) for row in evaluated]
    selected_rows = [row for row in evaluated if row["plate_selected"]]
    selected_stability = [float(row["stability_score"]) for row in selected_rows]
    top_quartile_threshold = _quantile(stability, 0.75)
    plate_top_quartile_fraction = sum(value >= top_quartile_threshold for value in selected_stability) / len(selected_stability)
    bootstrap = _bootstrap_plate_mean(
        stability, statistics.fmean(selected_stability), size=len(selected_stability)
    )
    return {
        "analyzed_sequence_count": len(evaluated),
        "unique_sequence_count": len({str(row["primary"]) for row in designs}),
        "reference_free_status_fraction": sum(row["mutation_effect_status"] == "reference_free" for row in evaluated) / len(evaluated),
        "de_novo_or_unspecified_fraction": sum(row["variant_class"] == "de_novo_or_parent_unspecified" for row in evaluated) / len(evaluated),
        "reference_free_unresolved_architecture_fraction": sum(row["architecture_status"] == "reference_free_unresolved" for row in evaluated) / len(evaluated),
        "unknown_fraction_one_fraction": sum(float(row["unknown_fraction"]) == 1.0 for row in evaluated) / len(evaluated),
        "protein_sol_vs_experimental_stability_spearman": _spearman(predictions, stability),
        "all_design_mean_stability": statistics.fmean(stability),
        "all_design_median_stability": statistics.median(stability),
        "plate_selected_count": len(selected_rows),
        "plate_mean_stability": statistics.fmean(selected_stability),
        "plate_median_stability": statistics.median(selected_stability),
        "top_quartile_stability_threshold": top_quartile_threshold,
        "plate_top_quartile_fraction": plate_top_quartile_fraction,
        "plate_top_quartile_enrichment": plate_top_quartile_fraction / 0.25,
        "random_plate_comparison": bootstrap,
        "interpretation": (
            "The package is being tested for safe reference-free triage and purchase ranking. "
            "The Rocklin score measures protease-resistance-derived folding stability, whereas Protein-Sol targets soluble expression."
        ),
        "elapsed_seconds": time.perf_counter() - start,
    }, designs


def _fusion_stress_benchmark(
    designs: list[dict[str, Any]], destination: Path, config: AuditConfig, count: int = 1000
) -> dict[str, Any]:
    output: list[dict[str, Any]] = []
    start = time.perf_counter()
    offset = 7919
    for index in range(min(count, len(designs))):
        left = designs[index]
        right = designs[(index + offset) % len(designs)]
        left_sequence, right_sequence = str(left["primary"]), str(right["primary"])
        fusion_sequence = left_sequence + "GGGGS" + right_sequence
        identifier = f"fusion_{index + 1:04d}"
        with_parent = analyze_record(
            SequenceRecord(identifier, fusion_sequence),
            config=config,
            reference=SequenceRecord(str(left["id"]), left_sequence),
        )
        reference_free = analyze_record(SequenceRecord(identifier, fusion_sequence), config=config)
        with_parent_mutation = _metric(with_parent, "parent_relative_mutation_effect")
        with_parent_architecture = _metric(with_parent, "reference_free_construct_architecture")
        reference_free_mutation = _metric(reference_free, "parent_relative_mutation_effect")
        reference_free_architecture = _metric(reference_free, "reference_free_construct_architecture")
        output.append({
            "sequence_id": identifier, "left_parent": left["id"], "left_length": len(left_sequence),
            "right_length": len(right_sequence), "fusion_length": len(fusion_sequence),
            "with_parent_variant_class": with_parent_mutation["variant_class"],
            "with_parent_delta_applicable": with_parent_mutation["delta_applicable"],
            "with_parent_predicted_delta_count": len(with_parent_mutation["predicted_deltas"]),
            "with_parent_architecture_status": with_parent_architecture["status"],
            "with_parent_unknown_fraction": with_parent_architecture["unknown_fraction"],
            "reference_free_variant_class": reference_free_mutation["variant_class"],
            "reference_free_architecture_status": reference_free_architecture["status"],
            "reference_free_unknown_fraction": reference_free_architecture["unknown_fraction"],
        })
    with (destination / "fusion_stress.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FUSION_FIELDS)
        writer.writeheader()
        writer.writerows(output)
    return {
        "synthetic_construct_count": len(output),
        "parent_component_or_chimeric_class_fraction": sum(
            row["with_parent_variant_class"] in {"parent_component_with_extension_or_fusion", "distant_or_chimeric_relationship"}
            for row in output
        ) / len(output),
        "parent_relative_delta_withheld_fraction": sum(not row["with_parent_delta_applicable"] for row in output) / len(output),
        "zero_inapplicable_predicted_deltas_fraction": sum(row["with_parent_predicted_delta_count"] == 0 for row in output) / len(output),
        "reference_free_not_called_mutation_fraction": sum(row["reference_free_variant_class"] == "de_novo_or_parent_unspecified" for row in output) / len(output),
        "reference_free_unresolved_fraction": sum(row["reference_free_architecture_status"] == "reference_free_unresolved" for row in output) / len(output),
        "interpretation": (
            "These fusions are a deterministic software-safety stress set with known component boundaries, "
            "not experimental evidence that the fused proteins fold or function."
        ),
        "elapsed_seconds": time.perf_counter() - start,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True, help="Directory containing TAPE stability JSON files")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fusion-count", type=int, default=1000)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    splits, provenance = _load_splits(args.source)
    config = AuditConfig()
    started = time.perf_counter()
    mutation = _mutation_benchmark(splits["test"], args.output, config)
    print(f"mutation: analyzed {mutation['analyzed_sequence_count']:,}", flush=True)
    de_novo, designs = _de_novo_benchmark(splits, args.output, config)
    print(f"de novo: analyzed {de_novo['analyzed_sequence_count']:,}", flush=True)
    fusion = _fusion_stress_benchmark(designs, args.output, config, args.fusion_count)
    print(f"fusion stress: analyzed {fusion['synthetic_construct_count']:,} twice", flush=True)
    report = {
        "schema_version": "protein-audit-design-tolerance-benchmark/1.0",
        "dataset": {
            "name": "TAPE stability benchmark derived from Rocklin et al. 2017",
            "source": "https://s3.amazonaws.com/songlabdata/proteindata/data_raw_pytorch/stability.tar.gz",
            "source_paper_doi": "10.1126/science.aan0693",
            "tape_paper": "https://proceedings.neurips.cc/paper/2019/hash/37f65c068b7723cd7809ee2d31d7861c-Abstract.html",
            "provenance": provenance,
            "total_rows": sum(len(rows) for rows in splits.values()),
        },
        "leakage_control": (
            "Experimental stability scores were read only by this benchmark script and were never passed "
            "to Protein Audit analysis or campaign ranking."
        ),
        "mutation_benchmark": mutation,
        "de_novo_benchmark": de_novo,
        "fusion_software_stress_benchmark": fusion,
        "total_elapsed_seconds": time.perf_counter() - started,
    }
    (args.output / "benchmark-results.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline=""
    )
    print(json.dumps({
        "mutation_sequences": mutation["analyzed_sequence_count"],
        "de_novo_sequences": de_novo["analyzed_sequence_count"],
        "fusion_constructs": fusion["synthetic_construct_count"],
        "seconds": report["total_elapsed_seconds"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
