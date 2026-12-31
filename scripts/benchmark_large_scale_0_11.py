"""Large-scale validation for Protein Audit 0.11 stability and campaign paths."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Iterable

from protein_audit.analysis import analyze_record
from protein_audit.campaign import CampaignConfig
from protein_audit.models import AuditConfig, SequenceRecord
from protein_audit.screening import screen_fasta
from protein_audit.sequence import iter_fasta
from protein_audit.stability import predict_miniprotein_stability


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(order):
        end = cursor + 1
        while end < len(order) and values[order[end]] == values[order[cursor]]:
            end += 1
        rank = (cursor + end - 1) / 2.0
        for index in order[cursor:end]:
            ranks[index] = rank
        cursor = end
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 2 or len(left) != len(right):
        return None
    x, y = _ranks(left), _ranks(right)
    x_mean, y_mean = statistics.fmean(x), statistics.fmean(y)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y, strict=True))
    denominator = math.sqrt(
        sum((a - x_mean) ** 2 for a in x) * sum((b - y_mean) ** 2 for b in y)
    )
    return numerator / denominator if denominator else None


def _quantile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1 - weight) + ordered[high] * weight


def _load_tape(source: Path) -> tuple[dict[str, list[dict[str, object]]], dict[str, object]]:
    splits: dict[str, list[dict[str, object]]] = {}
    provenance: dict[str, object] = {}
    for split in ("train", "valid", "test"):
        path = source / f"stability_{split}.json"
        splits[split] = json.loads(path.read_text(encoding="utf-8"))
        provenance[path.name] = {
            "rows": len(splits[split]), "bytes": path.stat().st_size, "sha256": _sha256(path)
        }
    return splits, provenance


def _evaluate_tape(splits: dict[str, list[dict[str, object]]]) -> dict[str, object]:
    split_results: dict[str, object] = {}
    total_start = time.perf_counter()
    for split, rows in splits.items():
        start = time.perf_counter()
        observed: list[float] = []
        predicted: list[float] = []
        support: Counter[str] = Counter()
        status: Counter[str] = Counter()
        absolute_errors: list[float] = []
        interval_coverage = 0
        for row in rows:
            result = predict_miniprotein_stability(str(row["primary"]))
            status[str(result["status"])] += 1
            support[str(result["support"])] += 1
            if result["score"] is None:
                continue
            truth = float(row["stability_score"][0])  # type: ignore[index]
            estimate = float(result["score"])
            observed.append(truth)
            predicted.append(estimate)
            absolute_errors.append(abs(estimate - truth))
            interval = result["validation_error_reference_band_80"]
            interval_coverage += int(float(interval[0]) <= truth <= float(interval[1]))
        elapsed = time.perf_counter() - start
        split_results[split] = {
            "rows": len(rows), "predicted_rows": len(predicted),
            "status_counts": dict(status), "support_counts": dict(support),
            "spearman": _spearman(predicted, observed),
            "mae": statistics.fmean(absolute_errors),
            "median_absolute_error": statistics.median(absolute_errors),
            "validation_error_reference_band_coverage": interval_coverage / max(len(predicted), 1),
            "elapsed_seconds": elapsed, "sequences_per_second": len(rows) / elapsed,
        }
    return {
        "total_rows": sum(len(rows) for rows in splits.values()),
        "total_elapsed_seconds": time.perf_counter() - total_start,
        "splits": split_results,
        "interpretation": "test is untouched; train and validation results are throughput/error-reference diagnostics, not independent accuracy claims",
    }


def _write_test_fasta(rows: list[dict[str, object]], path: Path) -> dict[str, float]:
    score_by_id: dict[str, float] = {}
    with path.open("w", encoding="utf-8", newline="") as handle:
        for index, row in enumerate(rows, start=1):
            identifier = f"tape_test_{index:05d}"
            score_by_id[identifier] = float(row["stability_score"][0])  # type: ignore[index]
            handle.write(f">{identifier} source_id={row['id']} topology={row['topology']}\n{row['primary']}\n")
    return score_by_id


def _campaign_test(
    rows: list[dict[str, object]], destination: Path, *, diversity_identity: float
) -> dict[str, object]:
    destination.mkdir(parents=True, exist_ok=True)
    fasta = destination / "tape-test.fasta"
    score_by_id = _write_test_fasta(rows, fasta)
    output = destination / "screen"
    start = time.perf_counter()
    outcome = screen_fasta(
        fasta, output, config=AuditConfig(),
        campaign_config=CampaignConfig(
            rank_profile="folding-stability", plate_size=96,
            maximum_high_findings=None, diversity_identity=diversity_identity,
        ),
        results_format="none", progress_every=0,
    )
    elapsed = time.perf_counter() - start
    with Path(outcome["plate"]).open(encoding="utf-8", newline="") as handle:
        plate = list(csv.DictReader(handle))
    with Path(outcome["ranked"]).open(encoding="utf-8", newline="") as handle:
        ranked = list(csv.DictReader(handle))
    selected_scores = [score_by_id[row["sequence_id"]] for row in plate]
    population = list(score_by_id.values())
    actual_size = len(selected_scores)
    if not actual_size:
        raise RuntimeError("campaign selected no candidates")
    random_generator = random.Random(20260808)
    random_means = [statistics.fmean(random_generator.sample(population, actual_size)) for _ in range(10_000)]
    selected_mean = statistics.fmean(selected_scores)
    output_bytes = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    return {
        "input_rows": len(rows), "ranked_rows": len(ranked), "requested_rows": 96,
        "selected_rows": len(plate), "shortfall": 96 - len(plate),
        "diversity_identity": diversity_identity,
        "selected_unique_sequences": len({row["sequence"] for row in plate}),
        "selected_mean_measured_stability": selected_mean,
        "population_mean_measured_stability": statistics.fmean(population),
        "random_plate_mean": statistics.fmean(random_means),
        "random_plate_95pct": [_quantile(random_means, 0.025), _quantile(random_means, 0.975)],
        "one_sided_empirical_p": (1 + sum(value >= selected_mean for value in random_means)) / 10_001,
        "top_quartile_selected_fraction": sum(value >= _quantile(population, 0.75) for value in selected_scores) / actual_size,
        "elapsed_seconds": elapsed, "sequences_per_second": len(rows) / elapsed,
        "output_bytes": output_bytes,
        "manifest_sha256": _sha256(Path(outcome["manifest"])),
    }


def _natural_proteomes(inputs: Path) -> dict[str, object]:
    results: dict[str, object] = {}
    total = 0
    total_start = time.perf_counter()
    for fasta in sorted(inputs.glob("*.fasta")):
        start = time.perf_counter()
        statuses: Counter[str] = Counter()
        supports: Counter[str] = Counter()
        lengths: Counter[int] = Counter()
        count = 0
        for record in iter_fasta(fasta, allow_ambiguous=True):
            result = predict_miniprotein_stability(record.sequence)
            statuses[str(result["status"])] += 1
            supports[str(result["support"])] += 1
            if result["status"] == "predicted_model_score":
                lengths[len(record.sequence)] += 1
            count += 1
        elapsed = time.perf_counter() - start
        total += count
        results[fasta.stem] = {
            "rows": count, "status_counts": dict(statuses), "support_counts": dict(supports),
            "predicted_length_counts": {str(key): value for key, value in sorted(lengths.items())},
            "elapsed_seconds": elapsed,
        }
    return {
        "total_rows": total, "elapsed_seconds": time.perf_counter() - total_start,
        "datasets": results,
        "interpretation": "this is an applicability/abstention audit, not stability ground truth",
    }


def _synthetic_scale(count: int) -> dict[str, object]:
    generator = random.Random(20260808)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    statuses: Counter[str] = Counter()
    supports: Counter[str] = Counter()
    start = time.perf_counter()
    for index in range(count):
        length = 43 + index % 8 if index % 5 == 0 else 20 + (index * 37) % 581
        sequence = "".join(generator.choice(alphabet) for _ in range(length))
        result = predict_miniprotein_stability(sequence)
        statuses[str(result["status"])] += 1
        supports[str(result["support"])] += 1
    elapsed = time.perf_counter() - start
    return {
        "rows": count, "status_counts": dict(statuses), "support_counts": dict(supports),
        "elapsed_seconds": elapsed, "sequences_per_second": count / elapsed,
        "expected_explicit_in_domain_rows": sum(
            43 <= (43 + index % 8 if index % 5 == 0 else 20 + (index * 37) % 581) <= 50
            for index in range(count)
        ),
        "interpretation": "deterministic software stress data; no biological accuracy claim",
    }


def _fusion_scale(rows: list[dict[str, object]], count: int) -> dict[str, object]:
    parents = rows[:500]
    counters: Counter[str] = Counter()
    start = time.perf_counter()
    for index in range(count):
        left = str(parents[index % len(parents)]["primary"])
        right = str(parents[(index * 17 + 31) % len(parents)]["primary"])
        reference = SequenceRecord(f"parent_{index}", left)
        record = SequenceRecord(f"fusion_{index}", left + "GGGGS" + right)
        result = analyze_record(record, reference=reference)
        metrics = result.metric_map()
        whole = metrics["miniprotein_folding_stability"].value
        mutation = metrics["parent_relative_mutation_effect"].value
        architecture = metrics["reference_free_construct_architecture"].value
        counters["whole_chain_abstained"] += int(whole["status"] == "out_of_domain")
        counters["fusion_relationship"] += int(mutation["variant_class"] == "parent_component_with_extension_or_fusion")
        counters["whole_chain_delta_withheld"] += int(not mutation["delta_applicable"] and not mutation["predicted_deltas"])
        counters["component_stability_predicted"] += int(any(
            block.get("stability_assessment", {}).get("status") == "predicted_model_score"
            for block in architecture["architecture_blocks"]
        ))
    elapsed = time.perf_counter() - start
    return {
        "rows": count, "checks": dict(counters), "elapsed_seconds": elapsed,
        "sequences_per_second": count / elapsed,
        "interpretation": "software-safety stress constructs; not experimentally measured fusions",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tape", type=Path, required=True)
    parser.add_argument("--proteomes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--synthetic-count", type=int, default=100_000)
    parser.add_argument("--fusion-count", type=int, default=10_000)
    parser.add_argument("--section", choices=["all", "campaign"], default="all")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    splits, provenance = _load_tape(args.tape)
    if args.section == "campaign":
        path = args.output / "results.json"
        results = json.loads(path.read_text(encoding="utf-8"))
        results["untouched_test_campaigns"] = {
            "diversity_gate_0_90": _campaign_test(
                splits["test"], args.output / "untouched-test-campaign-diverse",
                diversity_identity=0.90,
            ),
            "exact_duplicate_gate_only": _campaign_test(
                splits["test"], args.output / "untouched-test-campaign-ranked",
                diversity_identity=1.0,
            ),
        }
        path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="")
        print(json.dumps(results["untouched_test_campaigns"], indent=2, sort_keys=True))
        return 0
    results = {
        "schema_version": "protein-audit-large-scale-0.11/1.0",
        "tape_provenance": provenance,
        "tape_all_splits": _evaluate_tape(splits),
        "untouched_test_campaigns": {
            "diversity_gate_0_90": _campaign_test(
                splits["test"], args.output / "untouched-test-campaign-diverse",
                diversity_identity=0.90,
            ),
            "exact_duplicate_gate_only": _campaign_test(
                splits["test"], args.output / "untouched-test-campaign-ranked",
                diversity_identity=1.0,
            ),
        },
        "five_reviewed_proteomes": _natural_proteomes(args.proteomes),
        "synthetic_mixed_length_scale": _synthetic_scale(args.synthetic_count),
        "fusion_safety_scale": _fusion_scale(splits["test"], args.fusion_count),
    }
    path = args.output / "results.json"
    path.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="")
    print(json.dumps(results, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
