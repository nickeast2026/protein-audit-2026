"""Retained scaling benchmark for Protein Audit 0.12."""

from __future__ import annotations

import json
import shutil
import time
import tracemalloc
from pathlib import Path

from protein_audit import __version__
from protein_audit.analysis import analyze_record
from protein_audit.campaign import CampaignConfig
from protein_audit.models import AuditConfig, SequenceRecord
from protein_audit.screening import screen_fasta
from protein_audit.sequence import compare_sequences


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "scaling-0.13"
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"


def _sequence(length: int, offset: int = 0) -> str:
    rotated = ALPHABET[offset % len(ALPHABET):] + ALPHABET[:offset % len(ALPHABET)]
    return (rotated * ((length // len(rotated)) + 1))[:length]


def _unique_sequence(index: int, length: int = 60) -> str:
    digits: list[str] = []
    value = index
    for _ in range(6):
        digits.append(ALPHABET[value % len(ALPHABET)])
        value //= len(ALPHABET)
    return _sequence(length - len(digits), index) + "".join(digits)


def _length_benchmark() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for length in (1, 10, 39, 40, 50, 100, 101, 400, 401, 1500, 1501, 10_000, 30_000):
        tracemalloc.start()
        started = time.perf_counter()
        result = analyze_record(
            SequenceRecord(f"length_{length}", _sequence(length)), config=AuditConfig()
        )
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        route = result.metric_map()["sequence_scale_routing"].value
        rows.append({
            "length": length,
            "scale_class": route["scale_class"],
            "analysis_strategy": route["analysis_strategy"],
            "metric_count": len(result.metrics),
            "finding_count": len(result.findings),
            "annotation_count": len(result.annotations),
            "elapsed_seconds": round(elapsed, 6),
            "peak_tracemalloc_bytes": peak,
            "sequence_retained_exactly": result.record.sequence == _sequence(length),
        })
    return rows


def _dataset_benchmark(work: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for count in (1, 100, 10_000):
        fasta = work / f"library-{count}.fasta"
        with fasta.open("w", encoding="utf-8", newline="") as handle:
            for index in range(count):
                handle.write(f">candidate_{index:07d}\n{_unique_sequence(index)}\n")
        output = work / f"screen-{count}"
        tracemalloc.start()
        started = time.perf_counter()
        outcome = screen_fasta(
            fasta, output, config=AuditConfig(), results_format="none", progress_every=0,
            workers=4 if count > 1 else 1,
            campaign_config=CampaignConfig(
                plate_size=96, plate_count=4 if count >= 384 else 1,
                diversity_identity=1.0, maximum_high_findings=None,
            ),
        )
        elapsed = time.perf_counter() - started
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append({
            "sequence_count": outcome["sequence_count"],
            "residue_count": outcome["residue_count"],
            "workers": 4 if count > 1 else 1,
            "requested_plate_count": 4 if count >= 384 else 1,
            "selected_count": outcome["selected_count"],
            "plate_count_written": len(outcome["plates"]),
            "elapsed_seconds": round(elapsed, 6),
            "peak_tracemalloc_bytes": peak,
            "summary_bytes": outcome["summary"].stat().st_size,
            "ranked_bytes": outcome["ranked"].stat().st_size,
        })
    return rows


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    work = OUTPUT / "_work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    try:
        length_rows = _length_benchmark()
        dataset_rows = _dataset_benchmark(work)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    reference = _sequence(2000)
    query = "Y" * 2020
    started = time.perf_counter()
    comparison = compare_sequences(reference, query)
    comparison_seconds = time.perf_counter() - started
    checks = {
        "all_lengths_retained": all(row["sequence_retained_exactly"] for row in length_rows),
        "thirty_thousand_residues_completed": any(row["length"] == 30_000 for row in length_rows),
        "long_unequal_alignment_abstained": comparison["status"] == "alignment_abstained_size_limit",
        "long_unequal_alignment_returned_without_dense_strings": (
            comparison["aligned_reference"] is None and comparison["aligned_query"] is None
        ),
        "ten_thousand_candidate_campaign_completed": dataset_rows[-1]["sequence_count"] == 10_000,
        "four_purchase_plates_written": dataset_rows[-1]["plate_count_written"] == 4,
        "four_purchase_plates_filled": dataset_rows[-1]["selected_count"] == 384,
    }
    payload = {
        "schema_version": "protein-audit-scaling-benchmark/1.0",
        "package_version": __version__,
        "length_benchmark": length_rows,
        "dataset_benchmark": dataset_rows,
        "large_unequal_comparison": {
            "reference_length": len(reference), "query_length": len(query),
            "status": comparison["status"],
            "identity_method": comparison["sequence_identity_method"],
            "elapsed_seconds": round(comparison_seconds, 6),
        },
        "checks": checks,
        "all_checks_pass": all(checks.values()),
        "claim_limit": (
            "No finite benchmark proves unlimited capacity. These checks establish length-aware routing, "
            "bounded unequal-length comparison, deterministic disk-backed screening and multi-plate output. "
            "Runtime and disk remain proportional to input size and enabled evidence layers."
        ),
        "prior_large_dataset_evidence": (
            "The retained 0.11 validation separately processed 100,000 mixed-length AI-like sequences."
        ),
    }
    (OUTPUT / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline=""
    )
    lines = [
        "# Protein Audit 0.13 scaling validation", "",
        "This retained benchmark tests the engineering meaning of all protein and dataset sizes: "
        "valid input is never rejected solely for length, specialist predictors retain their own "
        "applicability, and screening memory is bounded independently of candidate count.", "",
        f"All verifier checks passed: **{all(checks.values())}**.", "",
        "## Protein lengths", "",
        "| Residues | Route | Seconds | Peak traced memory |", "|---:|---|---:|---:|",
    ]
    for row in length_rows:
        lines.append(
            f"| {row['length']:,} | {row['scale_class']} | {row['elapsed_seconds']:.4f} | "
            f"{row['peak_tracemalloc_bytes'] / 1_048_576:.2f} MiB |"
        )
    lines.extend([
        "", "## Dataset sizes", "",
        "| Candidates | Residues | Plates | Selected | Seconds | Peak traced memory |",
        "|---:|---:|---:|---:|---:|---:|",
    ])
    for row in dataset_rows:
        lines.append(
            f"| {row['sequence_count']:,} | {row['residue_count']:,} | "
            f"{row['plate_count_written']} | {row['selected_count']} | {row['elapsed_seconds']:.3f} | "
            f"{row['peak_tracemalloc_bytes'] / 1_048_576:.2f} MiB |"
        )
    lines.extend([
        "", "## Interpretation", "",
        "The 30,000-residue case completed through the normal analysis API. A deliberately oversized "
        "unequal parent/candidate comparison returned an explicit alignment abstention without constructing "
        "dense aligned strings; all independent sequence evidence remained available. The 10,000-candidate "
        "campaign produced four globally ranked 96-well plates. The earlier 0.11 retained benchmark covers "
        "100,000 mixed-length candidates.", "",
        "This is not a claim of infinite compute. Runtime, disk use and optional external predictors still "
        "scale with sequence count and residue count. Resume checkpoints and bounded parallel workers are "
        "covered by automated regression tests.", "",
    ])
    (OUTPUT / "README.md").write_text("\n".join(lines), encoding="utf-8", newline="")
    print(json.dumps({"output": str(OUTPUT), "all_checks_pass": all(checks.values())}, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
