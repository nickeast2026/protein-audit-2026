"""Summarize the reproducible five-proteome Protein Audit trial."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
import statistics
import zipfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, TextIO


ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT / "validation" / "five-public-datasets"

DATASETS = [
    {
        "key": "sars_cov_2",
        "name": "SARS-CoV-2 reference proteome",
        "proteome_id": "UP000464024",
        "group": "virus",
        "runtime_seconds": 0.351,
    },
    {
        "key": "mycoplasma_genitalium",
        "name": "Mycoplasmoides genitalium G37 reference proteome",
        "proteome_id": "UP000000807",
        "group": "minimal bacterium",
        "runtime_seconds": 1.478,
    },
    {
        "key": "methanocaldococcus_jannaschii",
        "name": "Methanocaldococcus jannaschii reference proteome",
        "proteome_id": "UP000000805",
        "group": "hyperthermophilic archaeon",
        "runtime_seconds": 4.138,
    },
    {
        "key": "ecoli_k12",
        "name": "Escherichia coli K-12 reference proteome",
        "proteome_id": "UP000000625",
        "group": "Gram-negative bacterium",
        "runtime_seconds": 12.756,
    },
    {
        "key": "yeast_s288c",
        "name": "Saccharomyces cerevisiae S288c reference proteome",
        "proteome_id": "UP000002311",
        "group": "eukaryotic fungus",
        "runtime_seconds": 32.747,
    },
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def open_results(run_dir: Path) -> Iterator[tuple[TextIO, int, str]]:
    """Open a plain or archived JSONL result and report uncompressed size/hash."""
    plain = run_dir / "results.jsonl"
    if plain.is_file():
        with plain.open(encoding="utf-8") as handle:
            yield handle, plain.stat().st_size, sha256(plain)
        return
    archive_path = run_dir / "results.jsonl.zip"
    with zipfile.ZipFile(archive_path) as archive:
        info = archive.getinfo("results.jsonl")
        digest = hashlib.sha256()
        with archive.open(info) as binary:
            for chunk in iter(lambda: binary.read(1024 * 1024), b""):
                digest.update(chunk)
        with archive.open(info) as binary, io.TextIOWrapper(binary, encoding="utf-8") as handle:
            yield handle, info.file_size, digest.hexdigest()


def ratio(numerator: int | float, denominator: int | float) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def signal_metrics(tp: int, fp: int, tn: int, fn: int) -> dict[str, float | None]:
    sensitivity = ratio(tp, tp + fn)
    specificity = ratio(tn, tn + fp)
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "precision": ratio(tp, tp + fp),
        "recall_sensitivity": sensitivity,
        "specificity": specificity,
        "balanced_accuracy": (
            round((sensitivity + specificity) / 2, 6)
            if sensitivity is not None and specificity is not None
            else None
        ),
        "matthews_correlation": round(((tp * tn) - (fp * fn)) / denominator, 6)
        if denominator
        else None,
    }


def main() -> None:
    rows: list[dict[str, object]] = []
    for item in DATASETS:
        key = str(item["key"])
        fasta_path = TRIAL / "inputs" / f"{key}.fasta"
        truth_path = TRIAL / "ground-truth" / f"{key}.tsv"
        run_dir = TRIAL / "runs" / key
        summary_path = run_dir / "summary.csv"
        results_archive_path = run_dir / "results.jsonl.zip"
        manifest_path = run_dir / "manifest.json"

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        with truth_path.open(encoding="utf-8", newline="") as handle:
            truth_rows = list(csv.DictReader(handle, delimiter="\t"))
        truth = {record["Entry"]: record for record in truth_rows}
        with summary_path.open(encoding="utf-8", newline="") as handle:
            summaries = list(csv.DictReader(handle))

        lengths: list[int] = []
        solubility_scores: list[float] = []
        tp = fp = tn = fn = 0
        signal_predictions = 0
        signal_truth = 0
        false_positive_transmembrane = 0
        predicted_function_count = 0
        high_findings = medium_findings = low_findings = 0
        matched_accessions: set[str] = set()
        for summary in summaries:
            accession = summary["sequence_id"].split("|")[1]
            expected = truth.get(accession)
            if expected is None:
                raise RuntimeError(f"{key}: no UniProt annotation row for {accession}")
            matched_accessions.add(accession)
            length = int(summary["sequence_length"])
            lengths.append(length)
            if summary["protein_sol_score"]:
                solubility_scores.append(float(summary["protein_sol_score"]))
            predicted = summary["signal_peptide_like"].lower() == "true"
            actual = bool(expected["Signal peptide"].strip())
            signal_predictions += int(predicted)
            signal_truth += int(actual)
            if predicted and actual:
                tp += 1
            elif predicted:
                fp += 1
                false_positive_transmembrane += int(bool(expected["Transmembrane"].strip()))
            elif actual:
                fn += 1
            else:
                tn += 1
            predicted_function_count += int(bool(summary["predicted_function"].strip()))
            high_findings += int(summary["high_findings"])
            medium_findings += int(summary["medium_findings"])
            low_findings += int(summary["low_findings"])

        ambiguous_n_terminal_sequences = 0
        jsonl_count = 0
        with open_results(run_dir) as (handle, results_bytes, results_sha256):
            for line in handle:
                result = json.loads(line)
                jsonl_count += 1
                signal = next(
                    metric for metric in result["metrics"]
                    if metric["metric_id"] == "signal_peptide_heuristic"
                )
                ambiguous_n_terminal_sequences += int(
                    signal["value"].get("ambiguous_n_terminal_residue_count", 0) > 0
                )

        count = len(summaries)
        invariants = {
            "summary_rows_equal_manifest": count == manifest["sequence_count"],
            "jsonl_rows_equal_manifest": jsonl_count == manifest["sequence_count"],
            "truth_rows_equal_manifest": len(truth_rows) == manifest["sequence_count"],
            "all_accessions_matched_once": len(matched_accessions) == count,
            "input_hash_matches_manifest": sha256(fasta_path) == manifest["input"]["sha256"],
            "no_partial_files": not any(run_dir.glob("*.partial*")),
        }
        pfam_annotated = sum(bool(record["Pfam"].strip()) for record in truth_rows)
        metrics = signal_metrics(tp, fp, tn, fn)
        rows.append(
            {
                **item,
                "retrieved_utc_date": "2026-08-07",
                "source_page": f"https://www.uniprot.org/proteomes/{item['proteome_id']}",
                "download_query": (
                    "https://rest.uniprot.org/uniprotkb/stream?format=fasta&query="
                    f"(proteome:{item['proteome_id']})"
                ),
                "sequence_count": count,
                "residue_count": manifest["residue_count"],
                "minimum_length": min(lengths),
                "median_length": round(statistics.median(lengths), 3),
                "maximum_length": max(lengths),
                "sequences_per_second": round(count / float(item["runtime_seconds"]), 3),
                "input_bytes": fasta_path.stat().st_size,
                "input_sha256": sha256(fasta_path),
                "annotation_tsv_sha256": sha256(truth_path),
                "results_jsonl_bytes": results_bytes,
                "results_jsonl_sha256": results_sha256,
                "results_archive_bytes": (
                    results_archive_path.stat().st_size if results_archive_path.is_file() else None
                ),
                "results_archive_sha256": (
                    sha256(results_archive_path) if results_archive_path.is_file() else None
                ),
                "signal_truth_positive": signal_truth,
                "signal_predicted_positive": signal_predictions,
                "signal_true_positive": tp,
                "signal_false_positive": fp,
                "signal_true_negative": tn,
                "signal_false_negative": fn,
                **{f"signal_{name}": value for name, value in metrics.items()},
                "signal_false_positives_with_transmembrane_annotation": false_positive_transmembrane,
                "ambiguous_n_terminal_sequences": ambiguous_n_terminal_sequences,
                "pfam_annotated_count": pfam_annotated,
                "pfam_annotated_fraction": ratio(pfam_annotated, count),
                "protein_sol_calculated_count": len(solubility_scores),
                "protein_sol_median": round(statistics.median(solubility_scores), 6)
                if solubility_scores
                else None,
                "protein_sol_below_0_45_count": sum(score < 0.45 for score in solubility_scores),
                "predicted_function_count_without_pack_or_pfam": predicted_function_count,
                "high_findings": high_findings,
                "medium_findings": medium_findings,
                "low_findings": low_findings,
                "invariants": invariants,
                "all_invariants_passed": all(invariants.values()),
            }
        )

    totals = {
        "dataset_count": len(rows),
        "sequence_count": sum(int(row["sequence_count"]) for row in rows),
        "residue_count": sum(int(row["residue_count"]) for row in rows),
        "runtime_seconds": round(sum(float(row["runtime_seconds"]) for row in rows), 3),
        "input_bytes": sum(int(row["input_bytes"]) for row in rows),
        "results_jsonl_bytes": sum(int(row["results_jsonl_bytes"]) for row in rows),
        "all_invariants_passed": all(bool(row["all_invariants_passed"]) for row in rows),
    }
    output = {
        "schema_version": "protein-audit-five-dataset-trial/1.0",
        "package_version": "0.7.1",
        "post_trial_selenocysteine_fix_release": "0.7.2",
        "method": (
            "Full UniProt reference proteomes screened locally with --allow-ambiguous, no Function Pack, "
            "no Pfam HMM and no network access during Protein Audit execution. Signal predictions were "
            "compared with contemporaneously retrieved UniProt signal-peptide features."
        ),
        "datasets": rows,
        "totals": totals,
    }
    json_path = TRIAL / "trial-results.json"
    json_path.write_text(json.dumps(output, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    csv_path = TRIAL / "trial-results.csv"
    flat_rows = [{key: value for key, value in row.items() if key != "invariants"} for row in rows]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)
    print(json.dumps(totals, indent=2))


if __name__ == "__main__":
    main()
