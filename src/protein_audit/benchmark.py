"""Ground-truth evaluation for local function packs."""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
from pathlib import Path
from typing import Any

from .analysis import analyze_records
from .function_pack import load_function_pack
from .models import AuditConfig, SequenceRecord


def _tokens(raw: str | None) -> set[str]:
    return {item.strip() for item in (raw or "").replace(",", ";").split(";") if item.strip()}


def parse_function_expectations(text: str) -> dict[str, dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    fields = set(reader.fieldnames or [])
    required = {"sequence_id", "expected_entry_id"}
    if not required.issubset(fields):
        raise ValueError("function benchmark CSV requires sequence_id and expected_entry_id columns")
    expectations: dict[str, dict[str, Any]] = {}
    for row_number, row in enumerate(reader, start=2):
        identifier = str(row.get("sequence_id") or "").strip()
        if not identifier:
            raise ValueError(f"function benchmark row {row_number} has no sequence_id")
        if identifier in expectations:
            raise ValueError(f"duplicate function benchmark sequence_id: {identifier}")
        expected_entry = str(row.get("expected_entry_id") or "").strip()
        expectations[identifier] = {
            "expected_entry_id": expected_entry or None,
            "expected_function": str(row.get("expected_function") or "").strip() or None,
            "expected_domains": _tokens(row.get("expected_domains")),
            "expected_perturbed_sites": _tokens(row.get("expected_perturbed_sites")),
        }
    if not expectations:
        raise ValueError("function benchmark CSV has no data rows")
    return expectations


def _safe_fraction(numerator: int, denominator: int) -> float | None:
    return round(numerator / denominator, 6) if denominator else None


def _prf(true_positive: int, false_positive: int, false_negative: int) -> dict[str, Any]:
    precision = _safe_fraction(true_positive, true_positive + false_positive)
    recall = _safe_fraction(true_positive, true_positive + false_negative)
    f1 = (
        round(2 * precision * recall / (precision + recall), 6)
        if precision is not None and recall is not None and precision + recall else None
    )
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def benchmark_function_pack(
    records: list[SequenceRecord],
    expectations: dict[str, dict[str, Any]],
    pack: dict[str, Any],
    *,
    pfam_hmm_path: str | None = None,
    pfam_metadata_path: str | None = None,
    hmmscan_path: str | None = None,
) -> dict[str, Any]:
    record_ids = {record.identifier for record in records}
    missing_expectations = sorted(record_ids - set(expectations))
    unknown_expectations = sorted(set(expectations) - record_ids)
    if missing_expectations:
        raise ValueError("benchmark expectations missing sequences: " + ", ".join(missing_expectations))
    if unknown_expectations:
        raise ValueError("benchmark CSV contains unknown sequences: " + ", ".join(unknown_expectations))
    config = AuditConfig(
        function_library_data=json.dumps(pack),
        pfam_hmm_path=pfam_hmm_path,
        pfam_metadata_path=pfam_metadata_path,
        hmmscan_path=hmmscan_path,
    )
    results = analyze_records(records, config=config)
    per_sequence: list[dict[str, Any]] = []
    positive_count = 0
    negative_count = 0
    top1_correct = 0
    top5_correct = 0
    negative_rejected = 0
    domain_tp = domain_fp = domain_fn = 0
    site_tp = site_fp = site_fn = 0
    calibration: dict[str, dict[str, int]] = {}
    for result in results:
        expected = expectations[result.record.identifier]
        function_metric = result.metric_map().get("sequence_function_hypotheses")
        value = function_metric.value if function_metric and isinstance(function_metric.value, dict) else {}
        hypotheses = value.get("reported_hypotheses", [])
        best = value.get("best_hypothesis")
        predicted_ids = [str(item["entry_id"]) for item in hypotheses]
        expected_id = expected["expected_entry_id"]
        is_positive = expected_id is not None
        if is_positive:
            positive_count += 1
            top1 = bool(predicted_ids and predicted_ids[0] == expected_id)
            top5 = expected_id in predicted_ids[:5]
            top1_correct += int(top1)
            top5_correct += int(top5)
            confidence = str((best or {}).get("confidence") or "no_call")
            bucket = calibration.setdefault(confidence, {"count": 0, "correct": 0})
            bucket["count"] += 1
            bucket["correct"] += int(top1)
        else:
            negative_count += 1
            top1 = best is None
            top5 = top1
            negative_rejected += int(best is None)

        pfam_metric = result.metric_map().get("pfam_domain_analysis")
        if pfam_metric and isinstance(pfam_metric.value, dict):
            predicted_domains = {
                str(item["accession"]) for item in pfam_metric.value.get("accepted_hits", [])
            }
            domain_method = "Pfam gathering-threshold calls"
        else:
            predicted_domains = {
                str(item["accession"])
                for item in (best or {}).get("domains", [])
                if item.get("accession")
            }
            domain_method = "best curated relationship transfer"
        expected_domains = expected["expected_domains"]
        if expected_domains:
            domain_tp += len(predicted_domains & expected_domains)
            domain_fp += len(predicted_domains - expected_domains)
            domain_fn += len(expected_domains - predicted_domains)

        predicted_sites = {
            str(item.get("site_id"))
            for item in (best or {}).get("sites", [])
            if item.get("site_id") and item.get("state") != "preserved"
        }
        expected_sites = expected["expected_perturbed_sites"]
        if expected_sites or predicted_sites:
            site_tp += len(predicted_sites & expected_sites)
            site_fp += len(predicted_sites - expected_sites)
            site_fn += len(expected_sites - predicted_sites)
        per_sequence.append({
            "sequence_id": result.record.identifier,
            "expected_entry_id": expected_id,
            "expected_function": expected["expected_function"],
            "predicted_entry_id": predicted_ids[0] if predicted_ids else None,
            "predicted_function": (best or {}).get("function_name"),
            "top1_correct_or_negative_rejected": top1,
            "top5_correct_or_negative_rejected": top5,
            "confidence": (best or {}).get("confidence"),
            "relationship_tier": (best or {}).get("relationship_tier"),
            "aligned_identity": (best or {}).get("aligned_identity"),
            "predicted_domains": sorted(predicted_domains),
            "expected_domains": sorted(expected_domains),
            "domain_method": domain_method,
            "predicted_perturbed_sites": sorted(predicted_sites),
            "expected_perturbed_sites": sorted(expected_sites),
        })
    calibration_output = {
        key: {
            **counts,
            "observed_top1_accuracy": _safe_fraction(counts["correct"], counts["count"]),
        }
        for key, counts in sorted(calibration.items())
    }
    sequence_payload = "\n".join(
        f">{record.identifier}\n{record.sequence}" for record in sorted(records, key=lambda item: item.identifier)
    )
    expectation_payload = {
        identifier: {
            key: sorted(value) if isinstance(value, set) else value
            for key, value in expected.items()
        }
        for identifier, expected in sorted(expectations.items())
    }
    return {
        "schema_version": "protein-audit-function-benchmark/1.0",
        "pack": {
            "name": pack["name"],
            "entry_count": pack["entry_count"],
            "payload_sha256": (pack.get("integrity") or {}).get("payload_sha256"),
        },
        "input_sequence_sha256": hashlib.sha256(sequence_payload.encode("utf-8")).hexdigest(),
        "expectations_sha256": hashlib.sha256(
            json.dumps(expectation_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
        "sequence_count": len(records),
        "positive_count": positive_count,
        "negative_count": negative_count,
        "function_identification": {
            "top1_correct": top1_correct,
            "top1_accuracy": _safe_fraction(top1_correct, positive_count),
            "top5_correct": top5_correct,
            "top5_recall": _safe_fraction(top5_correct, positive_count),
            "negative_rejected": negative_rejected,
            "negative_rejection_rate": _safe_fraction(negative_rejected, negative_count),
        },
        "domain_detection": _prf(domain_tp, domain_fp, domain_fn),
        "perturbed_site_detection": _prf(site_tp, site_fp, site_fn),
        "confidence_calibration": calibration_output,
        "per_sequence": per_sequence,
        "interpretation": (
            "These results describe this benchmark set and function pack only. "
            "They are not a universal estimate of function-prediction accuracy."
        ),
    }


def benchmark_csv(result: dict[str, Any]) -> str:
    handle = io.StringIO(newline="")
    fields = [
        "sequence_id", "expected_entry_id", "expected_function", "predicted_entry_id", "predicted_function",
        "top1_correct_or_negative_rejected", "top5_correct_or_negative_rejected",
        "confidence", "relationship_tier", "aligned_identity", "predicted_domains",
        "expected_domains", "domain_method", "predicted_perturbed_sites",
        "expected_perturbed_sites",
    ]
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    for row in result["per_sequence"]:
        output = dict(row)
        for key in ("predicted_domains", "expected_domains", "predicted_perturbed_sites", "expected_perturbed_sites"):
            output[key] = ";".join(output[key])
        writer.writerow(output)
    return handle.getvalue()


def benchmark_html(result: dict[str, Any]) -> str:
    identification = result["function_identification"]
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(row['sequence_id']))}</td>"
        f"<td>{html.escape(str(row['expected_entry_id'] or 'negative'))}</td>"
        f"<td>{html.escape(str(row['predicted_entry_id'] or 'no call'))}</td>"
        f"<td>{'yes' if row['top1_correct_or_negative_rejected'] else 'no'}</td>"
        f"<td>{html.escape(str(row['confidence'] or '—'))}</td>"
        f"<td>{html.escape('; '.join(row['predicted_perturbed_sites']) or 'none')}</td>"
        "</tr>"
        for row in result["per_sequence"]
    )
    def display(value: Any) -> str:
        return "not assessed" if value is None else f"{value:.1%}" if isinstance(value, float) else str(value)
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Function benchmark</title>
<style>body{{font:16px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem;color:#17202a}}h1{{font-family:Georgia,serif}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:1rem}}.cards div{{padding:1rem;background:#eef4f1;border-radius:10px}}strong{{display:block;font-size:1.6rem}}table{{width:100%;border-collapse:collapse;margin-top:1rem}}th,td{{padding:.6rem;border-bottom:1px solid #ccd6d1;text-align:left}}small{{color:#52615b}}@media(max-width:800px){{.cards{{grid-template-columns:1fr 1fr}}}}</style></head><body>
<h1>{html.escape(str(result['pack']['name']))}: function benchmark</h1><p>{html.escape(result['interpretation'])}</p>
<div class="cards"><div><strong>{display(identification['top1_accuracy'])}</strong>Top-1 accuracy</div><div><strong>{display(identification['top5_recall'])}</strong>Top-5 recall</div><div><strong>{display(identification['negative_rejection_rate'])}</strong>Negative rejection</div><div><strong>{display(result['perturbed_site_detection']['f1'])}</strong>Site perturbation F1</div></div>
<h2>Per-sequence evidence</h2><table><thead><tr><th>Sequence</th><th>Expected</th><th>Predicted</th><th>Correct/rejected</th><th>Confidence</th><th>Perturbed sites</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Complete metrics</h2><pre>{html.escape(json.dumps({key: value for key, value in result.items() if key != 'per_sequence'}, indent=2, sort_keys=True))}</pre></body></html>"""


def write_function_benchmark(output_dir: str | Path, result: dict[str, Any]) -> dict[str, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": destination / "benchmark.json",
        "csv": destination / "benchmark.csv",
        "html": destination / "benchmark.html",
    }
    paths["json"].write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    paths["csv"].write_text(benchmark_csv(result), encoding="utf-8", newline="")
    paths["html"].write_text(benchmark_html(result), encoding="utf-8", newline="")
    return paths


def load_pack(path: str | Path) -> dict[str, Any]:
    return load_function_pack(path)
