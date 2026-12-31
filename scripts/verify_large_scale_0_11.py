"""Independent integrity checks for the retained Protein Audit 0.11 scale run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    results_path = args.run / "results.json"
    results = json.loads(results_path.read_text(encoding="utf-8"))
    checks: dict[str, bool] = {}

    tape = results["tape_all_splits"]
    checks["tape_rows_68977"] = tape["total_rows"] == 68_977
    checks["untouched_test_rows_12851"] = tape["splits"]["test"]["rows"] == 12_851
    checks["untouched_test_spearman_at_least_0_55"] = tape["splits"]["test"]["spearman"] >= 0.55
    checks["test_error_band_not_misreported_as_80pct_coverage"] = tape["splits"]["test"]["validation_error_reference_band_coverage"] < 0.80

    synthetic = results["synthetic_mixed_length_scale"]
    checks["synthetic_rows_100000"] = synthetic["rows"] == 100_000
    checks["synthetic_status_counts_complete"] = sum(synthetic["status_counts"].values()) == 100_000
    checks["synthetic_applicability_exact"] = (
        synthetic["status_counts"]["predicted_model_score"]
        == synthetic["expected_explicit_in_domain_rows"]
    )

    fusion = results["fusion_safety_scale"]
    checks["fusion_rows_10000"] = fusion["rows"] == 10_000
    for name, value in fusion["checks"].items():
        checks[f"fusion_{name}_all"] = value == fusion["rows"]

    proteomes = results["five_reviewed_proteomes"]
    checks["reviewed_proteome_rows_12756"] = proteomes["total_rows"] == 12_756
    checks["reviewed_proteome_status_counts_complete"] = all(
        sum(dataset["status_counts"].values()) == dataset["rows"]
        for dataset in proteomes["datasets"].values()
    )

    campaign_files: dict[str, object] = {}
    directory_by_name = {
        "diversity_gate_0_90": "untouched-test-campaign-diverse",
        "exact_duplicate_gate_only": "untouched-test-campaign-ranked",
    }
    for name, expected in results["untouched_test_campaigns"].items():
        root = args.run / directory_by_name[name] / "screen"
        ranked, plate = _csv(root / "ranked.csv"), _csv(root / "plate-96.csv")
        manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        checks[f"{name}_ranked_rows"] = len(ranked) == expected["ranked_rows"] == 12_851
        checks[f"{name}_selected_rows"] = len(plate) == expected["selected_rows"]
        checks[f"{name}_selected_sequences_unique"] = len({row["sequence"] for row in plate}) == len(plate)
        checks[f"{name}_manifest_selected_agrees"] = manifest["campaign"]["selected_count"] == len(plate)
        checks[f"{name}_new_error_field_present"] = bool(ranked) and "stability_validation_error_80" in ranked[0]
        checks[f"{name}_old_uncertainty_field_absent"] = bool(ranked) and "stability_uncertainty_80" not in ranked[0]
        campaign_files[name] = {
            "ranked_sha256": _sha256(root / "ranked.csv"),
            "plate_sha256": _sha256(root / "plate-96.csv"),
            "manifest_sha256": _sha256(root / "manifest.json"),
        }
    exact = results["untouched_test_campaigns"]["exact_duplicate_gate_only"]
    diverse = results["untouched_test_campaigns"]["diversity_gate_0_90"]
    checks["rank_only_plate_enriched"] = exact["one_sided_empirical_p"] <= 0.001
    checks["diversity_gate_shortfill_recorded"] = diverse["selected_rows"] == 17 and diverse["shortfall"] == 79

    failed = sorted(name for name, passed in checks.items() if not passed)
    verification = {
        "schema_version": "protein-audit-large-scale-verification/1.0",
        "all_checks_passed": not failed,
        "check_count": len(checks), "failed_checks": failed,
        "checks": checks, "results_sha256": _sha256(results_path),
        "campaign_files": campaign_files,
    }
    args.output.write_text(json.dumps(verification, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="")
    print(json.dumps(verification, indent=2, sort_keys=True))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
