"""Train and release-gate the compact v0.23 evolutionary ensemble."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import statistics
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_paired_predictions_0_23 import (  # noqa: E402
    _method_metrics,
    _paired_bootstrap,
    _wins,
)
from train_expanded_evidence_0_21 import (  # noqa: E402
    ENDPOINT_NAMES,
    _apply_calibration,
    _export_tree,
    _fit_calibration,
    _fit_classifier,
    _metrics,
    _raw_logits,
)
from protein_audit.evolution import EVOLUTION_FEATURE_COUNT, FEATURE_NAMES  # noqa: E402
from protein_audit.mutation_fitness import MUTATION_FEATURE_COUNT  # noqa: E402
from protein_audit.structure_fitness import STRUCTURE_FEATURE_COUNT  # noqa: E402


METHODS = (
    "sequence_only",
    "structure_only",
    "evolution_only",
    "sequence_structure",
    "sequence_evolution",
    "structure_evolution",
    "sequence_structure_evolution",
)


def _matrices(cache: Any, split: str) -> dict[str, np.ndarray]:
    combined = cache[f"combined_{split}"]
    evolution = cache[f"evolution_{split}"]
    sequence = combined[:, :MUTATION_FEATURE_COUNT]
    structure = combined[:, MUTATION_FEATURE_COUNT:]
    return {
        "sequence_only": sequence,
        "structure_only": structure,
        "evolution_only": evolution,
        "sequence_structure": combined,
        "sequence_evolution": np.concatenate((sequence, evolution), axis=1),
        "structure_evolution": np.concatenate((structure, evolution), axis=1),
        "sequence_structure_evolution": np.concatenate((combined, evolution), axis=1),
    }


def _per_assay(labels: np.ndarray, scores: np.ndarray, assays: np.ndarray) -> tuple[dict, dict]:
    indices = {
        assay: np.flatnonzero(assays == assay) for assay in sorted(set(assays.tolist()))
    }
    return _method_metrics(labels, scores, indices)


def _passes_incremental_gate(candidate: dict, baseline: dict, wins: dict) -> bool:
    return bool(
        candidate["global_roc_auc"] > baseline["global_roc_auc"]
        and candidate["median_assay_roc_auc"] >= baseline["median_assay_roc_auc"]
        and (candidate["median_first_96_positive_uplift"] or -1.0)
        >= (baseline["median_first_96_positive_uplift"] or -1.0)
        and wins["wins"] > wins["losses"]
    )


def train(cache_path: Path, output_model: Path, output_report: Path, output_predictions: Path) -> dict:
    cache = np.load(cache_path, allow_pickle=False)
    matrices = {split: _matrices(cache, split) for split in ("train", "valid", "test")}
    labels = {split: cache[f"label_{split}"] for split in ("train", "valid", "test")}
    assays = {split: cache[f"assay_{split}"] for split in ("train", "valid", "test")}
    endpoints = {split: cache[f"endpoint_{split}"] for split in ("train", "valid", "test")}

    global_estimators = {
        method: _fit_classifier(matrices["train"][method], labels["train"])
        for method in METHODS
    }
    global_scores = {
        method: estimator.predict_proba(matrices["test"][method])[:, 1]
        for method, estimator in global_estimators.items()
    }
    method_report: dict[str, Any] = {}
    per_assay: dict[str, Any] = {}
    for method in METHODS:
        metrics, breakdown = _per_assay(labels["test"], global_scores[method], assays["test"])
        method_report[method] = metrics
        per_assay[method] = breakdown
    baseline_name = "sequence_structure"
    baseline = method_report[baseline_name]
    for offset, method in enumerate(METHODS):
        comparison = _wins(per_assay[method], per_assay[baseline_name])
        method_report[method]["assay_auc_vs_sequence_structure"] = comparison
        method_report[method]["paired_bootstrap_vs_sequence_structure"] = _paired_bootstrap(
            per_assay[method], per_assay[baseline_name], 2000, 23023 + offset
        )

    evolution_signal_gate = bool(
        method_report["evolution_only"]["global_roc_auc"]
        > method_report["sequence_only"]["global_roc_auc"]
        and method_report["evolution_only"]["median_assay_roc_auc"]
        > method_report["sequence_only"]["median_assay_roc_auc"]
        and (
            method_report["evolution_only"]["median_first_96_positive_uplift"] or -1.0
        ) >= (
            method_report["sequence_only"]["median_first_96_positive_uplift"] or -1.0
        )
    )
    final_name = "sequence_structure_evolution"
    final_incremental_gate = _passes_incremental_gate(
        method_report[final_name],
        baseline,
        method_report[final_name]["assay_auc_vs_sequence_structure"],
    )

    head_models: dict[str, Any] = {}
    endpoint_report: dict[str, Any] = {}
    prediction_endpoint = np.full(len(labels["test"]), np.nan, dtype=np.float64)
    for head in ("global", *sorted(set(ENDPOINT_NAMES.values()))):
        indices = {
            split: (
                np.arange(len(labels[split]), dtype=np.int64)
                if head == "global"
                else np.flatnonzero(endpoints[split] == head)
            )
            for split in ("train", "valid", "test")
        }
        if min(len(value) for value in indices.values()) == 0:
            continue
        train_y = labels["train"][indices["train"]]
        if len(np.unique(train_y)) < 2:
            continue
        if head == "global":
            final_estimator = global_estimators[final_name]
            baseline_estimator = global_estimators[baseline_name]
        else:
            final_estimator = _fit_classifier(
                matrices["train"][final_name][indices["train"]], train_y
            )
            baseline_estimator = _fit_classifier(
                matrices["train"][baseline_name][indices["train"]], train_y
            )
        valid_logits = _raw_logits(
            final_estimator, matrices["valid"][final_name][indices["valid"]]
        )
        slope, intercept, _ = _fit_calibration(
            valid_logits, labels["valid"][indices["valid"]]
        )
        final_scores = _apply_calibration(
            _raw_logits(final_estimator, matrices["test"][final_name][indices["test"]]),
            slope,
            intercept,
        )
        baseline_scores = baseline_estimator.predict_proba(
            matrices["test"][baseline_name][indices["test"]]
        )[:, 1]
        if head != "global":
            prediction_endpoint[indices["test"]] = final_scores
        local_assays = assays["test"][indices["test"]]
        final_metrics, final_assay = _per_assay(
            labels["test"][indices["test"]], final_scores, local_assays
        )
        baseline_metrics, baseline_assay = _per_assay(
            labels["test"][indices["test"]], baseline_scores, local_assays
        )
        comparison = _wins(final_assay, baseline_assay)
        gate = _passes_incremental_gate(final_metrics, baseline_metrics, comparison)
        train_matrix = matrices["train"][final_name][indices["train"]]
        train_prediction = final_estimator.predict_proba(train_matrix)[:, 1]
        endpoint_report[head] = {
            "final": final_metrics,
            "v0.22_sequence_structure": baseline_metrics,
            "assay_auc_comparison": comparison,
            "paired_bootstrap": _paired_bootstrap(final_assay, baseline_assay, 2000, 24023),
            "release_gate_passed": gate,
        }
        head_models[head] = {
            "endpoint": "all ProteinGym endpoint classes" if head == "global" else head,
            "baseline": float(final_estimator._baseline_prediction[0, 0]),
            "trees": [_export_tree(stage[0]) for stage in final_estimator._predictors],
            "feature_central_98pct_low": [
                float(value) for value in np.quantile(train_matrix, 0.01, axis=0)
            ],
            "feature_central_98pct_high": [
                float(value) for value in np.quantile(train_matrix, 0.99, axis=0)
            ],
            "training_prediction_quantiles": [
                float(value)
                for value in np.quantile(train_prediction, np.linspace(0, 1, 1001))
            ],
            "calibration": {
                "method": "Platt calibration on held-out validation components",
                "slope": slope,
                "intercept": intercept,
                "probability_release_gate_passed": bool(
                    (_metrics(labels["test"][indices["test"]], final_scores).get("brier_skill_vs_prevalence") or 0.0) > 0.0
                ),
            },
            "release_gate_passed": gate,
            "validation": endpoint_report[head],
        }
        print(
            f"Head {head}: final={final_metrics['global_roc_auc']:.6f}; "
            f"v022={baseline_metrics['global_roc_auc']:.6f}; gate={gate}", flush=True
        )

    # The global final head may rank only when the incremental gate passed.
    head_models["global"]["release_gate_passed"] = final_incremental_gate
    endpoint_report["global"]["release_gate_passed"] = final_incremental_gate
    model = {
        "schema_version": "protein-audit-evolution-structure-mutation-fitness/1.0",
        "model_id": "proteingym-v1.3-sequence-structure-weighted-msa-hgb-v1",
        "feature_count": MUTATION_FEATURE_COUNT + STRUCTURE_FEATURE_COUNT + EVOLUTION_FEATURE_COUNT,
        "evolution_feature_names": list(FEATURE_NAMES),
        "heads": head_models,
        "applicability": {
            "variant_types": ["substitution"],
            "evolution_required_for_this_head": True,
            "missing_evolution_policy": "abstain; fall back to independently gated v0.22 head",
            "minimum_mutation_position_coverage": 1.0,
            "representative_propagation_requires_recorded_identity_and_alignment_coverage": True,
        },
        "training_scope": {
            "source": "ProteinGym v1.3 substitutions, parent AlphaFold2 structures, and official weighted ProteinGym MSAs",
            "split": json.loads(str(cache["audit_json"])).get("split"),
            "claim_limit": "Retrospective held-component benchmark; no prospective wet-lab validation and no deep-MSA inference claim.",
        },
        "release_gate_passed": final_incremental_gate,
        "evolution_signal_gate_passed": evolution_signal_gate,
    }
    output_model.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_model, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(model, handle, separators=(",", ":"), sort_keys=True)

    report = {
        "schema_version": "protein-audit-v023-evolution-training-report/1.0",
        "cache": str(cache_path),
        "rows": {split: len(labels[split]) for split in labels},
        "methods": method_report,
        "endpoints": endpoint_report,
        "release_gates": {
            "evolution_signal_vs_sequence": evolution_signal_gate,
            "final_incremental_vs_v0.22": final_incremental_gate,
            "endpoint_heads": {head: item["release_gate_passed"] for head, item in endpoint_report.items()},
        },
        "model_bytes": output_model.stat().st_size,
    }
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    fields = [
        "assay", "endpoint", "mutation", "label", "raw_dms_score", "blosum_score",
        *[f"{method}_score" for method in METHODS], "final_endpoint_score",
    ]
    # Accessing a compressed NPZ member through NpzFile repeatedly reopens and
    # decompresses that member. Materialise the four export columns once; doing
    # this inside the row loop turns a 119k-row export into hours of avoidable IO.
    mutation_test = cache["mutation_test"]
    target_test = cache["target_test"]
    blosum_test = cache["blosum_test"]
    with gzip.open(output_predictions, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for index in range(len(labels["test"])):
            writer.writerow({
                "assay": str(assays["test"][index]),
                "endpoint": str(endpoints["test"][index]),
                "mutation": str(mutation_test[index]),
                "label": int(labels["test"][index]),
                "raw_dms_score": float(target_test[index]),
                "blosum_score": float(blosum_test[index]),
                **{f"{method}_score": float(global_scores[method][index]) for method in METHODS},
                "final_endpoint_score": (
                    float(prediction_endpoint[index]) if np.isfinite(prediction_endpoint[index]) else None
                ),
            })
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output-model", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    parser.add_argument("--output-predictions", type=Path, required=True)
    args = parser.parse_args()
    train(args.cache, args.output_model, args.output_report, args.output_predictions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
