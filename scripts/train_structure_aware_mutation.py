"""Train the compact structure-aware ProteinGym substitution head.

Development data stay outside the wheel.  The script compares the combined
sequence/structure model against an identically trained sequence-only ablation
on held-out sequence-similarity components before permitting ranking use.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import statistics
import sys
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from train_expanded_evidence_0_21 import (  # noqa: E402
    ENDPOINT_NAMES,
    PLATE_SIZE,
    _apply_calibration,
    _component_splits,
    _export_tree,
    _fit_calibration,
    _fit_classifier,
    _metrics,
    _plate,
    _raw_logits,
    _sample_assay,
    _similarity_components,
    _valid_dms_row,
)
from protein_audit.mutation_fitness import MUTATION_FEATURE_COUNT, mutation_fitness_dense_features  # noqa: E402
from protein_audit.structure import build_structure_context  # noqa: E402
from protein_audit.structure_fitness import (  # noqa: E402
    SCHEMA,
    STRUCTURE_FEATURE_COUNT,
    combined_structure_mutation_features,
)


def _assay_metrics(
    rows: list[dict[str, Any]], labels: np.ndarray, scores: np.ndarray, indices: np.ndarray
) -> dict[str, Any]:
    aucs: list[float] = []
    plates: list[dict[str, Any]] = []
    assays = sorted({rows[index]["assay"] for index in indices})
    for assay in assays:
        local = [int(index) for index in indices if rows[int(index)]["assay"] == assay]
        local_labels = labels[local].tolist()
        local_scores = scores[local].tolist()
        if len(set(local_labels)) == 2:
            aucs.append(float(roc_auc_score(local_labels, local_scores)))
        if len(local) >= PLATE_SIZE:
            plates.append(_plate(local_labels, local_scores))
    return {
        "assay_count": len(assays),
        "defined_assay_auc_count": len(aucs),
        "median_assay_roc_auc": statistics.median(aucs) if aucs else None,
        "plate_eligible_assay_count": len(plates),
        "median_first_96_positive_uplift": (
            statistics.median(item["positive_fraction_uplift"] for item in plates)
            if plates else None
        ),
        "per_assay_auc": aucs,
        "per_assay_plate_uplift": [item["positive_fraction_uplift"] for item in plates],
    }


def train(
    dms_archive: Path,
    metadata_path: Path,
    structure_archive: Path,
    output_model: Path,
    output_report: Path,
    assay_cap: int,
    output_predictions: Path | None = None,
    output_splits: Path | None = None,
    splits_manifest: Path | None = None,
) -> dict[str, Any]:
    metadata = pd.read_csv(metadata_path)
    metadata = metadata[metadata["DMS_id"].notna() & metadata["target_seq"].notna()].copy()
    metadata_by_assay = {str(row.DMS_id): row for row in metadata.itertuples()}
    endpoint_by_assay = {
        str(row.DMS_id): ENDPOINT_NAMES.get(str(row.coarse_selection_type), "other")
        for row in metadata.itertuples()
    }
    if splits_manifest is not None:
        # Cluster-disjoint manifest from scripts/audit_split_integrity_0_24.py.
        # The released splits join assays by shared UniProt identifier or 5-mer
        # sketch component, which is coarser than sequence identity and left 42%
        # of held assays with a >=30% identity neighbour in training.
        payload = json.loads(splits_manifest.read_text(encoding="utf-8"))
        assignments = {
            str(item["sequence_id"]): str(item["split"]) for item in payload["assignments"]
        }
        missing = sorted(set(metadata["DMS_id"].astype(str)) - set(assignments))
        if missing:
            raise ValueError(f"splits manifest is missing {len(missing)} assays: {missing[:5]}")
        components = {
            str(item["sequence_id"]): str(item["cluster_representative"])
            for item in payload["assignments"]
        }
        split_audit = {
            "method": payload["clustering"]["method"],
            "source_manifest": str(splits_manifest),
            "identity_threshold": payload["clustering"]["identity_threshold"],
            "coverage_threshold": payload["clustering"]["coverage_threshold"],
            "component_count": payload["clustering"]["cluster_count"],
            "split_assay_counts": payload["split_counts"],
            "full_remote_homology_claimed": False,
        }
    else:
        assignments, split_audit = _component_splits(metadata)
        components = _similarity_components(metadata)
    if output_splits is not None:
        split_rows = [
            {
                "assay": str(row.DMS_id),
                "component": components[str(row.DMS_id)],
                "split": assignments[str(row.DMS_id)],
                "uniprot_id": str(row.UniProt_ID),
                "endpoint": ENDPOINT_NAMES.get(str(row.coarse_selection_type), "other"),
                "target_length": len(str(row.target_seq).strip()),
            }
            for row in metadata.itertuples()
        ]
        split_payload = {
            "schema_version": "protein-audit-proteingym-split-manifest/1.0",
            "method": split_audit,
            "assignments": sorted(split_rows, key=lambda item: item["assay"]),
        }
        encoded = json.dumps(split_payload, indent=2, sort_keys=True).encode("utf-8")
        split_payload["assignment_sha256"] = hashlib.sha256(encoded).hexdigest()
        output_splits.parent.mkdir(parents=True, exist_ok=True)
        output_splits.write_text(
            json.dumps(split_payload, indent=2, sort_keys=True), encoding="utf-8"
        )
    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    structure_failures: dict[str, str] = {}
    context_cache: dict[tuple[str, str], dict[str, Any]] = {}
    observed_mutation_counts: list[int] = []

    with zipfile.ZipFile(structure_archive) as structures:
        structure_files = {
            Path(item.filename).stem: item
            for item in structures.infolist()
            if item.filename.lower().endswith(".pdb")
        }
        with zipfile.ZipFile(dms_archive) as assays:
            infos = sorted(
                (item for item in assays.infolist() if item.filename.endswith(".csv")),
                key=lambda item: item.filename,
            )
            for number, info in enumerate(infos, start=1):
                assay = Path(info.filename).stem
                row_meta = metadata_by_assay.get(assay)
                if row_meta is None or assay not in assignments:
                    continue
                uniprot = str(row_meta.UniProt_ID)
                target = str(row_meta.target_seq).strip().upper()
                structure_info = structure_files.get(uniprot)
                if structure_info is None:
                    structure_failures[assay] = f"no ProteinGym structure for {uniprot}"
                    continue
                cache_key = (uniprot, target)
                if cache_key not in context_cache:
                    try:
                        text = structures.read(structure_info).decode("utf-8")
                        context_cache[cache_key] = build_structure_context(
                            text, target, structure_kind="alphafold"
                        )
                    except (UnicodeDecodeError, ValueError) as exc:
                        structure_failures[assay] = str(exc)
                        continue
                context = context_cache[cache_key]
                with assays.open(info) as binary, io.TextIOWrapper(
                    binary, encoding="utf-8-sig", newline=""
                ) as text_handle:
                    sampled = _sample_assay(csv.DictReader(text_handle), assay_cap)
                retained = 0
                for raw in sampled:
                    parsed = _valid_dms_row(raw)
                    if parsed is None:
                        continue
                    reference, sequence, mutation_label, target_value, label, blosum = parsed
                    sequence_features = mutation_fitness_dense_features(
                        reference, sequence, mutation_label=mutation_label
                    )
                    combined = combined_structure_mutation_features(
                        reference, sequence, context, mutation_label=mutation_label
                    )
                    if (
                        len(sequence_features) != MUTATION_FEATURE_COUNT
                        or len(combined) != MUTATION_FEATURE_COUNT + STRUCTURE_FEATURE_COUNT
                    ):
                        continue
                    item = {
                        "assay": assay,
                        "endpoint": endpoint_by_assay.get(assay, "other"),
                        "mutation": mutation_label,
                        "sequence_features": np.asarray(sequence_features, dtype=np.float32),
                        "combined_features": np.asarray(combined, dtype=np.float32),
                        "label": label,
                        "target": target_value,
                        "blosum": blosum,
                        "mean_plddt": context.get("mean_plddt"),
                        "mapped_coverage": context.get("mapped_coverage"),
                    }
                    rows_by_split[assignments[assay]].append(item)
                    if assignments[assay] == "train":
                        observed_mutation_counts.append(mutation_label.count(":") + 1)
                    retained += 1
                print(
                    f"Structure {number}/{len(infos)} {assignments[assay]} {assay}: {retained:,}",
                    flush=True,
                )

    matrices = {
        feature_type: {
            split: np.stack([row[f"{feature_type}_features"] for row in rows]).astype(
                np.float32, copy=False
            )
            for split, rows in rows_by_split.items()
        }
        for feature_type in ("sequence", "combined")
    }
    labels = {
        split: np.asarray([row["label"] for row in rows], dtype=np.int8)
        for split, rows in rows_by_split.items()
    }
    heads: dict[str, Any] = {}
    report_heads: dict[str, Any] = {}
    prediction_rows = [
        {
            "assay": row["assay"],
            "endpoint": row["endpoint"],
            "mutation": row["mutation"],
            "label": int(row["label"]),
            "raw_dms_score": float(row["target"]),
            "blosum_score": float(row["blosum"]),
            "sequence_global_score": None,
            "structure_global_score": None,
            "sequence_endpoint_score": None,
            "structure_endpoint_score": None,
        }
        for row in rows_by_split["test"]
    ]
    for head_name in ("global", *ENDPOINT_NAMES.values()):
        indices = {
            split: np.asarray([
                index for index, row in enumerate(rows_by_split[split])
                if head_name == "global" or row["endpoint"] == head_name
            ], dtype=np.int64)
            for split in ("train", "valid", "test")
        }
        if min(map(len, indices.values())) == 0:
            continue
        train_labels = labels["train"][indices["train"]]
        if len(set(train_labels.tolist())) < 2:
            continue
        estimators = {
            kind: _fit_classifier(matrix["train"][indices["train"]], train_labels)
            for kind, matrix in matrices.items()
        }
        predictions: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
        combined_valid_logits = _raw_logits(
            estimators["combined"], matrices["combined"]["valid"][indices["valid"]]
        )
        slope, intercept, valid_probabilities = _fit_calibration(
            combined_valid_logits, labels["valid"][indices["valid"]]
        )
        predictions["combined"]["valid"] = valid_probabilities
        predictions["combined"]["test"] = _apply_calibration(
            _raw_logits(
                estimators["combined"], matrices["combined"]["test"][indices["test"]]
            ),
            slope,
            intercept,
        )
        for split in ("valid", "test"):
            predictions["sequence"][split] = estimators["sequence"].predict_proba(
                matrices["sequence"][split][indices[split]]
            )[:, 1]
        for local_index, test_index in enumerate(indices["test"]):
            destination = prediction_rows[int(test_index)]
            if head_name == "global":
                destination["sequence_global_score"] = float(
                    predictions["sequence"]["test"][local_index]
                )
                destination["structure_global_score"] = float(
                    predictions["combined"]["test"][local_index]
                )
            else:
                destination["sequence_endpoint_score"] = float(
                    predictions["sequence"]["test"][local_index]
                )
                destination["structure_endpoint_score"] = float(
                    predictions["combined"]["test"][local_index]
                )

        combined_test = _metrics(
            labels["test"][indices["test"]], predictions["combined"]["test"]
        )
        sequence_test = _metrics(
            labels["test"][indices["test"]], predictions["sequence"]["test"]
        )
        combined_breakdown = _assay_metrics(
            [rows_by_split["test"][int(index)] for index in indices["test"]],
            labels["test"][indices["test"]],
            predictions["combined"]["test"],
            np.arange(len(indices["test"]), dtype=np.int64),
        )
        sequence_breakdown = _assay_metrics(
            [rows_by_split["test"][int(index)] for index in indices["test"]],
            labels["test"][indices["test"]],
            predictions["sequence"]["test"],
            np.arange(len(indices["test"]), dtype=np.int64),
        )
        combined_test.update({
            key: value for key, value in combined_breakdown.items()
            if not key.startswith("per_assay")
        })
        sequence_test.update({
            key: value for key, value in sequence_breakdown.items()
            if not key.startswith("per_assay")
        })
        assay_auc_wins = sum(
            combined > sequence
            for combined, sequence in zip(
                combined_breakdown["per_assay_auc"],
                sequence_breakdown["per_assay_auc"],
                strict=True,
            )
        )
        plate_wins = sum(
            combined > sequence
            for combined, sequence in zip(
                combined_breakdown["per_assay_plate_uplift"],
                sequence_breakdown["per_assay_plate_uplift"],
                strict=True,
            )
        )
        release_gate = bool(
            len(indices["test"]) >= 100
            and (combined_test["roc_auc"] or 0.0) > (sequence_test["roc_auc"] or 0.0)
            and (combined_test["median_assay_roc_auc"] or 0.0)
            >= (sequence_test["median_assay_roc_auc"] or 0.0)
            and (combined_test["median_first_96_positive_uplift"] or 0.0)
            >= (sequence_test["median_first_96_positive_uplift"] or 0.0)
            and assay_auc_wins > combined_test["defined_assay_auc_count"] / 2
        )
        probability_gate = bool((combined_test["brier_skill_vs_prevalence"] or 0.0) > 0.0)
        estimator = estimators["combined"]
        train_matrix = matrices["combined"]["train"][indices["train"]]
        train_predictions = estimator.predict_proba(train_matrix)[:, 1]
        low = np.quantile(train_matrix, 0.01, axis=0)
        high = np.quantile(train_matrix, 0.99, axis=0)
        validation = {
            "validation_similarity_component_split": _metrics(
                labels["valid"][indices["valid"]], predictions["combined"]["valid"]
            ),
            "untouched_test_similarity_component_split": combined_test,
            "identical_split_sequence_only_ablation": sequence_test,
            "structure_minus_sequence_auc": (
                (combined_test["roc_auc"] or 0.0) - (sequence_test["roc_auc"] or 0.0)
            ),
            "assay_auc_wins_over_sequence": assay_auc_wins,
            "plate_uplift_wins_over_sequence": plate_wins,
            "release_gates": {
                "rank_score_release_gate_passed": release_gate,
                "calibrated_probability_beats_prevalence_brier": probability_gate,
            },
        }
        heads[head_name] = {
            "endpoint": "all ProteinGym endpoint classes" if head_name == "global" else head_name,
            "baseline": float(estimator._baseline_prediction[0, 0]),
            "trees": [_export_tree(stage[0]) for stage in estimator._predictors],
            "feature_central_98pct_low": [float(value) for value in low],
            "feature_central_98pct_high": [float(value) for value in high],
            "training_prediction_quantiles": [
                float(value) for value in np.quantile(train_predictions, np.linspace(0, 1, 1001))
            ],
            "calibration": {
                "method": "Platt calibration on held-out validation components",
                "slope": slope,
                "intercept": intercept,
                "probability_release_gate_passed": probability_gate,
            },
            "release_gate_passed": release_gate,
            "validation": validation,
        }
        report_heads[head_name] = {
            "training_rows": len(indices["train"]),
            "validation_rows": len(indices["valid"]),
            "test_rows": len(indices["test"]),
            **validation,
        }
        print(
            f"Head {head_name}: structure AUC={combined_test['roc_auc']:.6f}; "
            f"sequence={sequence_test['roc_auc']:.6f}; gate={release_gate}",
            flush=True,
        )

    if "global" not in heads:
        raise RuntimeError("global structure-aware head was not fitted")
    model = {
        "schema_version": SCHEMA,
        "model_id": "proteingym-v1.3-af2-microenvironment-hgb-v1",
        "feature_count": MUTATION_FEATURE_COUNT + STRUCTURE_FEATURE_COUNT,
        "heads": heads,
        "applicability": {
            "observed_maximum_mutations": max(observed_mutation_counts),
            "variant_types": ["substitution"],
            "minimum_structure_mapping_coverage": 0.90,
            "minimum_structure_mapping_identity": 0.90,
            "minimum_alphafold_mean_plddt": 70.0,
        },
        "training_scope": {
            "source": "ProteinGym v1.3 substitutions plus ProteinGym AlphaFold2 parent structures",
            "assay_balancing": f"deterministic class-aware maximum {assay_cap} variants per assay",
            "split": split_audit,
            "structure_assumption": "parent backbone used for variants; no claim that mutations preserve the backbone",
        },
        "validation": report_heads["global"],
        "release_gate_passed": bool(heads["global"]["release_gate_passed"]),
    }
    output_model.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_model, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(model, handle, separators=(",", ":"), sort_keys=True)
    report = {
        "sampled_rows": {key: len(value) for key, value in rows_by_split.items()},
        "structure_count": len(context_cache),
        "structure_failure_count": len(structure_failures),
        "structure_failures": structure_failures,
        "heads": report_heads,
        "model_bytes": output_model.stat().st_size,
        "model_release_gate_passed": model["release_gate_passed"],
        "claim_limit": (
            "held sequence-similarity components reduce obvious family leakage but do not prove "
            "remote-homology separation; AlphaFold parent backbones are assumed fixed for mutations"
        ),
    }
    output_report.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    if output_predictions is not None:
        output_predictions.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = list(prediction_rows[0])
        with gzip.open(output_predictions, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(prediction_rows)
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dms-archive", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--structures", type=Path, required=True)
    parser.add_argument("--output-model", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    parser.add_argument("--output-predictions", type=Path)
    parser.add_argument("--output-splits", type=Path)
    parser.add_argument(
        "--splits-manifest", type=Path,
        help="cluster-disjoint split manifest to use instead of the sketch-component rule",
    )
    parser.add_argument("--assay-cap", type=int, default=5000)
    args = parser.parse_args()
    train(
        args.dms_archive, args.metadata, args.structures,
        args.output_model, args.output_report, args.assay_cap,
        args.output_predictions, args.output_splits, args.splits_manifest,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
