"""Train the v0.21 endpoint-aware ProteinGym and SGC/RP3 evidence heads.

This is a development-only reproducibility script. Training sources are not
shipped in the installable package.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import heapq
import io
import json
import math
import statistics
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd
from scipy.stats import hypergeom
from sklearn.ensemble import HistGradientBoostingClassifier
import sklearn.ensemble._hist_gradient_boosting.binning as binning
import sklearn.ensemble._hist_gradient_boosting.gradient_boosting as gradient_boosting
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, brier_score_loss, roc_auc_score

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from protein_audit.developability import DEFAULT_MODEL_NAME as DEVELOPABILITY_MODEL, _head_prediction, _load_model as load_developability_model  # noqa: E402
from protein_audit.first_plate import _BLOSUM62  # noqa: E402
from protein_audit.mutation_fitness import MUTATION_FEATURE_COUNT, SCHEMA as MUTATION_SCHEMA, mutation_fitness_dense_features, parse_proteingym_mutations, reconstruct_reference  # noqa: E402
from protein_audit.protein_sol import predict_protein_sol  # noqa: E402
from protein_audit.sequence import sequence_sketch  # noqa: E402
from protein_audit.stability import stability_features  # noqa: E402


binning._openmp_effective_n_threads = lambda *args, **kwargs: 1
gradient_boosting._openmp_effective_n_threads = lambda *args, **kwargs: 1
CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
PLATE_SIZE = 96
ENDPOINT_NAMES = {
    "Activity": "activity",
    "Binding": "binding",
    "Expression": "expression",
    "Stability": "stability",
    "OrganismalFitness": "organismal_fitness",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _metrics(labels: list[int] | np.ndarray, probabilities: list[float] | np.ndarray) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int8)
    p = np.asarray(probabilities, dtype=np.float64)
    predicted = (p >= 0.5).astype(np.int8)
    prevalence = float(y.mean()) if len(y) else None
    brier = float(brier_score_loss(y, p)) if len(y) else None
    baseline_brier = prevalence * (1.0 - prevalence) if prevalence is not None else None
    return {
        "rows": int(len(y)),
        "positive_fraction": prevalence,
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y.tolist())) == 2 else None,
        "average_precision": float(average_precision_score(y, p)) if len(y) else None,
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y, predicted)) if len(y) else None,
        "brier_score": brier,
        "prevalence_only_brier_score": baseline_brier,
        "brier_skill_vs_prevalence": (
            1.0 - brier / baseline_brier if baseline_brier and brier is not None else None
        ),
    }


def _plate(labels: list[int], scores: list[float]) -> dict[str, Any]:
    count = min(PLATE_SIZE, len(labels))
    order = sorted(range(len(labels)), key=lambda index: (-scores[index], index))[:count]
    successes = sum(labels[index] for index in order)
    population = sum(labels)
    return {
        "selected_count": count,
        "selected_positive_fraction": successes / count if count else None,
        "population_positive_fraction": population / len(labels) if labels else None,
        "positive_fraction_uplift": successes / count - population / len(labels) if count and labels else None,
        "one_sided_hypergeometric_p": float(hypergeom.sf(successes - 1, len(labels), population, count)) if count else None,
    }


def _export_tree(predictor: Any) -> dict[str, list[Any]]:
    nodes = predictor.nodes
    return {
        "feature": [int(value) for value in nodes["feature_idx"]],
        "threshold": [float(value) for value in nodes["num_threshold"]],
        "left": [int(value) for value in nodes["left"]],
        "right": [int(value) for value in nodes["right"]],
        "value": [float(value) for value in nodes["value"]],
        "leaf": [bool(value) for value in nodes["is_leaf"]],
    }


def _fit_classifier(matrix: np.ndarray, labels: np.ndarray, *, iterations: int = 120) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=iterations,
        max_leaf_nodes=15,
        min_samples_leaf=30,
        l2_regularization=5.0,
        learning_rate=0.06,
        random_state=42,
        class_weight="balanced",
    ).fit(matrix, labels)


def _raw_logits(estimator: HistGradientBoostingClassifier, matrix: np.ndarray) -> np.ndarray:
    probabilities = np.clip(estimator.predict_proba(matrix)[:, 1], 1e-7, 1.0 - 1e-7)
    return np.log(probabilities / (1.0 - probabilities))


def _fit_calibration(raw_logits: np.ndarray, labels: np.ndarray) -> tuple[float, float, np.ndarray]:
    calibrator = LogisticRegression(C=1.0, random_state=42).fit(raw_logits.reshape(-1, 1), labels)
    probabilities = calibrator.predict_proba(raw_logits.reshape(-1, 1))[:, 1]
    return float(calibrator.coef_[0, 0]), float(calibrator.intercept_[0]), probabilities


def _apply_calibration(raw_logits: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    values = np.clip(slope * raw_logits + intercept, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-values))


class _UnionFind:
    def __init__(self, values: list[str]):
        self.parent = {value: value for value in values}

    def find(self, value: str) -> str:
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def _similarity_components(metadata: pd.DataFrame) -> dict[str, str]:
    records = {
        str(row.DMS_id): (str(row.UniProt_ID), str(row.target_seq).strip().upper())
        for row in metadata.itertuples()
    }
    identifiers = sorted(records)
    union = _UnionFind(identifiers)
    by_uniprot: dict[str, list[str]] = defaultdict(list)
    for identifier, (uniprot, _) in records.items():
        by_uniprot[uniprot].append(identifier)
    for members in by_uniprot.values():
        for member in members[1:]:
            union.union(members[0], member)
    sketches = {identifier: set(sequence_sketch(sequence, 128)) for identifier, (_, sequence) in records.items()}
    for number, left in enumerate(identifiers):
        left_sequence = records[left][1]
        for right in identifiers[number + 1:]:
            right_sequence = records[right][1]
            if min(len(left_sequence), len(right_sequence)) / max(len(left_sequence), len(right_sequence), 1) < 0.5:
                continue
            intersection = len(sketches[left] & sketches[right])
            union_size = len(sketches[left] | sketches[right])
            if intersection / max(union_size, 1) >= 0.10:
                union.union(left, right)
    return {identifier: union.find(identifier) for identifier in identifiers}


def _component_splits(metadata: pd.DataFrame) -> tuple[dict[str, str], dict[str, Any]]:
    components = _similarity_components(metadata)
    component_members: dict[str, list[str]] = defaultdict(list)
    for assay, component in components.items():
        component_members[component].append(assay)
    assignments: dict[str, str] = {}
    split_assays = Counter()
    split_components = Counter()
    for component, members in sorted(component_members.items()):
        bucket = int(hashlib.sha256(("proteingym-v1.3-sequence-component:" + component).encode()).hexdigest()[:8], 16) % 100
        assignment = "train" if bucket < 70 else "valid" if bucket < 85 else "test"
        split_components[assignment] += 1
        for assay in members:
            assignments[assay] = assignment
            split_assays[assignment] += 1
    return assignments, {
        "method": "same UniProt identifiers plus connected 128-value bottom-k 5-mer sketch components at Jaccard >= 0.10 and length ratio >= 0.50",
        "full_remote_homology_claimed": False,
        "component_count": len(component_members),
        "split_component_counts": dict(split_components),
        "split_assay_counts": dict(split_assays),
        "largest_component_assays": max(map(len, component_members.values())),
    }


def _valid_dms_row(row: dict[str, str]) -> tuple[str, str, str, float, int, float] | None:
    sequence = str(row.get("mutated_sequence") or "").strip().upper()
    mutation_label = str(row.get("mutant") or "").strip()
    mutations = parse_proteingym_mutations(mutation_label)
    if not sequence or set(sequence) - CANONICAL or not mutations:
        return None
    reference = reconstruct_reference(sequence, mutations)
    if reference is None:
        return None
    try:
        target = float(row["DMS_score"])
        label = int(float(row["DMS_score_bin"]))
    except (KeyError, TypeError, ValueError):
        return None
    if label not in (0, 1) or not math.isfinite(target):
        return None
    blosum = float(sum(_BLOSUM62[(left, right)] - _BLOSUM62[(left, left)] for _, left, right in mutations))
    return reference, sequence, mutation_label, target, label, blosum


def _sample_assay(rows: Iterable[dict[str, str]], cap: int) -> list[dict[str, str]]:
    """Keep a deterministic, bounded, approximately class-balanced assay sample."""
    limit = max(1, cap // 2)
    by_label: dict[int, list[tuple[int, int, dict[str, str]]]] = {0: [], 1: []}
    counter = 0
    for row in rows:
        try:
            label = int(float(row["DMS_score_bin"]))
        except (KeyError, TypeError, ValueError):
            continue
        if label not in by_label:
            continue
        counter += 1
        key = int(hashlib.sha256(str(row.get("mutant") or counter).encode()).hexdigest()[:16], 16)
        entry = (-key, counter, row)
        values = by_label[label]
        if len(values) < limit:
            heapq.heappush(values, entry)
        elif entry > values[0]:
            heapq.heapreplace(values, entry)
    return [row for values in by_label.values() for _, _, row in values]


def train_proteingym(archive_path: Path, metadata_path: Path, output_path: Path, assay_cap: int) -> dict[str, Any]:
    metadata = pd.read_csv(metadata_path)
    metadata = metadata[metadata["DMS_id"].notna() & metadata["target_seq"].notna()].copy()
    endpoint_by_assay = {
        str(row.DMS_id): ENDPOINT_NAMES.get(str(row.coarse_selection_type), "other")
        for row in metadata.itertuples()
    }
    assignments, split_audit = _component_splits(metadata)
    rows_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "valid": [], "test": []}
    per_assay: dict[str, list[dict[str, Any]]] = defaultdict(list)
    observed_lengths: list[int] = []
    observed_mutations: list[int] = []
    with zipfile.ZipFile(archive_path) as archive:
        infos = sorted((item for item in archive.infolist() if item.filename.endswith(".csv")), key=lambda item: item.filename)
        for number, info in enumerate(infos, start=1):
            assay = Path(info.filename).stem
            if assay not in assignments:
                continue
            with archive.open(info) as binary, io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as text_handle:
                sampled = _sample_assay(
                    csv.DictReader(text_handle),
                    assay_cap,
                )
            retained = 0
            for raw in sampled:
                parsed = _valid_dms_row(raw)
                if parsed is None:
                    continue
                reference, sequence, mutation_label, target, label, blosum = parsed
                features = mutation_fitness_dense_features(reference, sequence, mutation_label=mutation_label)
                if len(features) != MUTATION_FEATURE_COUNT:
                    continue
                item = {
                    "assay": assay,
                    "endpoint": endpoint_by_assay.get(assay, "other"),
                    "features": np.asarray(features, dtype=np.float32),
                    "label": label,
                    "target": target,
                    "blosum": blosum,
                }
                rows_by_split[assignments[assay]].append(item)
                per_assay[assay].append(item)
                if assignments[assay] == "train":
                    observed_lengths.append(len(reference))
                    observed_mutations.append(len(parse_proteingym_mutations(mutation_label)))
                retained += 1
            print(f"ProteinGym {number}/{len(infos)} {assignments[assay]} {assay}: {retained:,}", flush=True)

    matrices = {
        split: np.stack([row["features"] for row in rows]).astype(np.float32, copy=False)
        for split, rows in rows_by_split.items()
    }
    labels = {
        split: np.asarray([row["label"] for row in rows], dtype=np.int8)
        for split, rows in rows_by_split.items()
    }
    heads: dict[str, Any] = {}
    report_heads: dict[str, Any] = {}
    for head_name in ("global", *ENDPOINT_NAMES.values()):
        train_indices = np.asarray([
            index for index, row in enumerate(rows_by_split["train"])
            if head_name == "global" or row["endpoint"] == head_name
        ], dtype=np.int64)
        valid_indices = np.asarray([
            index for index, row in enumerate(rows_by_split["valid"])
            if head_name == "global" or row["endpoint"] == head_name
        ], dtype=np.int64)
        test_indices = np.asarray([
            index for index, row in enumerate(rows_by_split["test"])
            if head_name == "global" or row["endpoint"] == head_name
        ], dtype=np.int64)
        if min(len(train_indices), len(valid_indices), len(test_indices)) == 0 or len(set(labels["train"][train_indices].tolist())) < 2:
            continue
        estimator = _fit_classifier(matrices["train"][train_indices], labels["train"][train_indices])
        valid_logits = _raw_logits(estimator, matrices["valid"][valid_indices])
        slope, intercept, valid_probabilities = _fit_calibration(valid_logits, labels["valid"][valid_indices])
        test_logits = _raw_logits(estimator, matrices["test"][test_indices])
        test_probabilities = _apply_calibration(test_logits, slope, intercept)
        validation_metrics = _metrics(labels["valid"][valid_indices], valid_probabilities)
        test_metrics = _metrics(labels["test"][test_indices], test_probabilities)
        assay_aucs: list[float] = []
        model_plates: list[dict[str, Any]] = []
        blosum_plates: list[dict[str, Any]] = []
        test_assays = sorted({rows_by_split["test"][index]["assay"] for index in test_indices})
        for assay in test_assays:
            local = [index for index in test_indices if rows_by_split["test"][index]["assay"] == assay]
            local_labels = labels["test"][local].tolist()
            local_logits = _raw_logits(estimator, matrices["test"][local])
            local_scores = _apply_calibration(local_logits, slope, intercept).tolist()
            if len(set(local_labels)) == 2:
                assay_aucs.append(float(roc_auc_score(local_labels, local_scores)))
            if len(local) >= PLATE_SIZE:
                model_plates.append(_plate(local_labels, local_scores))
                blosum_plates.append(_plate(local_labels, [rows_by_split["test"][index]["blosum"] for index in local]))
        test_metrics.update({
            "assay_count": len(test_assays),
            "assays_with_defined_auc": len(assay_aucs),
            "median_assay_roc_auc": statistics.median(assay_aucs) if assay_aucs else None,
            "plate_eligible_assay_count": len(model_plates),
            "median_first_96_positive_uplift": statistics.median(row["positive_fraction_uplift"] for row in model_plates) if model_plates else None,
            "blosum_median_first_96_positive_uplift": statistics.median(row["positive_fraction_uplift"] for row in blosum_plates) if blosum_plates else None,
            "model_plates_beating_blosum": sum(
                model["positive_fraction_uplift"] > baseline["positive_fraction_uplift"]
                for model, baseline in zip(model_plates, blosum_plates, strict=True)
            ),
        })
        rank_gate = bool(
            len(test_assays) >= 2
            and (test_metrics["roc_auc"] or 0.0) >= 0.52
            and (test_metrics["median_assay_roc_auc"] or 0.0) >= 0.50
            and (test_metrics["median_first_96_positive_uplift"] or 0.0) > 0.0
            and (test_metrics["median_first_96_positive_uplift"] or 0.0)
            > (test_metrics["blosum_median_first_96_positive_uplift"] or 0.0)
            and test_metrics["model_plates_beating_blosum"] > len(model_plates) / 2
        )
        probability_gate = bool((test_metrics["brier_skill_vs_prevalence"] or 0.0) > 0.0)
        train_predictions = estimator.predict_proba(matrices["train"][train_indices])[:, 1]
        low = np.quantile(matrices["train"][train_indices], 0.01, axis=0)
        high = np.quantile(matrices["train"][train_indices], 0.99, axis=0)
        endpoint_label = "all ProteinGym endpoint classes" if head_name == "global" else head_name.replace("_", " ")
        head_validation = {
            "validation_similarity_component_split": validation_metrics,
            "untouched_test_similarity_component_split": test_metrics,
            "release_gates": {
                "rank_score_release_gate_passed": rank_gate,
                "calibrated_probability_beats_prevalence_brier": probability_gate,
            },
        }
        heads[head_name] = {
            "endpoint": endpoint_label,
            "baseline": float(estimator._baseline_prediction[0, 0]),
            "trees": [_export_tree(stage[0]) for stage in estimator._predictors],
            "feature_central_98pct_low": [float(value) for value in low],
            "feature_central_98pct_high": [float(value) for value in high],
            "training_prediction_quantiles": [float(value) for value in np.quantile(train_predictions, np.linspace(0, 1, 1001))],
            "calibration": {
                "method": "Platt logistic calibration fitted on validation similarity components only",
                "slope": slope,
                "intercept": intercept,
                "probability_release_gate_passed": probability_gate,
            },
            "release_gate_passed": rank_gate,
            "validation": head_validation,
        }
        report_heads[head_name] = {
            "training_rows": int(len(train_indices)),
            "validation_rows": int(len(valid_indices)),
            "test_rows": int(len(test_indices)),
            **head_validation,
        }
        print(f"Fitted ProteinGym head {head_name}: test AUC={test_metrics['roc_auc']}, Brier skill={test_metrics['brier_skill_vs_prevalence']}", flush=True)

    if "global" not in heads:
        raise RuntimeError("global ProteinGym head could not be fitted")
    model = {
        "schema_version": MUTATION_SCHEMA,
        "model_id": "proteingym-v1.3-similarity-components-endpoint-hgb-v2",
        "feature_count": MUTATION_FEATURE_COUNT,
        "heads": heads,
        "applicability": {
            "observed_minimum_length": min(observed_lengths),
            "observed_maximum_length": max(observed_lengths),
            "observed_maximum_mutations": max(observed_mutations),
            "alphabet": "20 canonical amino acids",
            "variant_types": ["substitution"],
        },
        "training_scope": {
            "source": "ProteinGym v1.3 substitutions",
            "assay_balancing": f"deterministic, class-aware maximum {assay_cap} training variants per assay",
            "raw_assay_scores_pooled": False,
            "label": "per-assay DMS_score_bin after ProteinGym directionality normalization",
            "endpoint_heads": sorted(heads),
            "split": split_audit,
        },
        "validation": report_heads["global"],
        "release_gate_passed": bool(heads["global"]["release_gate_passed"]),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output_path, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(model, handle, separators=(",", ":"), sort_keys=True)
    return {
        "sources": {
            "archive": {"name": archive_path.name, "bytes": archive_path.stat().st_size, "sha256": _sha256(archive_path)},
            "metadata": {"name": metadata_path.name, "bytes": metadata_path.stat().st_size, "sha256": _sha256(metadata_path)},
        },
        "split_audit": split_audit,
        "sampled_rows": {key: len(value) for key, value in rows_by_split.items()},
        "heads": report_heads,
        "model_bytes": output_path.stat().st_size,
        "claim_limit": "sequence-similarity components reduce obvious related-protein leakage but do not establish complete remote-homology separation",
    }


def _read_fasta_gzip(path: Path) -> dict[str, str]:
    sequences: dict[str, str] = {}
    identifier: str | None = None
    chunks: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if identifier is not None:
                    sequences[identifier] = "".join(chunks).upper()
                identifier = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
    if identifier is not None:
        sequences[identifier] = "".join(chunks).upper()
    return sequences


def _developability_head(
    estimator: HistGradientBoostingClassifier,
    train_matrix: np.ndarray,
    train_labels: np.ndarray,
    slope: float,
    intercept: float,
    endpoint: str,
    context: str,
    validation: dict[str, Any],
    lengths: list[int],
    release_gate: bool,
) -> dict[str, Any]:
    low = np.quantile(train_matrix, 0.01, axis=0)
    high = np.quantile(train_matrix, 0.99, axis=0)
    train_probabilities = _apply_calibration(_raw_logits(estimator, train_matrix), slope, intercept)
    return {
        "prediction_kind": "binary_probability",
        "endpoint": endpoint,
        "unit": "probability",
        "assay_context": context,
        "baseline": float(estimator._baseline_prediction[0, 0]),
        "trees": [_export_tree(stage[0]) for stage in estimator._predictors],
        "feature_central_98pct_low": [float(value) for value in low],
        "feature_central_98pct_high": [float(value) for value in high],
        "training_prediction_quantiles": [float(value) for value in np.quantile(train_probabilities, np.linspace(0, 1, 1001))],
        "calibration": {"all": {"count": int(len(train_labels)), "brier_score": validation["official_validation"]["brier_score"]}},
        "posthoc_logit_calibration": {"slope": slope, "intercept": intercept},
        "applicability": {
            "observed_minimum_length": min(lengths),
            "observed_maximum_length": max(lengths),
            "alphabet": "20 canonical amino acids",
        },
        "split_policy": "official RP3 TRAIN/VALIDATION/TEST partitions; prospective AZ set never used for fitting or calibration",
        "release_gate_passed": release_gate,
        "validation": validation,
    }


def train_rp3(
    rp3_table: Path,
    rp3_fasta: Path,
    prospective_table: Path,
    prospective_fasta: Path,
    output_path: Path,
) -> dict[str, Any]:
    table = pd.read_parquet(rp3_table)
    sequences = _read_fasta_gzip(rp3_fasta)
    rows: list[dict[str, Any]] = []
    for row in table.itertuples():
        sequence = sequences.get(str(row.fasta_id), "")
        if not sequence or set(sequence) - CANONICAL:
            continue
        rows.append({
            "id": str(row.id), "sequence": sequence, "source": str(row.source),
            "split": str(row.ds_type), "label": int(bool(row.yield_binary)),
        })
    matrix = np.asarray([stability_features(row["sequence"]) for row in rows], dtype=np.float32)
    labels = np.asarray([row["label"] for row in rows], dtype=np.int8)

    prospective = pd.read_parquet(prospective_table)
    prospective_sequences = _read_fasta_gzip(prospective_fasta)
    prospective_rows = [
        {
            "id": str(row.id),
            "sequence": prospective_sequences[str(row.id)],
            "label": int(str(row.experiment_1).strip().lower() == "passed"),
            "published_rp3_score": float(row.rp3_score),
        }
        for row in prospective.itertuples()
        if str(row.id) in prospective_sequences
    ]
    prospective_matrix = np.asarray([stability_features(row["sequence"]) for row in prospective_rows], dtype=np.float32)
    prospective_labels = np.asarray([row["label"] for row in prospective_rows], dtype=np.int8)
    prospective_published = np.asarray([row["published_rp3_score"] for row in prospective_rows], dtype=np.float64)
    existing = load_developability_model()
    existing_head = existing["heads"]["soluble_expression_ecoli_netsolp"]
    existing_scores = np.asarray([
        _head_prediction([float(value) for value in stability_features(row["sequence"])], len(row["sequence"]), existing_head)["prediction"]
        for row in prospective_rows
    ], dtype=np.float64)
    protein_sol_scores = np.asarray([predict_protein_sol(row["sequence"])["scaled_score_0_to_1"] for row in prospective_rows], dtype=np.float64)

    fitted_heads: dict[str, Any] = {}
    report: dict[str, Any] = {}
    for source, head_name, endpoint, context in (
        ("SGC_Stockholm", "ecoli_small_scale_production_sgc_stockholm", "small-scale soluble production success", "SGC Stockholm small-scale E. coli expression followed by one-step purification"),
        ("SGC_Toronto", "ecoli_large_scale_purification_sgc_toronto", "large-scale purification success", "SGC Toronto E. coli production and large-scale purification"),
    ):
        train_indices = np.asarray([index for index, row in enumerate(rows) if row["source"] == source and row["split"] == "TRAIN"])
        valid_indices = np.asarray([index for index, row in enumerate(rows) if row["source"] == source and row["split"] == "VALIDATION"])
        test_indices = np.asarray([index for index, row in enumerate(rows) if row["source"] == source and row["split"] == "TEST"])
        estimator = _fit_classifier(matrix[train_indices], labels[train_indices], iterations=150)
        valid_logits = _raw_logits(estimator, matrix[valid_indices])
        slope, intercept, valid_probabilities = _fit_calibration(valid_logits, labels[valid_indices])
        test_probabilities = _apply_calibration(_raw_logits(estimator, matrix[test_indices]), slope, intercept)
        prospective_probabilities = _apply_calibration(_raw_logits(estimator, prospective_matrix), slope, intercept)
        validation = {
            "official_validation": _metrics(labels[valid_indices], valid_probabilities),
            "official_test": {
                **_metrics(labels[test_indices], test_probabilities),
                "first_96": _plate(labels[test_indices].tolist(), test_probabilities.tolist()),
            },
            "untouched_prospective_97": {
                **_metrics(prospective_labels, prospective_probabilities),
                "first_96": _plate(prospective_labels.tolist(), prospective_probabilities.tolist()),
                "outcome_definition": "experiment_1 exactly equals Passed; ambiguous outcomes are negative for this conservative audit",
            },
            "same_prospective_97_baselines": {
                "published_rp3net_score": _metrics(prospective_labels, prospective_published),
                "bundled_netsolp_derived_head": _metrics(prospective_labels, existing_scores),
                "protein_sol": _metrics(prospective_labels, protein_sol_scores),
            },
        }
        release_gate = bool(
            (validation["official_test"]["roc_auc"] or 0.0) >= 0.60
            and validation["official_test"]["first_96"]["positive_fraction_uplift"] > 0.0
            and (validation["untouched_prospective_97"]["roc_auc"] or 0.0) >= 0.60
        )
        validation["release_gate_passed"] = release_gate
        fitted_heads[head_name] = _developability_head(
            estimator, matrix[train_indices], labels[train_indices], slope, intercept,
            endpoint, context, validation, [len(rows[index]["sequence"]) for index in train_indices], release_gate,
        )
        report[head_name] = {
            "source_rows": {"train": len(train_indices), "validation": len(valid_indices), "test": len(test_indices)},
            "validation": validation,
        }
        print(f"Fitted {head_name}: official test AUC={validation['official_test']['roc_auc']}, prospective AUC={validation['untouched_prospective_97']['roc_auc']}", flush=True)

    payload = load_developability_model()
    payload["model_id"] = "empirical-prescreen-hgb-v3-proteingym-netsolp-rp3"
    payload["heads"].update(fitted_heads)
    payload["production_rank_heads"] = [
        "soluble_expression_ecoli_netsolp",
        "ecoli_small_scale_production_sgc_stockholm",
        "ecoli_large_scale_purification_sgc_toronto",
    ]
    payload["training_sources"]["rp3_public_sgc"] = {
        "table": {"name": rp3_table.name, "bytes": rp3_table.stat().st_size, "sha256": _sha256(rp3_table)},
        "sequences": {"name": rp3_fasta.name, "bytes": rp3_fasta.stat().st_size, "sha256": _sha256(rp3_fasta)},
        "rows": len(rows),
    }
    payload["training_sources"]["rp3net_prospective_external_test"] = {
        "table": {"name": prospective_table.name, "bytes": prospective_table.stat().st_size, "sha256": _sha256(prospective_table)},
        "sequences": {"name": prospective_fasta.name, "bytes": prospective_fasta.stat().st_size, "sha256": _sha256(prospective_fasta)},
        "rows": len(prospective_rows),
        "used_for_training_or_calibration": False,
    }
    consensus_scores: list[float] = []
    for row, features in zip(prospective_rows, prospective_matrix, strict=True):
        component_scores = [
            _head_prediction(features.tolist(), len(row["sequence"]), payload["heads"][name])["training_percentile_0_to_1"]
            for name in payload["production_rank_heads"]
        ]
        consensus_scores.append(float(statistics.fmean(component_scores)))
    consensus_metrics = _metrics(prospective_labels, consensus_scores)
    consensus_validation = {
        "rows": consensus_metrics["rows"],
        "positive_fraction": consensus_metrics["positive_fraction"],
        "roc_auc": consensus_metrics["roc_auc"],
        "average_precision": consensus_metrics["average_precision"],
        "first_96": _plate(prospective_labels.tolist(), consensus_scores),
        "score_kind": "equal-weight mean of three training percentiles; rank score, not probability",
        "evaluation_status": "post-hoc external evaluation; components were independently release-gated",
    }
    payload["production_rank_validation"] = consensus_validation
    with gzip.open(output_path, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
    return {
        "sources": payload["training_sources"],
        "heads": report,
        "production_rank_consensus": consensus_validation,
        "prospective_rows": len(prospective_rows),
        "model_bytes": output_path.stat().st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--proteingym-archive", type=Path)
    parser.add_argument("--mutation-model-output", type=Path, required=True)
    parser.add_argument("--developability-model-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    parser.add_argument("--assay-cap", type=int, default=2000)
    parser.add_argument("--only", choices=("all", "mutation", "production"), default="all")
    arguments = parser.parse_args()
    source = arguments.source_dir
    report = (
        json.loads(arguments.report_output.read_text(encoding="utf-8"))
        if arguments.report_output.is_file() else {"schema_version": "protein-audit-expanded-evidence-training/1.0"}
    )
    if arguments.only in {"all", "mutation"}:
        report["mutation_fitness"] = train_proteingym(
            arguments.proteingym_archive or source / "DMS_ProteinGym_substitutions_v1.3.zip",
            source / "DMS_substitutions.csv",
            arguments.mutation_model_output,
            arguments.assay_cap,
        )
    if arguments.only in {"all", "production"}:
        report["production"] = train_rp3(
            source / "rp3.pqt",
            source / "rp3.fasta.gz",
            source / "rp3net_construct_expression.pqt",
            source / "rp3net_constructs_protein.fasta.gz",
            arguments.developability_model_output,
        )
    arguments.report_output.parent.mkdir(parents=True, exist_ok=True)
    arguments.report_output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "mutation_model_bytes": arguments.mutation_model_output.stat().st_size if arguments.mutation_model_output.is_file() else None,
        "developability_model_bytes": arguments.developability_model_output.stat().st_size if arguments.developability_model_output.is_file() else None,
        "report": str(arguments.report_output),
    }, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
