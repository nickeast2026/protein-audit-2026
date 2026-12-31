"""Train and validate the compact v0.20 ProteinGym/NetSolP evidence heads."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import statistics
import struct
import sys
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.sparse import csr_matrix
from scipy.stats import hypergeom
from sklearn.ensemble import HistGradientBoostingClassifier
import sklearn.ensemble._hist_gradient_boosting.binning as binning
import sklearn.ensemble._hist_gradient_boosting.gradient_boosting as gradient_boosting
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).parents[1] / "src"))

from protein_audit.developability import (  # noqa: E402
    DEFAULT_MODEL_NAME as DEVELOPABILITY_MODEL,
    _as_float32,
    _head_prediction,
    _load_model as load_developability_model,
)
from protein_audit.first_plate import _BLOSUM62  # noqa: E402
from protein_audit.mutation_fitness import (  # noqa: E402
    FEATURE_DIMENSION,
    SCHEMA as MUTATION_SCHEMA,
    mutation_fitness_features,
    parse_proteingym_mutations,
    reconstruct_reference,
)
from protein_audit.protein_sol import predict_protein_sol  # noqa: E402
from protein_audit.stability import stability_features  # noqa: E402


binning._openmp_effective_n_threads = lambda *args, **kwargs: 1
gradient_boosting._openmp_effective_n_threads = lambda *args, **kwargs: 1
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


def _iter_assay_rows(archive: zipfile.ZipFile, info: zipfile.ZipInfo):
    with archive.open(info) as binary:
        with io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as handle:
            yield from csv.DictReader(handle)


def _sparse_batch(features: list[dict[int, float]]) -> csr_matrix:
    data: list[float] = []
    indices: list[int] = []
    indptr = [0]
    for row in features:
        for index, value in sorted(row.items()):
            indices.append(index)
            data.append(value)
        indptr.append(len(data))
    return csr_matrix((data, indices, indptr), shape=(len(features), FEATURE_DIMENSION), dtype=np.float32)


def _valid_proteingym_row(row: dict[str, str]) -> tuple[str, str, list[tuple[int, str, str]], float, int] | None:
    sequence = str(row.get("mutated_sequence") or "").strip().upper()
    mutations = parse_proteingym_mutations(str(row.get("mutant") or ""))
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
    return reference, sequence, mutations, target, label


def _blosum(mutations: list[tuple[int, str, str]]) -> float:
    return float(sum(_BLOSUM62[(left, right)] - _BLOSUM62[(left, left)] for _, left, right in mutations))


def _classification_metrics(labels: list[int], probabilities: list[float]) -> dict[str, Any]:
    predicted = [int(value >= 0.5) for value in probabilities]
    return {
        "rows": len(labels),
        "positive_fraction": statistics.fmean(labels) if labels else None,
        "roc_auc": float(roc_auc_score(labels, probabilities)) if len(set(labels)) == 2 else None,
        "average_precision": float(average_precision_score(labels, probabilities)) if labels else None,
        "brier_score": float(brier_score_loss(labels, probabilities)) if labels else None,
        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(labels, predicted)) if labels else None,
    }


def _plate_result(labels: list[int], targets: list[float], order: list[int]) -> dict[str, Any]:
    count = min(PLATE_SIZE, len(labels))
    chosen = order[:count]
    successes = sum(labels[index] for index in chosen)
    population_successes = sum(labels)
    cutoff = sorted(targets)[max(0, math.ceil(0.75 * len(targets)) - 1)]
    return {
        "selected_count": count,
        "selected_fit_fraction": successes / count if count else None,
        "population_fit_fraction": population_successes / len(labels) if labels else None,
        "fit_fraction_uplift": (
            successes / count - population_successes / len(labels)
            if count and labels else None
        ),
        "one_sided_hypergeometric_p": (
            float(hypergeom.sf(successes - 1, len(labels), population_successes, count))
            if count else None
        ),
        "selected_top_quartile_fraction": (
            sum(targets[index] >= cutoff for index in chosen) / count if count else None
        ),
    }


def train_proteingym(archive_path: Path, model_output: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    estimator = SGDClassifier(
        loss="log_loss", penalty="l2", alpha=2e-5, learning_rate="optimal",
        average=True, random_state=42, fit_intercept=True,
    )
    split_counts = Counter()
    split_assays = Counter()
    split_groups: dict[str, set[str]] = defaultdict(set)
    lengths: list[int] = []
    mutation_counts: list[int] = []
    training_labels = Counter()
    batch_features: list[dict[int, float]] = []
    batch_labels: list[int] = []
    first_batch = True
    with zipfile.ZipFile(archive_path) as archive:
        infos = sorted((info for info in archive.infolist() if info.filename.endswith(".csv")), key=lambda item: item.filename)
        for assay_number, info in enumerate(infos, start=1):
            group = _protein_group(info.filename)
            assignment = _split(group)
            split_assays[assignment] += 1
            split_groups[assignment].add(group)
            if assignment != "train":
                continue
            retained = 0
            for row in _iter_assay_rows(archive, info):
                parsed = _valid_proteingym_row(row)
                if parsed is None:
                    continue
                reference, sequence, mutations, _, label = parsed
                features = mutation_fitness_features(reference, sequence, mutation_label=row["mutant"])
                if not features:
                    continue
                batch_features.append(features)
                batch_labels.append(label)
                lengths.append(len(reference))
                mutation_counts.append(len(mutations))
                training_labels[label] += 1
                retained += 1
                if len(batch_features) >= 8192:
                    estimator.partial_fit(
                        _sparse_batch(batch_features), np.asarray(batch_labels, dtype=np.int8),
                        classes=np.asarray([0, 1], dtype=np.int8) if first_batch else None,
                    )
                    first_batch = False
                    batch_features.clear()
                    batch_labels.clear()
            split_counts[assignment] += retained
            print(f"ProteinGym train {assay_number}/{len(infos)} {Path(info.filename).name}: {retained:,}", flush=True)
    if batch_features:
        estimator.partial_fit(
            _sparse_batch(batch_features), np.asarray(batch_labels, dtype=np.int8),
            classes=np.asarray([0, 1], dtype=np.int8) if first_batch else None,
        )
    if first_batch:
        raise RuntimeError("ProteinGym archive contained no usable training rows")

    by_split: dict[str, dict[str, dict[str, list[Any]]]] = {
        "valid": defaultdict(lambda: {"labels": [], "targets": [], "probabilities": [], "blosum": []}),
        "test": defaultdict(lambda: {"labels": [], "targets": [], "probabilities": [], "blosum": []}),
    }
    with zipfile.ZipFile(archive_path) as archive:
        infos = sorted((info for info in archive.infolist() if info.filename.endswith(".csv")), key=lambda item: item.filename)
        for assay_number, info in enumerate(infos, start=1):
            assignment = _split(_protein_group(info.filename))
            if assignment == "train":
                continue
            assay = Path(info.filename).stem
            collected_features: list[dict[int, float]] = []
            collected: list[tuple[float, int, float]] = []
            for row in _iter_assay_rows(archive, info):
                parsed = _valid_proteingym_row(row)
                if parsed is None:
                    continue
                reference, sequence, mutations, target, label = parsed
                features = mutation_fitness_features(reference, sequence, mutation_label=row["mutant"])
                if not features:
                    continue
                collected_features.append(features)
                collected.append((target, label, _blosum(mutations)))
            probabilities = (
                estimator.predict_proba(_sparse_batch(collected_features))[:, 1].tolist()
                if collected_features else []
            )
            data = by_split[assignment][assay]
            for (target, label, blosum), probability in zip(collected, probabilities, strict=True):
                data["targets"].append(target)
                data["labels"].append(label)
                data["blosum"].append(blosum)
                data["probabilities"].append(float(probability))
            split_counts[assignment] += len(collected)
            print(f"ProteinGym {assignment} {assay_number}/{len(infos)} {assay}: {len(collected):,}", flush=True)

    evaluation: dict[str, Any] = {}
    test_plate_rows: list[dict[str, Any]] = []
    for assignment, assays in by_split.items():
        labels = [value for assay in assays.values() for value in assay["labels"]]
        probabilities = [value for assay in assays.values() for value in assay["probabilities"]]
        assay_auc = []
        assay_plates = []
        for assay, data in sorted(assays.items()):
            if len(set(data["labels"])) == 2:
                assay_auc.append(float(roc_auc_score(data["labels"], data["probabilities"])))
            model_order = sorted(range(len(data["labels"])), key=lambda index: (-data["probabilities"][index], -data["blosum"][index], index))
            blosum_order = sorted(range(len(data["labels"])), key=lambda index: (-data["blosum"][index], index))
            if len(data["labels"]) >= PLATE_SIZE:
                model_plate = _plate_result(data["labels"], data["targets"], model_order)
                blosum_plate = _plate_result(data["labels"], data["targets"], blosum_order)
                assay_plates.append(model_plate)
                if assignment == "test":
                    test_plate_rows.append({
                        "assay": assay,
                        "protein_group": _protein_group(assay),
                        "endpoint_stratum": "folding-stability" if "Tsuboyama_2023" in assay else "other-dms-fitness",
                        "candidate_count": len(data["labels"]),
                        "model": model_plate,
                        "blosum": blosum_plate,
                    })
        evaluation[assignment] = {
            **_classification_metrics(labels, probabilities),
            "assay_count": len(assays),
            "assays_with_defined_auc": len(assay_auc),
            "median_assay_roc_auc": statistics.median(assay_auc) if assay_auc else None,
            "plate_eligible_assay_count": len(assay_plates),
            "plates_above_population_fit_fraction": sum(row["fit_fraction_uplift"] > 0 for row in assay_plates),
            "median_first_96_fit_fraction_uplift": statistics.median(row["fit_fraction_uplift"] for row in assay_plates) if assay_plates else None,
            "median_first_96_top_quartile_fraction": statistics.median(row["selected_top_quartile_fraction"] for row in assay_plates) if assay_plates else None,
        }

    test = evaluation["test"]
    release_gates = {
        "held_protein_test_roc_auc_at_least_0_55": bool((test["roc_auc"] or 0.0) >= 0.55),
        "median_test_assay_auc_at_least_0_52": bool((test["median_assay_roc_auc"] or 0.0) >= 0.52),
        "median_first_96_fit_uplift_positive": bool((test["median_first_96_fit_fraction_uplift"] or 0.0) > 0.0),
    }
    release_gate_passed = all(release_gates.values())
    coefficients = [float(value) for value in estimator.coef_[0]]
    model = {
        "schema_version": MUTATION_SCHEMA,
        "model_id": "proteingym-v1.3-held-protein-sgd-v1",
        "feature_dimension": FEATURE_DIMENSION,
        "intercept": float(estimator.intercept_[0]),
        "coefficients": coefficients,
        "applicability": {
            "observed_minimum_length": min(lengths),
            "observed_maximum_length": max(lengths),
            "observed_maximum_mutations": max(mutation_counts),
            "alphabet": "20 canonical amino acids",
            "variant_types": ["substitution"],
        },
        "training_scope": {
            "source": "ProteinGym v1.3 substitutions",
            "training_rows": sum(training_labels.values()),
            "training_fit_fraction": training_labels[1] / sum(training_labels.values()),
            "split_unit": "protein identifier and organism inferred from DMS assay filename",
            "raw_assay_scores_pooled": False,
            "label": "per-assay DMS_score_bin after ProteinGym directionality normalization",
        },
        "validation": {"splits": evaluation, "release_gates": release_gates},
        "release_gate_passed": release_gate_passed,
    }
    model_output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(model_output, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(model, handle, separators=(",", ":"), sort_keys=True)
    report = {
        "source": {"name": archive_path.name, "bytes": archive_path.stat().st_size, "sha256": _sha256(archive_path)},
        "archive_assay_count": sum(split_assays.values()),
        "split_assay_counts": dict(split_assays),
        "split_protein_group_counts": {key: len(value) for key, value in split_groups.items()},
        "split_usable_row_counts": dict(split_counts),
        "evaluation": evaluation,
        "test_first_plate_assays": test_plate_rows,
        "release_gates": release_gates,
        "release_gate_passed": release_gate_passed,
        "model_bytes": model_output.stat().st_size,
        "claim_limit": "held-protein, not homology-cluster-held; per-assay fit classes have different biological meanings",
    }
    return model, report


def _read_binary_rows(path: Path, label_column: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sequence = str(row.get("fasta") or "").strip().upper()
            if not sequence or set(sequence) - CANONICAL:
                continue
            try:
                label = int(float(row[label_column]))
                partition = int(float(row.get("Partition") or 0))
            except (KeyError, TypeError, ValueError):
                continue
            rows.append({"sequence": sequence, "label": label, "partition": partition, "id": row.get("sid")})
    return rows


def _sequence_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([stability_features(row["sequence"]) for row in rows], dtype=np.float32)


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


def _fit_sequence_classifier(matrix: np.ndarray, labels: np.ndarray, train_indices: np.ndarray) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=150, max_leaf_nodes=15, l2_regularization=6.0,
        learning_rate=0.05, random_state=42, class_weight="balanced",
    ).fit(matrix[train_indices], labels[train_indices])


def _cross_validated_probabilities(rows: list[dict[str, Any]], matrix: np.ndarray) -> list[float]:
    labels = np.asarray([row["label"] for row in rows], dtype=np.int8)
    probabilities = np.zeros(len(rows), dtype=np.float64)
    partitions = sorted(set(row["partition"] for row in rows))
    for partition in partitions:
        train = np.asarray([index for index, row in enumerate(rows) if row["partition"] != partition])
        test = np.asarray([index for index, row in enumerate(rows) if row["partition"] == partition])
        estimator = _fit_sequence_classifier(matrix, labels, train)
        probabilities[test] = estimator.predict_proba(matrix[test])[:, 1]
    return probabilities.tolist()


def _classifier_head(
    estimator: HistGradientBoostingClassifier,
    matrix: np.ndarray,
    labels: np.ndarray,
    probabilities: np.ndarray,
    *,
    endpoint: str,
    context: str,
    split_policy: str,
    validation: dict[str, Any],
    release_gate_passed: bool,
    observed_lengths: list[int],
) -> dict[str, Any]:
    low = np.quantile(matrix, 0.01, axis=0)
    high = np.quantile(matrix, 0.99, axis=0)
    return {
        "prediction_kind": "binary_probability",
        "endpoint": endpoint,
        "unit": "probability",
        "assay_context": context,
        "baseline": float(estimator._baseline_prediction[0, 0]),
        "trees": [_export_tree(stage[0]) for stage in estimator._predictors],
        "feature_central_98pct_low": [float(value) for value in low],
        "feature_central_98pct_high": [float(value) for value in high],
        "training_prediction_quantiles": [float(value) for value in np.quantile(probabilities, np.linspace(0, 1, 1001))],
        "calibration": {"all": {"count": len(labels), "brier_score": float(brier_score_loss(labels, probabilities))}},
        "applicability": {
            "observed_minimum_length": min(observed_lengths),
            "observed_maximum_length": max(observed_lengths),
            "alphabet": "20 canonical amino acids",
        },
        "split_policy": split_policy,
        "release_gate_passed": release_gate_passed,
        "validation": validation,
    }


def train_netsolp(
    psi_path: Path,
    nesg_path: Path,
    usability_path: Path,
    developability_output: Path,
) -> dict[str, Any]:
    psi = _read_binary_rows(psi_path, "solublility|0=Insoluble|1=Soluble")
    usability = _read_binary_rows(usability_path, "Usability|0=NotUsable|1=Usable")
    with nesg_path.open(encoding="utf-8-sig", newline="") as handle:
        nesg = [
            {"sequence": str(row["fasta"]).strip().upper(), "label": int(row["solubility"]), "id": row["sid"]}
            for row in csv.DictReader(handle)
            if row.get("fasta") and not (set(str(row["fasta"]).strip().upper()) - CANONICAL)
        ]
    psi_matrix = _sequence_matrix(psi)
    usability_matrix = _sequence_matrix(usability)
    nesg_matrix = _sequence_matrix(nesg)
    psi_labels = np.asarray([row["label"] for row in psi], dtype=np.int8)
    usability_labels = np.asarray([row["label"] for row in usability], dtype=np.int8)
    nesg_labels = [row["label"] for row in nesg]

    psi_oof = _cross_validated_probabilities(psi, psi_matrix)
    solubility_model = _fit_sequence_classifier(psi_matrix, psi_labels, np.arange(len(psi)))
    nesg_probabilities = solubility_model.predict_proba(nesg_matrix)[:, 1].tolist()
    existing = load_developability_model()
    existing_head = existing["heads"]["soluble_expression"]
    existing_probabilities = []
    protein_sol_probabilities = []
    for row in nesg:
        features = [_as_float32(value) for value in stability_features(row["sequence"])]
        existing_probabilities.append(float(_head_prediction(features, len(row["sequence"]), existing_head)["training_percentile_0_to_1"]))
        protein_sol_probabilities.append(float(predict_protein_sol(row["sequence"])["scaled_score_0_to_1"]))
    model_order = sorted(range(len(nesg)), key=lambda index: (-nesg_probabilities[index], index))
    existing_order = sorted(range(len(nesg)), key=lambda index: (-existing_probabilities[index], index))
    protein_sol_order = sorted(range(len(nesg)), key=lambda index: (-protein_sol_probabilities[index], index))
    dummy_targets = [float(value) for value in nesg_labels]
    solubility_validation = {
        "published_partition_out_of_fold": _classification_metrics(psi_labels.tolist(), psi_oof),
        "untouched_nesg_test": _classification_metrics(nesg_labels, nesg_probabilities),
        "untouched_nesg_first_96": _plate_result(nesg_labels, dummy_targets, model_order),
        "same_nesg_baselines": {
            "existing_esol_head": {
                **_classification_metrics(nesg_labels, existing_probabilities),
                "first_96": _plate_result(nesg_labels, dummy_targets, existing_order),
            },
            "protein_sol": {
                **_classification_metrics(nesg_labels, protein_sol_probabilities),
                "first_96": _plate_result(nesg_labels, dummy_targets, protein_sol_order),
            },
        },
    }
    gates = {
        "untouched_nesg_auc_at_least_0_60": (solubility_validation["untouched_nesg_test"]["roc_auc"] or 0.0) >= 0.60,
        "untouched_nesg_first_96_above_population": solubility_validation["untouched_nesg_first_96"]["fit_fraction_uplift"] > 0,
        "published_partition_oof_auc_at_least_0_60": (solubility_validation["published_partition_out_of_fold"]["roc_auc"] or 0.0) >= 0.60,
    }
    solubility_validation["release_gates"] = gates
    solubility_validation["release_gate_passed"] = all(gates.values())

    usability_oof = _cross_validated_probabilities(usability, usability_matrix)
    usability_model = _fit_sequence_classifier(usability_matrix, usability_labels, np.arange(len(usability)))
    usability_validation = {
        "published_partition_out_of_fold": _classification_metrics(usability_labels.tolist(), usability_oof),
        "claim_limit": "no separate external usability test was supplied; this head is supplemental and does not drive ranking",
    }
    usability_gate = (usability_validation["published_partition_out_of_fold"]["roc_auc"] or 0.0) >= 0.60
    usability_validation["release_gate_passed"] = usability_gate

    original = gzip.decompress(
        Path(__file__).parents[1].joinpath("src", "protein_audit", "model_data", DEVELOPABILITY_MODEL).read_bytes()
    )
    payload = json.loads(original.decode("utf-8"))
    payload["model_id"] = "empirical-prescreen-hgb-v2-proteingym-netsolp"
    payload["primary_ranking_head"] = "soluble_expression_ecoli_netsolp"
    payload["heads"]["soluble_expression_ecoli_netsolp"] = _classifier_head(
        solubility_model, psi_matrix, psi_labels, np.asarray(solubility_model.predict_proba(psi_matrix)[:, 1]),
        endpoint="soluble expression class",
        context="heterologous E. coli expression; PSI-Biology labels with untouched NESG evaluation",
        split_policy="official NetSolP five-partition cross-validation; NESG opened only for final test",
        validation=solubility_validation,
        release_gate_passed=solubility_validation["release_gate_passed"],
        observed_lengths=[len(row["sequence"]) for row in psi],
    )
    payload["heads"]["ecoli_purification_usability_netsolp"] = _classifier_head(
        usability_model, usability_matrix, usability_labels, np.asarray(usability_model.predict_proba(usability_matrix)[:, 1]),
        endpoint="purification usability class",
        context="E. coli expression and purification usability from the Price/NetSolP collection",
        split_policy="official NetSolP five-partition out-of-fold evaluation; no external usability test",
        validation=usability_validation,
        release_gate_passed=usability_gate,
        observed_lengths=[len(row["sequence"]) for row in usability],
    )
    payload["training_sources"]["soluble_expression_ecoli_netsolp"] = {
        "name": psi_path.name, "bytes": psi_path.stat().st_size, "sha256": _sha256(psi_path),
        "rows": len(psi), "independent_test": {
            "name": nesg_path.name, "bytes": nesg_path.stat().st_size,
            "sha256": _sha256(nesg_path), "rows": len(nesg),
        },
    }
    payload["training_sources"]["ecoli_purification_usability_netsolp"] = {
        "name": usability_path.name, "bytes": usability_path.stat().st_size,
        "sha256": _sha256(usability_path), "rows": len(usability),
    }
    with gzip.open(developability_output, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
    return {
        "soluble_expression": solubility_validation,
        "purification_usability": usability_validation,
        "source_rows": {"psi_biology": len(psi), "nesg_untouched_test": len(nesg), "price_usability": len(usability)},
        "model_bytes": developability_output.stat().st_size,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proteingym", type=Path, required=True)
    parser.add_argument("--psi-biology", type=Path, required=True)
    parser.add_argument("--nesg", type=Path, required=True)
    parser.add_argument("--price-usability", type=Path, required=True)
    parser.add_argument("--mutation-model-output", type=Path, required=True)
    parser.add_argument("--developability-model-output", type=Path, required=True)
    parser.add_argument("--validation-output", type=Path, required=True)
    args = parser.parse_args()
    _, proteingym = train_proteingym(args.proteingym, args.mutation_model_output)
    netsolp = train_netsolp(
        args.psi_biology, args.nesg, args.price_usability, args.developability_model_output
    )
    payload = {
        "schema_version": "protein-audit-large-evidence-training/1.0",
        "package_version": "0.20.0",
        "generated_utc": "2026-08-09",
        "proteingym": proteingym,
        "netsolp": netsolp,
        "endpoint_separation": (
            "ProteinGym raw scores are never pooled; its per-assay binary labels train only a transfer prior. "
            "Soluble expression and purification usability remain separate heads."
        ),
    }
    args.validation_output.parent.mkdir(parents=True, exist_ok=True)
    args.validation_output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="")
    print(json.dumps({
        "proteingym": proteingym["evaluation"],
        "proteingym_release": proteingym["release_gate_passed"],
        "netsolp": netsolp,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
