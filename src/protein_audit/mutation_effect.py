"""Parent-relative predictions and exact same-assay experimental comparisons."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import fmean
from typing import Any

from .evidence_db import experimental_evidence_metric
from .models import AuditConfig, Finding, MetricResult, SequenceRecord
from .mutation_stability import mutation_stability_metrics
from .mutation_fitness import mutation_fitness_metrics
from .netsolp import netsolp_metrics
from .protein_sol import protein_sol_metrics
from .stability import miniprotein_stability_metrics
from .structure_mutation_adapter import structure_mutation_metric
from .sequence import align_reference_to_region


HIGHER_IS_BETTER = {
    "soluble_fraction", "soluble_yield", "soluble_yield_mass",
    "activity", "specific_activity", "turnover_number", "catalytic_efficiency",
    "maximum_velocity", "dms_fitness", "melting_temperature",
}
SOLUBILITY_PROPERTIES = {"soluble_fraction", "soluble_yield", "soluble_yield_mass"}
ACTIVITY_PROPERTIES = {
    "activity", "specific_activity", "turnover_number", "catalytic_efficiency", "maximum_velocity",
}


@lru_cache(maxsize=16)
def _cached_reference_evidence(
    database_path: str, database_mtime_ns: int, database_size: int,
    identifier: str, sequence: str,
) -> MetricResult | None:
    del database_mtime_ns, database_size
    return experimental_evidence_metric(
        SequenceRecord(identifier, sequence), [], database_path
    )


def _metric_value(metrics: list[MetricResult], metric_id: str) -> float | None:
    metric = next((item for item in metrics if item.metric_id == metric_id), None)
    if not metric or metric.value is None:
        return None
    if metric_id == "protein_sol_sequence_solubility" and isinstance(metric.value, dict):
        value = metric.value.get("scaled_score_0_to_1")
    else:
        value = metric.value
    return float(value) if isinstance(value, (float, int)) else None


def _conditions_key(row: dict[str, Any]) -> str:
    try:
        conditions = json.loads(str(row.get("conditions_json") or "{}"))
    except json.JSONDecodeError:
        conditions = {"raw": str(row.get("conditions_json") or "")}
    for key in ("mutant", "DMS_score_bin", "raw_phenotype"):
        conditions.pop(key, None)
    return json.dumps(conditions, sort_keys=True, separators=(",", ":"))


def _measurement_groups(rows: list[dict[str, Any]]) -> dict[tuple[str, ...], list[float]]:
    groups: dict[tuple[str, ...], list[float]] = defaultdict(list)
    for row in rows:
        if row.get("value_real") is None or str(row.get("relation") or "=") != "=":
            continue
        key = (
            str(row.get("property_type") or ""), str(row.get("unit") or ""),
            str(row.get("assay_system") or ""), str(row.get("source_id") or ""),
            str(row.get("expression_host") or ""), str(row.get("compartment") or ""),
            _conditions_key(row),
        )
        groups[key].append(float(row["value_real"]))
    return groups


def _paired_measurements(
    candidate_rows: list[dict[str, Any]], reference_rows: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    candidate = _measurement_groups(candidate_rows)
    reference = _measurement_groups(reference_rows)
    comparisons: list[dict[str, Any]] = []
    for key in sorted(candidate.keys() & reference.keys()):
        property_type, unit, assay, source_id, host, compartment, conditions = key
        candidate_mean, reference_mean = fmean(candidate[key]), fmean(reference[key])
        delta = candidate_mean - reference_mean
        fold_change = candidate_mean / reference_mean if candidate_mean > 0 and reference_mean > 0 else None
        direction = "higher_is_better" if property_type in HIGHER_IS_BETTER else "assay_specific"
        if direction == "higher_is_better":
            interpretation = "beneficial" if delta > 0 else "deleterious" if delta < 0 else "unchanged"
        else:
            interpretation = "direction_not_encoded"
        comparisons.append({
            "property_type": property_type, "category": (
                "solubility" if property_type in SOLUBILITY_PROPERTIES
                else "activity" if property_type in ACTIVITY_PROPERTIES
                else "assay_fitness" if property_type == "dms_fitness"
                else "other"
            ),
            "unit": unit or None, "assay_system": assay, "source_id": source_id,
            "expression_host": host or None, "compartment": compartment or None,
            "conditions": json.loads(conditions),
            "candidate_mean": candidate_mean, "reference_mean": reference_mean,
            "candidate_replicates": len(candidate[key]), "reference_replicates": len(reference[key]),
            "delta": delta, "fold_change": fold_change,
            "log2_fold_change": math.log2(fold_change) if fold_change else None,
            "direction": direction, "interpretation": interpretation,
        })
    return comparisons


def mutation_effect_evidence(
    record: SequenceRecord,
    reference: SequenceRecord | None,
    comparison: dict[str, Any] | None,
    metrics: list[MetricResult],
    config: AuditConfig,
) -> tuple[list[MetricResult], list[Finding]]:
    structure_metric = structure_mutation_metric(
        record, reference, config.structure_mutation_results_path
    )
    supplemental = [structure_metric] if structure_metric is not None else []
    if reference is None or comparison is None:
        return [MetricResult(
            metric_id="parent_relative_mutation_effect",
            label="Parent-relative mutation effect",
            value={
                "status": "reference_free", "variant_class": "de_novo_or_parent_unspecified",
                "predicted_deltas": [], "measured_comparisons": [],
                "beneficial_measurement_count": 0, "deleterious_measurement_count": 0,
            },
            unit=None,
            method="no parent assumed",
            applicability="de novo and unknown sequences; absolute evidence remains available elsewhere",
            evidence_level="explicitly unresolved",
            notes="Without a supplied parent, differences are not called mutations and fold changes are not invented.",
        ), *supplemental], []

    regional = align_reference_to_region(reference.sequence, record.sequence)
    identity = float(regional["aligned_identity"])
    reference_coverage = float(regional["reference_coverage"])
    query_coverage = float(regional["query_coverage"])
    mutations = list(comparison.get("mutations", []))
    substitutions = sum(item.get("kind") == "substitution" for item in mutations)
    insertions = sum(item.get("kind") == "insertion" for item in mutations)
    deletions = sum(item.get("kind") == "deletion" for item in mutations)
    if record.sequence == reference.sequence:
        variant_class = "parent_identical"
    elif reference_coverage >= 0.80 and query_coverage < 0.70:
        variant_class = "parent_component_with_extension_or_fusion"
    elif reference_coverage >= 0.70 and query_coverage >= 0.70 and identity >= 0.40:
        variant_class = "substitution_variant" if not insertions and not deletions else "indel_variant"
    elif reference_coverage >= 0.50 and identity >= 0.25:
        variant_class = "distant_or_chimeric_relationship"
    else:
        variant_class = "reference_not_comparable"
    delta_applicable = variant_class in {"parent_identical", "substitution_variant", "indel_variant"}
    predicted: list[dict[str, Any]] = []
    empirical_mutation = mutation_stability_metrics(
        reference.sequence, record.sequence, ph=config.ph,
        temperature_c=config.mutation_assay_temperature_c,
        model_path=config.mutation_stability_model_path,
    )[0]
    supplemental.append(empirical_mutation)
    empirical_value = (
        empirical_mutation.value if isinstance(empirical_mutation.value, dict) else {}
    )
    cross_assay_mutation = mutation_fitness_metrics(
        reference.sequence, record.sequence, model_path=config.mutation_fitness_model_path
    )[0]
    supplemental.append(cross_assay_mutation)
    cross_assay_value = (
        cross_assay_mutation.value
        if isinstance(cross_assay_mutation.value, dict) else {}
    )
    if empirical_value.get("ranking_eligible"):
        for name, metric_id in (
            ("delta_tm", "fireprotdb_delta_tm_c"),
            ("delta_delta_g", "fireprotdb_delta_delta_g_kcal_mol"),
        ):
            head = (empirical_value.get("heads") or {}).get(name) or {}
            if not head.get("ranking_eligible"):
                continue
            prediction = float(head["prediction"])
            beneficial = prediction > 0 if name == "delta_tm" else prediction < 0
            predicted.append({
                "metric_id": metric_id, "candidate": prediction, "reference": 0.0,
                "delta": round(prediction, 6),
                "direction": "predicted_stabilizing" if beneficial else "predicted_destabilizing",
                "claim_limit": "FireProtDB/ProTherm sequence-model effect; not a measured thermodynamic value",
            })
    if delta_applicable:
        reference_protein_sol = protein_sol_metrics(reference.sequence)
        candidate_value = _metric_value(metrics, "protein_sol_sequence_solubility")
        reference_value = _metric_value(reference_protein_sol, "protein_sol_sequence_solubility")
        if candidate_value is not None and reference_value is not None:
            delta = candidate_value - reference_value
            predicted.append({
                "metric_id": "protein_sol_sequence_solubility", "candidate": candidate_value,
                "reference": reference_value, "delta": round(delta, 6),
                "direction": "higher_predicted_score" if delta > 0 else "lower_predicted_score" if delta < 0 else "unchanged",
                "claim_limit": "model-score delta; not a measured fold change",
            })
        if config.netsolp_model_path:
            reference_netsolp = netsolp_metrics(reference.sequence, config.netsolp_model_path)
            candidate_value = _metric_value(metrics, "netsolp_ecoli_solubility_probability")
            reference_value = _metric_value(reference_netsolp, "netsolp_ecoli_solubility_probability")
            if candidate_value is not None and reference_value is not None:
                delta = candidate_value - reference_value
                predicted.append({
                    "metric_id": "netsolp_ecoli_solubility_probability", "candidate": candidate_value,
                    "reference": reference_value, "delta": round(delta, 6),
                    "direction": "higher_predicted_probability" if delta > 0 else "lower_predicted_probability" if delta < 0 else "unchanged",
                    "claim_limit": "probability delta within the same configured model; not a fold change",
                })
        reference_stability = miniprotein_stability_metrics(
            reference.sequence, model_path=config.miniprotein_stability_model_path
        )
        candidate_stability = next((
            item for item in metrics if item.metric_id == "miniprotein_folding_stability"
        ), None)
        candidate_value = (
            candidate_stability.value if candidate_stability and isinstance(candidate_stability.value, dict) else {}
        )
        reference_value = (
            reference_stability[0].value if reference_stability and isinstance(reference_stability[0].value, dict) else {}
        )
        if candidate_value.get("status") == "predicted_model_score" and reference_value.get("status") == "predicted_model_score":
            delta = float(candidate_value["score"]) - float(reference_value["score"])
            predicted.append({
                "metric_id": "miniprotein_folding_stability",
                "candidate": candidate_value["score"], "reference": reference_value["score"],
                "delta": round(delta, 6),
                "direction": "higher_predicted_stability_score" if delta > 0 else "lower_predicted_stability_score" if delta < 0 else "unchanged",
                "claim_limit": "TAPE/Rocklin assay-score delta within the model domain; not thermodynamic delta-delta-G",
            })

    candidate_evidence = next((item for item in metrics if item.metric_id == "experimental_evidence_context"), None)
    reference_evidence = None
    if config.evidence_database_path:
        database_file = Path(config.evidence_database_path)
        stat = database_file.stat()
        reference_evidence = _cached_reference_evidence(
            str(database_file.resolve()), stat.st_mtime_ns, stat.st_size,
            reference.identifier, reference.sequence,
        )
    candidate_rows = (
        list(candidate_evidence.value.get("exact_sequence_measurements", []))
        if candidate_evidence and isinstance(candidate_evidence.value, dict) else []
    )
    reference_rows = (
        list(reference_evidence.value.get("exact_sequence_measurements", []))
        if reference_evidence and isinstance(reference_evidence.value, dict) else []
    )
    measured = _paired_measurements(candidate_rows, reference_rows)
    beneficial = sum(item["interpretation"] == "beneficial" for item in measured)
    deleterious = sum(item["interpretation"] == "deleterious" for item in measured)
    status = "measured_same_assay_comparison" if measured else (
        "predicted_parent_delta" if predicted else "relationship_only"
    )
    metric = MetricResult(
        metric_id="parent_relative_mutation_effect",
        label="Parent-relative mutation and construct effect",
        value={
            "status": status, "reference_id": reference.identifier,
            "variant_class": variant_class, "delta_applicable": delta_applicable,
            "regional_identity": identity, "reference_coverage": reference_coverage,
            "query_coverage": query_coverage, "mapped_query_start": regional["query_start"],
            "mapped_query_end": regional["query_end"],
            "substitution_count": substitutions, "insertion_count": insertions,
            "deletion_count": deletions, "predicted_deltas": predicted,
            "measured_comparisons": measured,
            "beneficial_measurement_count": beneficial,
            "deleterious_measurement_count": deleterious,
            "cross_assay_mutation_fitness_status": cross_assay_value.get("status"),
            "cross_assay_mutation_fitness_probability": (
                cross_assay_value.get("fitness_probability_0_to_1")
                if cross_assay_value.get("ranking_eligible") else None
            ),
            "cross_assay_mutation_fitness_rank_score": (
                cross_assay_value.get("fitness_rank_score_0_to_1")
                if cross_assay_value.get("ranking_eligible") else None
            ),
            "cross_assay_mutation_endpoint_scores": {
                name: head.get("rank_score_0_to_1")
                for name, head in (cross_assay_value.get("endpoint_heads") or {}).items()
                if head.get("ranking_eligible")
            },
            "cross_assay_mutation_fitness_effect": cross_assay_value.get("effect_class"),
        },
        unit=None,
        method="reference-to-best-region alignment, same-model score differences and exact-sequence same-assay measurement pairing",
        applicability="parent-relative variants; fusion/chimera relationships are classified but model deltas are withheld when not comparable",
        evidence_level="mixed predicted and exact experimental comparison",
        notes="Only positive exact measurements support fold changes. Raw values from different assays are never pooled.",
    )
    findings: list[Finding] = []
    if deleterious:
        findings.append(Finding(
            rule_id="mutation.measured_deleterious_effect",
            category="experimental mutation effect", severity="medium",
            title="Exact same-assay measurement is lower than the parent",
            description=f"{deleterious} exact matched assay comparison(s) are lower in the encoded beneficial direction; inspect conditions and replicate counts.",
            evidence_level="exact-sequence same-assay experimental comparison",
        ))
    return [metric, *supplemental], findings
