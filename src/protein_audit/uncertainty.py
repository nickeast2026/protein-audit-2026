"""Shared applicability, uncertainty and OOD vocabulary for learned heads.

Uncertainty is intentionally not converted into a quality penalty.  Plate
selection may use supported uncertainty for exploration, whereas unsupported or
out-of-domain evidence abstains.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from .models import MetricResult


SUPPORT_CATEGORIES = (
    "well_supported",
    "moderate_extrapolation",
    "weak_support",
    "out_of_distribution",
)


def formalize_prediction_support(
    prediction: dict[str, Any],
    *,
    coverage: float | None = None,
) -> dict[str, Any]:
    """Attach the common five-part prediction contract to one learned head."""

    value = dict(prediction)
    status = str(value.get("status") or "unavailable")
    reasons = [str(item) for item in (value.get("applicability_reasons") or [])]
    eligible = bool(value.get("ranking_eligible"))
    if coverage is None:
        candidate = value.get("mapped_mutation_fraction")
        head_coverages = [
            float(head["feature_in_range_fraction"])
            for head in (value.get("endpoint_heads") or value.get("heads") or {}).values()
            if isinstance(head, dict)
            and isinstance(head.get("feature_in_range_fraction"), (int, float))
        ]
        coverage = (
            float(candidate) if isinstance(candidate, (int, float))
            else min(head_coverages) if head_coverages
            else float(value["feature_in_range_fraction"])
            if isinstance(value.get("feature_in_range_fraction"), (int, float))
            else (1.0 if eligible else 0.0)
        )
    coverage = max(0.0, min(1.0, float(coverage)))
    if status in {"out_of_domain", "unmapped"}:
        category = "out_of_distribution"
        ood = "abstain"
    elif status in {"unavailable", "not_available"}:
        category = "weak_support"
        ood = "not_assessed"
    elif eligible and not reasons and coverage >= 0.95:
        category = "well_supported"
        ood = "in_distribution"
    elif coverage >= 0.75:
        category = "moderate_extrapolation"
        ood = "possible_shift"
    else:
        category = "weak_support"
        ood = "weak_evidence"

    head_scores: list[float] = []
    for head in (value.get("endpoint_heads") or value.get("heads") or {}).values():
        if not isinstance(head, dict):
            continue
        for key in (
            "rank_score_0_to_1", "training_percentile_0_to_1", "prediction",
        ):
            score = head.get(key)
            if isinstance(score, (int, float)) and math.isfinite(float(score)):
                head_scores.append(float(score))
                break
    disagreement = statistics.pstdev(head_scores) if len(head_scores) > 1 else None
    if category == "well_supported" and disagreement is not None and disagreement >= 0.25:
        category = "moderate_extrapolation"
        ood = "predictor_disagreement"
        reasons.append("independent endpoint heads disagree")
    uncertainty = (
        "low" if category == "well_supported"
        else "moderate" if category == "moderate_extrapolation"
        else "high"
    )
    value.update({
        "applicability": category,
        "uncertainty": {
            "category": uncertainty,
            "head_disagreement_standard_deviation": (
                round(disagreement, 6) if disagreement is not None else None
            ),
            "reasons": reasons,
        },
        "evidence_coverage": round(coverage, 6),
        "ood_status": ood,
        "rank_treatment": (
            "exploitation_eligible" if eligible and category == "well_supported"
            else "exploration_eligible" if status not in {"out_of_domain", "unavailable", "not_available", "unmapped"}
            else "abstain"
        ),
    })
    return value


def uncertainty_summary_metric(metrics: list[MetricResult]) -> MetricResult:
    """Expose which learned evidence may rank, explore or must abstain."""

    learned_ids = {
        "empirical_developability_prescreen",
        "miniprotein_folding_stability",
        "empirical_single_mutation_stability",
        "proteingym_cross_assay_mutation_fitness",
        "structure_aware_mutation_fitness",
        "evolution_aware_mutation_fitness",
    }
    heads: dict[str, Any] = {}
    for metric in metrics:
        if metric.metric_id not in learned_ids or not isinstance(metric.value, dict):
            continue
        value = metric.value
        heads[metric.metric_id] = {
            "status": value.get("status"),
            "prediction_or_rank_available": any(
                value.get(key) is not None
                for key in (
                    "prescreen_score_0_to_1", "fitness_rank_score_0_to_1",
                    "stability_score_0_to_1", "stabilizing_score_0_to_1",
                )
            ),
            "applicability": value.get("applicability"),
            "uncertainty": value.get("uncertainty"),
            "evidence_coverage": value.get("evidence_coverage"),
            "ood_status": value.get("ood_status"),
            "rank_treatment": value.get("rank_treatment"),
        }
    counts = {
        treatment: sum(item.get("rank_treatment") == treatment for item in heads.values())
        for treatment in ("exploitation_eligible", "exploration_eligible", "abstain")
    }
    return MetricResult(
        metric_id="formal_predictive_support",
        label="Predictive applicability and uncertainty",
        value={
            "status": "assessed" if heads else "no_learned_heads",
            "heads": heads,
            "counts": counts,
            "policy": "uncertainty is not a quality penalty; supported uncertainty may enter exploration wells",
        },
        unit=None,
        method="common learned-head applicability, evidence-coverage, disagreement and OOD contract",
        applicability="all learned Protein Audit heads",
        evidence_level="model applicability and uncertainty metadata; not a biological prediction",
    )
