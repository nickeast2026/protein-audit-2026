"""Compact, dependency-free empirical prescreen for large protein libraries.

The bundled heads intentionally retain their assay semantics.  The eSOL head is
used as a soluble-expression prior; the Meltome head is supporting thermal-
stability evidence.  Neither head predicts activity, binding or purchase success.
"""

from __future__ import annotations

import bisect
import gzip
import json
import math
import struct
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from .constants import STANDARD_AMINO_ACIDS
from .models import MetricResult
from .stability import stability_features
from .uncertainty import formalize_prediction_support


DEFAULT_MODEL_NAME = "developability_prescreen_v1.json.gz"
SCHEMA = "protein-audit-developability-prescreen/1.0"


@lru_cache(maxsize=4)
def _load_model(path: str | None = None) -> dict[str, Any]:
    payload = (
        Path(path).read_bytes()
        if path
        else files("protein_audit").joinpath("model_data", DEFAULT_MODEL_NAME).read_bytes()
    )
    model = json.loads(gzip.decompress(payload).decode("utf-8"))
    if model.get("schema_version") != SCHEMA:
        raise ValueError("unsupported developability prescreen model schema")
    if int(model.get("feature_count", -1)) != 547:
        raise ValueError("developability prescreen model has the wrong feature count")
    return model


def _as_float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _tree_value(features: list[float], tree: dict[str, list[Any]]) -> float:
    node = 0
    while not tree["leaf"][node]:
        feature = int(tree["feature"][node])
        node = int(
            tree["left"][node]
            if features[feature] <= tree["threshold"][node]
            else tree["right"][node]
        )
    return float(tree["value"][node])


def _head_prediction(features: list[float], length: int, head: dict[str, Any]) -> dict[str, Any]:
    raw_prediction = float(head["baseline"])
    for tree in head["trees"]:
        raw_prediction += _tree_value(features, tree)
    prediction_kind = str(head.get("prediction_kind") or "continuous")
    prediction = (
        1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, raw_prediction))))
        if prediction_kind == "binary_probability" else raw_prediction
    )
    if prediction_kind == "binary_probability" and head.get("posthoc_logit_calibration"):
        calibration_parameters = head["posthoc_logit_calibration"]
        calibrated_logit = (
            float(calibration_parameters.get("slope", 1.0)) * raw_prediction
            + float(calibration_parameters.get("intercept", 0.0))
        )
        prediction = 1.0 / (1.0 + math.exp(-max(-40.0, min(40.0, calibrated_logit))))
    low, high = head["feature_central_98pct_low"], head["feature_central_98pct_high"]
    in_range_fraction = sum(
        float(lower) <= value <= float(upper)
        for value, lower, upper in zip(features, low, high, strict=True)
    ) / len(features)
    if in_range_fraction >= 0.99:
        support = "high"
    elif in_range_fraction >= 0.95:
        support = "moderate"
    else:
        support = "low"
    calibration = head["calibration"].get(support) or head["calibration"]["all"]
    absolute_error_80 = (
        float(calibration["absolute_error_80"])
        if calibration.get("absolute_error_80") is not None else None
    )
    quantiles = [float(value) for value in head["training_prediction_quantiles"]]
    percentile = bisect.bisect_right(quantiles, prediction) / len(quantiles)
    applicability = head["applicability"]
    reasons: list[str] = []
    if not int(applicability["observed_minimum_length"]) <= length <= int(applicability["observed_maximum_length"]):
        reasons.append("sequence length is outside the observed training range")
    if support == "low":
        reasons.append("sequence composition is outside the central training-feature range")
    ranking_eligible = bool(head["release_gate_passed"]) and not reasons
    return {
        "status": "rankable_prediction" if ranking_eligible else "low_support_prediction",
        "prediction": round(prediction, 6),
        "unit": head["unit"],
        "training_percentile_0_to_1": round(percentile, 6),
        "prediction_kind": prediction_kind,
        "validation_absolute_error_80": (
            round(absolute_error_80, 6) if absolute_error_80 is not None else None
        ),
        "validation_error_reference_band_80": (
            [round(prediction - absolute_error_80, 6), round(prediction + absolute_error_80, 6)]
            if absolute_error_80 is not None else None
        ),
        "validation_brier_score": calibration.get("brier_score"),
        "posthoc_calibrated": bool(head.get("posthoc_logit_calibration")),
        "support": support,
        "feature_in_range_fraction": round(in_range_fraction, 6),
        "ranking_eligible": ranking_eligible,
        "applicability_reasons": reasons,
        "endpoint": head["endpoint"],
        "assay_context": head["assay_context"],
        "validation": head["validation"],
    }


def predict_developability(
    sequence: str, *, model_path: str | None = None
) -> dict[str, Any]:
    """Predict separate empirical prescreen heads and a conservative rank prior."""
    model = _load_model(str(Path(model_path).resolve()) if model_path else None)
    invalid = sorted(set(sequence) - STANDARD_AMINO_ACIDS)
    if not sequence or invalid:
        detail = "empty sequence" if not sequence else "non-canonical residues: " + ", ".join(invalid)
        return {
            "status": "out_of_domain", "ranking_eligible": False,
            "prescreen_score_0_to_1": None, "prescreen_support": "out_of_domain",
            "applicability_reasons": [detail], "model_id": model["model_id"], "heads": {},
        }
    features = [_as_float32(value) for value in stability_features(sequence)]
    heads = {
        name: _head_prediction(features, len(sequence), head)
        for name, head in model["heads"].items()
    }
    production_head_names = list(model.get("production_rank_heads") or [])
    production_components = [
        heads[name] for name in production_head_names
        if name in heads and heads[name].get("ranking_eligible")
    ]
    production_rank_eligible = bool(production_head_names) and len(production_components) == len(production_head_names)
    production_rank_score = (
        sum(float(head["training_percentile_0_to_1"]) for head in production_components)
        / len(production_components)
        if production_rank_eligible else None
    )
    primary_head = str(model.get("primary_ranking_head") or "soluble_expression")
    solubility = heads[primary_head]
    ranking_eligible = bool(solubility["ranking_eligible"])
    return {
        "status": "rankable_prediction" if ranking_eligible else "low_support_prediction",
        "ranking_eligible": ranking_eligible,
        "prescreen_score_0_to_1": (
            (
                solubility["prediction"]
                if solubility.get("prediction_kind") == "binary_probability"
                else solubility["training_percentile_0_to_1"]
            ) if ranking_eligible else None
        ),
        "prescreen_support": solubility["support"],
        "applicability_reasons": list(solubility["applicability_reasons"]),
        "model_id": model["model_id"],
        "primary_ranking_head": primary_head,
        "production_rank_score_0_to_1": (
            round(production_rank_score, 6) if production_rank_score is not None else None
        ),
        "production_rank_eligible": production_rank_eligible,
        "production_rank_components": production_head_names,
        "production_rank_validation": model.get("production_rank_validation", {}),
        "production_rank_definition": (
            "equal-weight mean of release-gated training percentiles for NetSolP soluble expression, "
            "SGC Stockholm small-scale production and SGC Toronto large-scale purification; rank only, "
            "not probability. Equal weight is how the score is built, not a finding that the three "
            "contribute equally: on 93 prospective constructs with no training relative, removing the "
            "SGC Stockholm component moves the mean from 0.805 to 0.802, which those rows cannot "
            "distinguish from zero, and that component is at chance (0.461) on held protein with no "
            "training relative. Averaging does help - the mean beats every one of its heads alone. "
            "See validation/stockholm-ablation-0.26"
        ),
        "heads": heads,
        "score_definition": (
            "release-gated E. coli soluble-expression probability from the NetSolP paper partitions; "
            "SGC small-scale production, SGC large-scale purification, eSOL, purification usability "
            "and thermal-stability heads remain separate"
        ),
        "claim_limit": (
            "prescreen prior for soluble expression; not activity, affinity, specificity, yield in a chosen host, "
            "or probability that a purchased construct will succeed"
        ),
    }


def developability_metrics(
    sequence: str, *, model_path: str | None = None
) -> list[MetricResult]:
    try:
        value = predict_developability(sequence, model_path=model_path)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
        value = {
            "status": "unavailable", "ranking_eligible": False,
            "prescreen_score_0_to_1": None, "prescreen_support": "unavailable",
            "applicability_reasons": [str(exc)], "heads": {},
        }
    value = formalize_prediction_support(value)
    return [MetricResult(
        metric_id="empirical_developability_prescreen",
        label="Empirically trained developability prescreen",
        value=value,
        unit=None,
        method="compact gradient-boosted trees on composition, dipeptide, positional and physicochemical sequence features",
        applicability="local prioritization of canonical sequences with explicit assay-specific support and abstention",
        evidence_level="experimentally trained, outcome-hidden validation; release-gated prescreen evidence",
        citation_keys=("niwa2009", "netsolp2021", "rp3net2026", "meltome2020"),
        notes="Distinct expression, production, purification-usability and thermal-stability endpoints remain separate; only the release-gated configured primary expression head contributes to the rank prior.",
    )]
