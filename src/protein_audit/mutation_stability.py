"""Compact parent-relative single-substitution stability prediction.

The model is trained on FireProtDB's curated ProTherm slice.  It deliberately
abstains for de novo sequences, fusions, indels and multi-mutants because those
constructs are outside the training design.
"""

from __future__ import annotations

import bisect
import gzip
import json
import struct
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from .constants import KYTE_DOOLITTLE, STANDARD_AMINO_ACIDS
from .models import MetricResult
from .uncertainty import formalize_prediction_support
from .stability import AA_INDEX, AA_ORDER, stability_features


DEFAULT_MODEL_NAME = "mutation_stability_v1.json.gz"
SCHEMA = "protein-audit-mutation-stability/1.0"
CONTEXT_RADIUS = 5
CONTEXT_ALPHABET = AA_ORDER + "-"
VOLUME = {
    "A": 88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9,
    "G": 60.1, "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7,
    "M": 162.9, "N": 114.1, "P": 112.7, "Q": 143.8, "R": 173.4,
    "S": 89.0, "T": 116.1, "V": 140.0, "W": 227.8, "Y": 193.6,
}
FEATURE_COUNT = 2 * 547 + 2 + 2 * len(AA_ORDER) + (2 * CONTEXT_RADIUS + 1) * len(CONTEXT_ALPHABET) + 6 + 4


def mutation_stability_features(
    parent: str, candidate: str, *, position: int,
    ph: float | None = None, temperature_c: float | None = None,
) -> list[float]:
    """Represent a validated, 1-based single substitution and assay context."""
    if len(parent) != len(candidate) or not parent:
        raise ValueError("mutation stability features require equal non-empty lengths")
    if not 1 <= position <= len(parent):
        raise ValueError("mutation position is outside the parent sequence")
    invalid = sorted((set(parent) | set(candidate)) - STANDARD_AMINO_ACIDS)
    if invalid:
        raise ValueError("mutation stability features require canonical residues")
    differences = [index for index, pair in enumerate(zip(parent, candidate, strict=True)) if pair[0] != pair[1]]
    if differences != [position - 1]:
        raise ValueError("mutation stability features require exactly one stated substitution")
    source, target = parent[position - 1], candidate[position - 1]
    parent_features = stability_features(parent)
    candidate_features = stability_features(candidate)
    output = list(parent_features)
    output.extend(right - left for left, right in zip(parent_features, candidate_features, strict=True))
    output.extend([
        (position - 1) / max(len(parent) - 1, 1),
        min(position - 1, len(parent) - position) / max(len(parent) - 1, 1),
    ])
    source_one_hot = [0.0] * len(AA_ORDER)
    target_one_hot = [0.0] * len(AA_ORDER)
    source_one_hot[AA_INDEX[source]] = 1.0
    target_one_hot[AA_INDEX[target]] = 1.0
    output.extend(source_one_hot)
    output.extend(target_one_hot)
    context_index = {residue: index for index, residue in enumerate(CONTEXT_ALPHABET)}
    for offset in range(-CONTEXT_RADIUS, CONTEXT_RADIUS + 1):
        residue_index = position - 1 + offset
        residue = parent[residue_index] if 0 <= residue_index < len(parent) else "-"
        one_hot = [0.0] * len(CONTEXT_ALPHABET)
        one_hot[context_index[residue]] = 1.0
        output.extend(one_hot)
    source_charge = 1.0 if source in "KR" else -1.0 if source in "DE" else 0.0
    target_charge = 1.0 if target in "KR" else -1.0 if target in "DE" else 0.0
    output.extend([
        KYTE_DOOLITTLE[target] - KYTE_DOOLITTLE[source],
        (VOLUME[target] - VOLUME[source]) / 100.0,
        target_charge - source_charge,
        float(target in "FWY") - float(source in "FWY"),
        float(target in "GP") - float(source in "GP"),
        float(target == "C") - float(source == "C"),
        (7.0 if ph is None else float(ph)) / 14.0,
        float(ph is None),
        (25.0 if temperature_c is None else float(temperature_c)) / 100.0,
        float(temperature_c is None),
    ])
    if len(output) != FEATURE_COUNT:
        raise RuntimeError(f"mutation stability feature count changed: {len(output)}")
    return output


@lru_cache(maxsize=4)
def _load_model(path: str | None = None) -> dict[str, Any]:
    payload = (
        Path(path).read_bytes()
        if path else files("protein_audit").joinpath("model_data", DEFAULT_MODEL_NAME).read_bytes()
    )
    model = json.loads(gzip.decompress(payload).decode("utf-8"))
    if model.get("schema_version") != SCHEMA:
        raise ValueError("unsupported mutation-stability model schema")
    if int(model.get("feature_count", -1)) != FEATURE_COUNT:
        raise ValueError("mutation-stability model has the wrong feature count")
    return model


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", value))[0]


def _tree_value(features: list[float], tree: dict[str, list[Any]]) -> float:
    node = 0
    while not tree["leaf"][node]:
        feature = int(tree["feature"][node])
        node = int(tree["left"][node] if features[feature] <= tree["threshold"][node] else tree["right"][node])
    return float(tree["value"][node])


def _predict_head(features: list[float], head: dict[str, Any]) -> dict[str, Any]:
    prediction = float(head["baseline"]) + sum(_tree_value(features, tree) for tree in head["trees"])
    in_range_fraction = sum(
        float(lower) <= value <= float(upper)
        for value, lower, upper in zip(
            features, head["feature_central_98pct_low"], head["feature_central_98pct_high"], strict=True
        )
    ) / len(features)
    support = "high" if in_range_fraction >= 0.99 else "moderate" if in_range_fraction >= 0.95 else "low"
    error = float((head["calibration"].get(support) or head["calibration"]["all"])["absolute_error_80"])
    reasons = [] if support != "low" else ["mutation or sequence features are outside the central training range"]
    eligible = bool(head["release_gate_passed"]) and not reasons
    quantiles = [float(value) for value in head["training_prediction_quantiles"]]
    percentile = bisect.bisect_right(quantiles, prediction) / len(quantiles)
    lower, upper = prediction - error, prediction + error
    if head["beneficial_direction"] == "higher":
        effect = "stabilizing" if lower > float(head["neutral_threshold"]) else "destabilizing" if upper < -float(head["neutral_threshold"]) else "uncertain"
        beneficial_percentile = percentile
    else:
        effect = "stabilizing" if upper < -float(head["neutral_threshold"]) else "destabilizing" if lower > float(head["neutral_threshold"]) else "uncertain"
        beneficial_percentile = 1.0 - percentile
    return {
        "status": "rankable_prediction" if eligible else "low_support_prediction",
        "prediction": round(prediction, 6), "unit": head["unit"],
        "effect_class_from_error_band": effect,
        "beneficial_training_percentile_0_to_1": round(beneficial_percentile, 6),
        "validation_absolute_error_80": round(error, 6),
        "validation_error_reference_band_80": [round(lower, 6), round(upper, 6)],
        "support": support, "feature_in_range_fraction": round(in_range_fraction, 6),
        "ranking_eligible": eligible, "applicability_reasons": reasons,
        "endpoint": head["endpoint"], "assay_context": head["assay_context"],
        "validation": head["validation"],
    }


def predict_mutation_stability(
    parent: str, candidate: str, *, ph: float | None = 7.0,
    temperature_c: float | None = None, model_path: str | None = None,
) -> dict[str, Any]:
    """Predict ProTherm-scale effects for one explicit substitution."""
    model = _load_model(str(Path(model_path).resolve()) if model_path else None)
    reasons: list[str] = []
    invalid = sorted((set(parent) | set(candidate)) - STANDARD_AMINO_ACIDS)
    if invalid:
        reasons.append("non-canonical residues: " + ", ".join(invalid))
    if len(parent) != len(candidate):
        reasons.append("parent and candidate lengths differ")
    differences = [index for index, pair in enumerate(zip(parent, candidate)) if pair[0] != pair[1]]
    if len(parent) == len(candidate) and len(differences) != 1:
        reasons.append(f"exactly one substitution is required; observed {len(differences)}")
    applicability = model["applicability"]
    if not int(applicability["minimum_length"]) <= len(parent) <= int(applicability["maximum_length"]):
        reasons.append("parent length is outside the observed training range")
    if ph is not None and not 0.0 <= ph <= 14.0:
        reasons.append("pH must be between 0 and 14")
    if temperature_c is not None and not -20.0 <= temperature_c <= 150.0:
        reasons.append("assay temperature is outside the supported range")
    if reasons:
        return {
            "status": "out_of_domain", "ranking_eligible": False,
            "stabilizing_score_0_to_1": None, "applicability_reasons": reasons,
            "heads": {}, "model_id": model["model_id"],
        }
    position = differences[0] + 1
    features = [_float32(value) for value in mutation_stability_features(
        parent, candidate, position=position, ph=ph, temperature_c=temperature_c
    )]
    heads = {name: _predict_head(features, head) for name, head in model["heads"].items()}
    eligible_heads = [head for head in heads.values() if head["ranking_eligible"]]
    score = (
        sum(float(head["beneficial_training_percentile_0_to_1"]) for head in eligible_heads) / len(eligible_heads)
        if eligible_heads else None
    )
    classes = {head["effect_class_from_error_band"] for head in eligible_heads} - {"uncertain"}
    effect = next(iter(classes)) if len(classes) == 1 else "inconclusive" if len(classes) > 1 else "uncertain"
    return {
        "status": "rankable_prediction" if eligible_heads else "low_support_prediction",
        "ranking_eligible": bool(eligible_heads),
        "stabilizing_score_0_to_1": round(score, 6) if score is not None else None,
        "effect_class": effect,
        "mutation": f"{parent[position - 1]}{position}{candidate[position - 1]}",
        "condition_context": {"ph": ph, "temperature_c": temperature_c},
        "applicability_reasons": sorted({reason for head in heads.values() for reason in head["applicability_reasons"]}),
        "heads": heads, "model_id": model["model_id"],
        "claim_limit": "sequence-only, parent-relative ProTherm prescreen for one substitution; not a measurement, structure calculation, activity prediction, or additive multi-mutant estimate",
    }


def mutation_stability_metrics(
    parent: str, candidate: str, *, ph: float | None = 7.0,
    temperature_c: float | None = None, model_path: str | None = None,
) -> list[MetricResult]:
    try:
        value = predict_mutation_stability(
            parent, candidate, ph=ph, temperature_c=temperature_c, model_path=model_path
        )
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
        value = {
            "status": "unavailable", "ranking_eligible": False,
            "stabilizing_score_0_to_1": None, "applicability_reasons": [str(exc)], "heads": {},
        }
    value = formalize_prediction_support(value)
    return [MetricResult(
        metric_id="empirical_single_mutation_stability",
        label="Empirical single-mutation stability prescreen",
        value=value, unit=None,
        method="compact condition-aware gradient-boosted trees on parent sequence, substitution and local context features",
        applicability="canonical, explicit parent/candidate pairs differing by exactly one substitution",
        evidence_level="experimentally trained; InterPro-family-component-disjoint release test",
        citation_keys=("fireprotdb2026",),
        notes="Delta-Tm and delta-delta-G remain separate heads; fusions, indels, multi-mutants and parent-free designs explicitly abstain.",
    )]
