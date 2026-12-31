"""Compact, locally executed miniprotein folding-stability model.

The bundled model is deliberately narrow: it was trained on the TAPE curation of
Rocklin et al. miniproteins and is only applied to canonical 43--50 residue chains.
It predicts the assay's stability-score scale, not thermodynamic delta-G.
"""

from __future__ import annotations

import gzip
import json
import math
import struct
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from .constants import KYTE_DOOLITTLE, STANDARD_AMINO_ACIDS
from .models import MetricResult
from .uncertainty import formalize_prediction_support


AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {residue: index for index, residue in enumerate(AA_ORDER)}
DEFAULT_MODEL_NAME = "miniprotein_stability_v1.json.gz"


def stability_features(sequence: str) -> list[float]:
    """Return the dependency-free 547-feature representation used for training."""
    invalid = sorted(set(sequence) - STANDARD_AMINO_ACIDS)
    if invalid:
        raise ValueError("stability features require canonical residues: " + ", ".join(invalid))
    length = len(sequence)
    if not length:
        raise ValueError("stability features require a non-empty sequence")
    composition = [0.0] * len(AA_ORDER)
    for residue in sequence:
        composition[AA_INDEX[residue]] += 1.0
    output = [value / length for value in composition]

    dipeptides = [0.0] * (len(AA_ORDER) ** 2)
    for left, right in zip(sequence, sequence[1:]):
        dipeptides[AA_INDEX[left] * len(AA_ORDER) + AA_INDEX[right]] += 1.0
    denominator = max(length - 1, 1)
    output.extend(value / denominator for value in dipeptides)

    for bin_count in (2, 4):
        for bin_index in range(bin_count):
            start = round(bin_index * length / bin_count)
            end = round((bin_index + 1) * length / bin_count)
            segment = sequence[start:end]
            counts = [0.0] * len(AA_ORDER)
            for residue in segment:
                counts[AA_INDEX[residue]] += 1.0
            output.extend(value / max(len(segment), 1) for value in counts)

    hydropathy = [KYTE_DOOLITTLE[residue] for residue in sequence]
    hydropathy_mean = sum(hydropathy) / length
    hydropathy_variance = sum((value - hydropathy_mean) ** 2 for value in hydropathy) / length
    output.extend([
        length / 100.0,
        hydropathy_mean,
        math.sqrt(hydropathy_variance),
        min(hydropathy),
        max(hydropathy),
        sum(residue in "DEKR" for residue in sequence) / length,
        sum(residue in "GP" for residue in sequence) / length,
    ])
    return output


@lru_cache(maxsize=4)
def _load_model(path: str | None = None) -> dict[str, Any]:
    payload = (
        Path(path).read_bytes()
        if path
        else files("protein_audit").joinpath("model_data", DEFAULT_MODEL_NAME).read_bytes()
    )
    model = json.loads(gzip.decompress(payload).decode("utf-8"))
    if model.get("schema_version") != "protein-audit-miniprotein-stability/1.0":
        raise ValueError("unsupported miniprotein stability model schema")
    if int(model.get("feature_count", -1)) != 547:
        raise ValueError("miniprotein stability model has the wrong feature count")
    return model


def _tree_value(features: list[float], tree: dict[str, list[Any]]) -> tuple[float, int]:
    node = 0
    while not tree["leaf"][node]:
        feature = int(tree["feature"][node])
        node = int(tree["left"][node] if features[feature] <= tree["threshold"][node] else tree["right"][node])
    return float(tree["value"][node]), int(tree["count"][node])


def _as_float32(value: float) -> float:
    """Match the float32 feature matrix used during model training."""
    return struct.unpack("<f", struct.pack("<f", value))[0]


def predict_miniprotein_stability(
    sequence: str, *, model_path: str | None = None
) -> dict[str, Any]:
    model = _load_model(str(Path(model_path).resolve()) if model_path else None)
    applicability = model["applicability"]
    length = len(sequence)
    invalid = sorted(set(sequence) - STANDARD_AMINO_ACIDS)
    reasons: list[str] = []
    if invalid:
        reasons.append("non-canonical residues: " + ", ".join(invalid))
    if not int(applicability["minimum_length"]) <= length <= int(applicability["maximum_length"]):
        reasons.append(
            f"length {length} is outside the validated {applicability['minimum_length']}--{applicability['maximum_length']} residue range"
        )
    if reasons:
        return {
            "status": "out_of_domain", "score": None, "validation_absolute_error_80": None,
            "validation_error_reference_band_80": None, "support": "out_of_domain",
            "applicability_reasons": reasons, "model_id": model["model_id"],
        }

    feature_values = [_as_float32(value) for value in stability_features(sequence)]
    prediction = float(model["baseline"])
    leaf_counts: list[int] = []
    for tree in model["trees"]:
        value, count = _tree_value(feature_values, tree)
        prediction += value
        leaf_counts.append(count)

    lower = model["feature_central_98pct_low"]
    upper = model["feature_central_98pct_high"]
    in_range_fraction = sum(
        float(low) <= value <= float(high)
        for value, low, high in zip(feature_values, lower, upper, strict=True)
    ) / len(feature_values)
    if in_range_fraction >= 0.99:
        support = "high"
    elif in_range_fraction >= 0.95:
        support = "moderate"
    else:
        support = "low"
    uncertainty = float(model["calibration"][support]["absolute_error_80"])
    return {
        "status": "predicted_model_score", "score": round(prediction, 6),
        "score_scale": "TAPE/Rocklin protease-resistance-derived stability score",
        "validation_absolute_error_80": round(uncertainty, 6),
        "validation_error_reference_band_80": [round(prediction - uncertainty, 6), round(prediction + uncertainty, 6)],
        "error_reference_limit": "80th-percentile absolute error in the official validation split/support stratum; not a calibrated prediction interval or coverage guarantee",
        "biological_scope_status": "numerically in domain; a compact folded miniprotein is assumed but not established from sequence length alone",
        "support": support, "feature_in_range_fraction": round(in_range_fraction, 6),
        "median_training_leaf_support": int(sorted(leaf_counts)[len(leaf_counts) // 2]),
        "applicability_reasons": [], "model_id": model["model_id"],
        "validation": model["validation"],
        "claim_limit": "experimentally trained miniprotein folding-stability proxy; not an experimental measurement, delta-G, activity, expression yield or a universal protein score",
    }


def miniprotein_stability_metrics(
    sequence: str, *, model_path: str | None = None
) -> list[MetricResult]:
    try:
        value = predict_miniprotein_stability(sequence, model_path=model_path)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
        value = {
            "status": "unavailable", "score": None, "validation_absolute_error_80": None,
            "validation_error_reference_band_80": None, "support": "unavailable",
            "applicability_reasons": [str(exc)],
        }
    value = formalize_prediction_support(
        value,
        coverage=(
            float(value["feature_in_range_fraction"])
            if isinstance(value.get("feature_in_range_fraction"), (int, float))
            else None
        ),
    )
    return [MetricResult(
        metric_id="miniprotein_folding_stability",
        label="Experimental miniprotein folding-stability score",
        value=value,
        unit=None,
        method="compact histogram gradient-boosted trees on composition, dipeptide and positional sequence features",
        applicability="canonical 43--50 residue miniproteins on the TAPE/Rocklin assay scale",
        evidence_level="experimentally trained model; official TAPE split, parent-disjoint for tested dense mutation landscapes but not topology-disjoint; experimental release",
        citation_keys=("rocklin2017", "tape2019"),
        notes="The model abstains outside its validated length/alphabet domain and must not be interpreted as thermodynamic delta-G.",
    )]
