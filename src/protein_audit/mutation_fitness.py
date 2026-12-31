"""Compact cross-assay mutation-tolerance prior trained on ProteinGym.

The bundled model is deliberately narrow.  It estimates whether a substitution
variant resembles the assay-specific "fit" class across the training assays.  It
does not predict a shared activity value and it abstains for reference-free,
indel, fusion and chimeric sequences.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import bisect
import math
import struct
import re
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any, Iterable

from .constants import STANDARD_AMINO_ACIDS
from .first_plate import _BLOSUM62
from .models import MetricResult
from .uncertainty import formalize_prediction_support


SCHEMA = "protein-audit-cross-assay-mutation-fitness/2.0"
DEFAULT_MODEL_NAME = "mutation_fitness_v2.json.gz"
FEATURE_DIMENSION = 2048
HASH_OFFSET = 16
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
ENDPOINT_HEADS = (
    "global", "activity", "binding", "expression", "stability", "organismal_fitness",
)
_MUTATION = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")
_HYDROPHOBIC = frozenset("AVILMFWY")
_POSITIVE = frozenset("KRH")
_NEGATIVE = frozenset("DE")
_VOLUME = {
    "A": 88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9,
    "G": 60.1, "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7,
    "M": 162.9, "N": 114.1, "P": 112.7, "Q": 143.8, "R": 173.4,
    "S": 89.0, "T": 116.1, "V": 140.0, "W": 227.8, "Y": 193.6,
}


def parse_proteingym_mutations(label: str) -> list[tuple[int, str, str]]:
    """Parse ProteinGym's colon-separated 1-based substitution notation."""

    text = str(label or "").strip()
    if not text:
        return []
    result: list[tuple[int, str, str]] = []
    for token in text.split(":"):
        match = _MUTATION.fullmatch(token.strip().upper())
        if not match:
            return []
        reference, position, alternate = match.groups()
        result.append((int(position), reference, alternate))
    return result


def mutation_label_from_sequences(reference: str, candidate: str) -> str | None:
    """Return ProteinGym notation for equal-length canonical sequences."""

    if (
        not reference or len(reference) != len(candidate)
        or not set(reference) <= STANDARD_AMINO_ACIDS
        or not set(candidate) <= STANDARD_AMINO_ACIDS
    ):
        return None
    tokens = [
        f"{left}{position}{right}"
        for position, (left, right) in enumerate(zip(reference, candidate, strict=True), start=1)
        if left != right
    ]
    return ":".join(tokens)


def reconstruct_reference(
    mutated_sequence: str, mutations: Iterable[tuple[int, str, str]]
) -> str | None:
    """Reverse validated substitutions to reconstruct an assay reference."""

    sequence = list(mutated_sequence)
    for position, reference, alternate in mutations:
        index = position - 1
        if index < 0 or index >= len(sequence) or sequence[index] != alternate:
            return None
        sequence[index] = reference
    return "".join(sequence)


@lru_cache(maxsize=16_384)
def _hash_index(token: str) -> int:
    digest = hashlib.sha256(token.encode("ascii")).digest()
    return HASH_OFFSET + int.from_bytes(digest[:4], "little") % (FEATURE_DIMENSION - HASH_OFFSET)


def _charge(residue: str) -> int:
    return int(residue in _POSITIVE) - int(residue in _NEGATIVE)


def mutation_fitness_features(
    reference: str,
    candidate: str,
    *,
    mutation_label: str | None = None,
) -> dict[int, float]:
    """Return the dependency-free sparse feature vector used in training."""

    label = mutation_label if mutation_label is not None else mutation_label_from_sequences(
        reference, candidate
    )
    mutations = parse_proteingym_mutations(label or "")
    if not mutations or len(reference) != len(candidate):
        return {}
    for position, left, right in mutations:
        index = position - 1
        if index >= len(reference) or reference[index] != left or candidate[index] != right:
            return {}

    length = len(reference)
    blosum = sum(
        _BLOSUM62[(left, right)] - _BLOSUM62[(left, left)]
        for _, left, right in mutations
    )
    delta_hydrophobic = sum(
        int(right in _HYDROPHOBIC) - int(left in _HYDROPHOBIC)
        for _, left, right in mutations
    )
    delta_charge = sum(_charge(right) - _charge(left) for _, left, right in mutations)
    delta_volume = sum(_VOLUME[right] - _VOLUME[left] for _, left, right in mutations)
    relative_positions = [(position - 1) / max(length - 1, 1) for position, _, _ in mutations]
    adjacent = sum(
        right[0] - left[0] == 1
        for left, right in zip(mutations, mutations[1:])
    )
    values: dict[int, float] = {
        0: min(len(mutations), 20) / 10.0,
        1: min(math.log2(max(length, 1)), 12.0) / 12.0,
        2: max(-4.0, min(2.0, blosum / 10.0)),
        3: delta_hydrophobic / 10.0,
        4: delta_charge / 10.0,
        5: delta_volume / 1000.0,
        6: sum(relative_positions) / len(relative_positions),
        7: min(relative_positions),
        8: max(relative_positions),
        9: adjacent / max(len(mutations) - 1, 1),
    }

    def add(token: str, value: float = 1.0) -> None:
        index = _hash_index(token)
        values[index] = values.get(index, 0.0) + value

    add(f"count:{min(len(mutations), 10)}")
    add(f"length-bin:{min(int(math.log2(max(length, 1))), 12)}")
    for position, left, right in mutations:
        index = position - 1
        position_bin = min(19, 20 * index // max(length, 1))
        region = ("N", "M", "C")[min(2, 3 * index // max(length, 1))]
        previous = reference[index - 1] if index else "^"
        following = reference[index + 1] if index + 1 < length else "$"
        add(f"sub:{left}>{right}")
        add(f"wt:{left}")
        add(f"alt:{right}")
        add(f"sub-pos:{left}>{right}:{position_bin}")
        add(f"region:{region}:{left}>{right}")
        add(f"context:{previous}{left}{following}")
        add(f"left:{previous}:{left}>{right}")
        add(f"right:{following}:{left}>{right}")
    return values


def mutation_fitness_dense_features(
    reference: str,
    candidate: str,
    *,
    mutation_label: str | None = None,
) -> list[float]:
    """Return the explicit, dependency-free feature vector used by the v2 trees."""

    label = mutation_label if mutation_label is not None else mutation_label_from_sequences(
        reference, candidate
    )
    mutations = parse_proteingym_mutations(label or "")
    if not mutations or len(reference) != len(candidate):
        return []
    for position, left, right in mutations:
        index = position - 1
        if index >= len(reference) or reference[index] != left or candidate[index] != right:
            return []

    length = len(reference)
    count = len(mutations)
    blosum_values = [
        _BLOSUM62[(left, right)] - _BLOSUM62[(left, left)]
        for _, left, right in mutations
    ]
    delta_hydrophobic = [
        int(right in _HYDROPHOBIC) - int(left in _HYDROPHOBIC)
        for _, left, right in mutations
    ]
    delta_charge = [_charge(right) - _charge(left) for _, left, right in mutations]
    delta_volume = [_VOLUME[right] - _VOLUME[left] for _, left, right in mutations]
    positions = [(position - 1) / max(length - 1, 1) for position, _, _ in mutations]
    mean_position = sum(positions) / count
    position_variance = sum((value - mean_position) ** 2 for value in positions) / count
    adjacent = sum(
        right[0] - left[0] == 1
        for left, right in zip(mutations, mutations[1:])
    )
    features = [
        min(count, 20) / 20.0,
        min(math.log2(max(length, 1)), 14.0) / 14.0,
        sum(blosum_values) / max(12.0 * count, 1.0),
        min(blosum_values) / 12.0,
        max(blosum_values) / 12.0,
        sum(delta_hydrophobic) / count,
        sum(delta_charge) / max(2.0 * count, 1.0),
        sum(delta_volume) / max(180.0 * count, 1.0),
        mean_position,
        min(positions),
        max(positions),
        math.sqrt(position_variance),
        adjacent / max(count - 1, 1),
        count / max(length, 1),
    ]
    for sequence in (reference, candidate):
        features.extend(sequence.count(residue) / length for residue in AMINO_ACIDS)
    features.extend(
        (candidate.count(residue) - reference.count(residue)) / max(count, 1)
        for residue in AMINO_ACIDS
    )
    features.extend(
        sum(left == residue for _, left, _ in mutations) / count
        for residue in AMINO_ACIDS
    )
    features.extend(
        sum(right == residue for _, _, right in mutations) / count
        for residue in AMINO_ACIDS
    )
    for position_bin in range(20):
        features.append(sum(min(19, int(value * 20)) == position_bin for value in positions) / count)
    local_residues: list[str] = []
    for position, _, _ in mutations:
        index = position - 1
        local_residues.extend(reference[max(0, index - 2):min(length, index + 3)])
    features.extend(
        local_residues.count(residue) / max(len(local_residues), 1)
        for residue in AMINO_ACIDS
    )
    return features


MUTATION_FEATURE_COUNT = 154

# Names for mutation_fitness_dense_features, in the order it emits them. The
# vector was describable only by reading the function until now, which made every
# analysis built on it cite column numbers instead of meanings.
MUTATION_FEATURE_NAMES: tuple[str, ...] = (
    "mutation_count_capped",
    "log_sequence_length",
    "blosum62_sum",
    "blosum62_min",
    "blosum62_max",
    "hydrophobicity_delta_sum",
    "charge_delta_sum",
    "volume_delta_sum",
    "mean_relative_position",
    "min_relative_position",
    "max_relative_position",
    "position_spread",
    "adjacent_mutation_fraction",
    "mutation_density",
    *(f"reference_composition_{residue}" for residue in AMINO_ACIDS),
    *(f"candidate_composition_{residue}" for residue in AMINO_ACIDS),
    *(f"composition_delta_{residue}" for residue in AMINO_ACIDS),
    *(f"wildtype_residue_fraction_{residue}" for residue in AMINO_ACIDS),
    *(f"mutant_residue_fraction_{residue}" for residue in AMINO_ACIDS),
    *(f"position_bin_{index:02d}" for index in range(20)),
    *(f"local_window_composition_{residue}" for residue in AMINO_ACIDS),
)
assert len(MUTATION_FEATURE_NAMES) == MUTATION_FEATURE_COUNT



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


def _head_prediction(features: list[float], head: dict[str, Any]) -> dict[str, Any]:
    raw = float(head["baseline"])
    for tree in head["trees"]:
        raw += _tree_value(features, tree)
    raw = max(-40.0, min(40.0, raw))
    uncalibrated = 1.0 / (1.0 + math.exp(-raw))
    calibration = head.get("calibration") or {}
    calibrated = 1.0 / (1.0 + math.exp(-max(
        -40.0,
        min(40.0, float(calibration.get("slope", 1.0)) * raw + float(calibration.get("intercept", 0.0))),
    )))
    quantiles = [float(value) for value in head["training_prediction_quantiles"]]
    percentile = bisect.bisect_right(quantiles, uncalibrated) / max(len(quantiles), 1)
    low = head.get("feature_central_98pct_low") or []
    high = head.get("feature_central_98pct_high") or []
    in_range = (
        sum(float(lower) <= value <= float(upper) for value, lower, upper in zip(features, low, high, strict=True))
        / len(features)
        if len(low) == len(features) == len(high) else 1.0
    )
    eligible = bool(head.get("release_gate_passed")) and in_range >= 0.95
    probability_valid = bool(calibration.get("probability_release_gate_passed"))
    return {
        "status": "rankable_prediction" if eligible else "low_support_prediction",
        "ranking_eligible": eligible,
        "rank_score_0_to_1": round(percentile, 6),
        "calibrated_probability_0_to_1": round(calibrated, 6) if probability_valid else None,
        "uncalibrated_model_score_0_to_1": round(uncalibrated, 6),
        "probability_interpretation_valid": probability_valid,
        "feature_in_range_fraction": round(in_range, 6),
        "endpoint": head.get("endpoint"),
        "validation": head.get("validation", {}),
    }


@lru_cache(maxsize=4)
def _load_model(path: str | None = None) -> dict[str, Any]:
    payload = (
        Path(path).read_bytes()
        if path
        else files("protein_audit").joinpath("model_data", DEFAULT_MODEL_NAME).read_bytes()
    )
    model = json.loads(gzip.decompress(payload).decode("utf-8"))
    if model.get("schema_version") != SCHEMA:
        raise ValueError("unsupported cross-assay mutation-fitness model schema")
    if int(model.get("feature_count", -1)) != MUTATION_FEATURE_COUNT:
        raise ValueError("cross-assay mutation-fitness model has the wrong feature count")
    return model


def predict_mutation_fitness(
    reference: str,
    candidate: str,
    *,
    model_path: str | None = None,
) -> dict[str, Any]:
    """Estimate cross-assay fit-class retention and abstain outside scope."""

    label = mutation_label_from_sequences(reference, candidate)
    mutations = parse_proteingym_mutations(label or "")
    base = {
        "model_id": None,
        "endpoint": "ProteinGym assay-specific fit-class membership",
        "claim_limit": (
            "cross-assay substitution-tolerance prior; not activity, affinity, stability, "
            "expression yield, or a measured probability for this protein"
        ),
    }
    if label is None:
        return {
            **base, "status": "out_of_domain", "ranking_eligible": False,
            "fitness_probability_0_to_1": None,
            "applicability_reasons": ["indels, fusions, chimeras and non-canonical sequences are outside this model"],
        }
    if not mutations:
        return {
            **base, "status": "parent_identical", "ranking_eligible": False,
            "fitness_probability_0_to_1": None,
            "applicability_reasons": ["no substitutions relative to the supplied parent"],
        }
    try:
        model = _load_model(str(Path(model_path).resolve()) if model_path else None)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
        return {
            **base, "status": "unavailable", "ranking_eligible": False,
            "fitness_probability_0_to_1": None, "applicability_reasons": [str(exc)],
        }
    reasons: list[str] = []
    applicability = model["applicability"]
    if len(mutations) > int(applicability["observed_maximum_mutations"]):
        reasons.append("mutation count exceeds the observed training range")
    if not int(applicability["observed_minimum_length"]) <= len(reference) <= int(
        applicability["observed_maximum_length"]
    ):
        reasons.append("sequence length is outside the observed training range")
    features = [_as_float32(value) for value in mutation_fitness_dense_features(
        reference, candidate, mutation_label=label
    )]
    heads = {name: _head_prediction(features, head) for name, head in model["heads"].items()}
    global_head = heads["global"]
    ranking_eligible = bool(global_head["ranking_eligible"]) and not reasons
    rank_score = global_head["rank_score_0_to_1"]
    probability = global_head["calibrated_probability_0_to_1"]
    return {
        **base,
        "model_id": model["model_id"],
        "status": "rankable_prediction" if ranking_eligible else "low_support_prediction",
        "ranking_eligible": ranking_eligible,
        "fitness_rank_score_0_to_1": rank_score,
        "fitness_probability_0_to_1": probability,
        "endpoint_heads": heads,
        "effect_class": (
            "higher_cross_assay_tolerance" if rank_score >= 0.70
            else "lower_cross_assay_tolerance" if rank_score <= 0.30
            else "uncertain_cross_assay_tolerance"
        ),
        "mutation_count": len(mutations),
        "mutation_label": label,
        "applicability_reasons": reasons,
        "validation": model["validation"],
        "training_scope": model["training_scope"],
    }


def mutation_fitness_metrics(
    reference: str, candidate: str, *, model_path: str | None = None
) -> list[MetricResult]:
    value = formalize_prediction_support(
        predict_mutation_fitness(reference, candidate, model_path=model_path)
    )
    return [MetricResult(
        metric_id="proteingym_cross_assay_mutation_fitness",
        label="Cross-assay substitution tolerance",
        value=value,
        unit=None,
        method="compact endpoint-aware gradient-boosted trees trained with sequence-similarity components held out",
        applicability="canonical equal-length substitution variants with an explicit parent",
        evidence_level="experimentally trained, held-protein validation; conservative transfer prior",
        citation_keys=("proteingym2023",),
        notes=value["claim_limit"],
    )]
