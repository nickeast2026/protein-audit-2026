"""Compact structure-aware substitution-tolerance model.

The feature path follows the experimentally useful lesson shared by ProSST,
S3F and related models: a mutation must be interpreted in its residue-level 3-D
microenvironment.  It remains deliberately narrower than those large models and
abstains when the parent-to-structure mapping is weak.
"""

from __future__ import annotations

import gzip
import json
import math
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from .first_plate import _BLOSUM62
from .models import MetricResult
from .uncertainty import formalize_prediction_support
from .mutation_fitness import (
    MUTATION_FEATURE_COUNT,
    _head_prediction,
    mutation_fitness_dense_features,
    mutation_label_from_sequences,
    parse_proteingym_mutations,
)


SCHEMA = "protein-audit-structure-aware-mutation-fitness/1.0"
DEFAULT_MODEL_NAME = "structure_mutation_fitness_v1.json.gz"
STRUCTURE_FEATURE_COUNT = 41
# Names for structure_mutation_features, in emission order. Six of these are
# constant whenever no ligand context is supplied and the structures are all
# predicted, which is what let a tie-blind ranking mistake them for signal in
# validation/zero-shot-blend-0.25; naming them makes that visible rather than
# something to rediscover.
STRUCTURE_FEATURE_NAMES: tuple[str, ...] = (
    "mapped_mutation_fraction",
    "mean_structure_confidence",
    "min_structure_confidence",
    "mean_neighbor_count_10a",
    "max_neighbor_count_10a",
    "exposed_fraction",
    "intermediate_exposure_fraction",
    "buried_fraction",
    "neighbor_hydrophobic_fraction",
    "neighbor_charged_fraction",
    "neighbor_aromatic_fraction",
    "neighbor_gly_pro_cys_fraction",
    "nonlocal_neighbor_fraction_10a",
    "interface_contact_fraction",
    "mean_interface_contact_count",
    "mean_blosum62",
    "min_blosum62",
    "mean_hydrophobicity_delta",
    "mean_charge_delta",
    "mean_absolute_charge_delta",
    "mean_volume_delta",
    "mean_absolute_volume_delta",
    "proline_introduced_fraction",
    "glycine_introduced_fraction",
    "cysteine_net_change",
    "buried_nonconservative_fraction",
    "exposed_hydrophobicity_increase_fraction",
    "confident_buried_nonconservative_fraction",
    "min_mutation_pair_distance",
    "mean_mutation_pair_distance",
    "close_pair_fraction",
    "nonlocal_close_pair_fraction",
    "cofactor_or_nucleotide_contact_fraction",
    "ion_or_metal_contact_fraction",
    "unclassified_hetero_contact_fraction",
    "buffer_or_additive_contact_fraction",
    "ligand_contact_fraction",
    "is_experimental_structure",
    "mapped_coverage",
    "mapped_identity",
    "mean_plddt",
)
assert len(STRUCTURE_FEATURE_NAMES) == STRUCTURE_FEATURE_COUNT

_HYDROPHOBIC = frozenset("AVILMFWY")
_POSITIVE = frozenset("KRH")
_NEGATIVE = frozenset("DE")
_VOLUME = {
    "A": 88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9,
    "G": 60.1, "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7,
    "M": 162.9, "N": 114.1, "P": 112.7, "Q": 143.8, "R": 173.4,
    "S": 89.0, "T": 116.1, "V": 140.0, "W": 227.8, "Y": 193.6,
}


def _charge(residue: str) -> int:
    return int(residue in _POSITIVE) - int(residue in _NEGATIVE)


def _mean(values: list[float], default: float = 0.0) -> float:
    return sum(values) / len(values) if values else default


def _clip(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def structure_mutation_features(
    reference: str,
    candidate: str,
    structure_context: dict[str, Any],
    *,
    mutation_label: str | None = None,
) -> list[float]:
    """Return residue-microenvironment features for substitution variants."""

    label = mutation_label if mutation_label is not None else mutation_label_from_sequences(
        reference, candidate
    )
    mutations = parse_proteingym_mutations(label or "")
    if not mutations or len(reference) != len(candidate):
        return []
    position_context = structure_context.get("reference_position_context") or {}
    mapped: list[tuple[int, str, str, dict[str, Any]]] = []
    for position, left, right in mutations:
        context = position_context.get(position)
        if context is None:
            context = position_context.get(str(position))
        if context is not None:
            mapped.append((position, left, right, context))
    if not mapped:
        return []

    kind = str(structure_context.get("kind") or "auto")
    confidences = [
        _clip(float(item[3].get("confidence_or_bfactor") or 0.0) / 100.0, 0.0, 1.0)
        if kind == "alphafold" else 1.0
        for item in mapped
    ]
    neighbor_counts = [float(item[3].get("ca_neighbor_count_10a") or 0.0) for item in mapped]
    exposure = [str(item[3].get("exposure_proxy") or "unknown") for item in mapped]
    compositions = [item[3].get("neighbor_composition_10a") or {} for item in mapped]
    blosum = [float(_BLOSUM62[(left, right)]) for _, left, right, _ in mapped]
    hydrophobic_delta = [
        float(int(right in _HYDROPHOBIC) - int(left in _HYDROPHOBIC))
        for _, left, right, _ in mapped
    ]
    charge_delta = [float(_charge(right) - _charge(left)) for _, left, right, _ in mapped]
    volume_delta = [float(_VOLUME[right] - _VOLUME[left]) for _, left, right, _ in mapped]
    nonconservative = [value < 0.0 for value in blosum]
    interface_counts = [float(item[3].get("interface_contact_count_8a") or 0.0) for item in mapped]

    roles: list[set[str]] = []
    for _, _, _, context in mapped:
        roles.append({
            str(contact.get("role") or "unclassified_hetero_group")
            for contact in context.get("heteroatom_contacts", [])
        })

    pair_distances: list[float] = []
    close_pairs = 0
    nonlocal_pairs = 0
    nonlocal_close_pairs = 0
    for left_index, left in enumerate(mapped):
        left_xyz = left[3].get("ca_xyz")
        if left_xyz is None:
            continue
        for right in mapped[left_index + 1:]:
            right_xyz = right[3].get("ca_xyz")
            if right_xyz is None:
                continue
            distance = math.sqrt(sum(
                (float(a) - float(b)) ** 2 for a, b in zip(left_xyz, right_xyz, strict=True)
            ))
            pair_distances.append(distance)
            close_pairs += int(distance <= 8.0)
            if abs(left[0] - right[0]) >= 8:
                nonlocal_pairs += 1
                nonlocal_close_pairs += int(distance <= 10.0)

    count = len(mapped)
    all_count = len(mutations)
    ligand_contact = [bool(value) for value in roles]
    features = [
        count / all_count,
        _mean(confidences),
        min(confidences),
        _mean(neighbor_counts) / 30.0,
        max(neighbor_counts) / 30.0,
        exposure.count("likely_exposed") / count,
        exposure.count("intermediate") / count,
        exposure.count("likely_buried") / count,
        _mean([float(item.get("hydrophobic_fraction") or 0.0) for item in compositions]),
        _mean([float(item.get("charged_fraction") or 0.0) for item in compositions]),
        _mean([float(item.get("aromatic_fraction") or 0.0) for item in compositions]),
        _mean([float(item.get("gly_pro_cys_fraction") or 0.0) for item in compositions]),
        _mean([float(item[3].get("nonlocal_neighbor_fraction_10a") or 0.0) for item in mapped]),
        sum(value > 0 for value in interface_counts) / count,
        _mean(interface_counts) / 10.0,
        _mean(blosum) / 8.0,
        min(blosum) / 8.0,
        _mean(hydrophobic_delta),
        _mean(charge_delta) / 2.0,
        _mean([abs(value) for value in charge_delta]) / 2.0,
        _mean(volume_delta) / 180.0,
        _mean([abs(value) for value in volume_delta]) / 180.0,
        sum(right == "P" and left != "P" for _, left, right, _ in mapped) / count,
        sum(right == "G" and left != "G" for _, left, right, _ in mapped) / count,
        sum(int(right == "C") - int(left == "C") for _, left, right, _ in mapped) / count,
        sum(exp == "likely_buried" and bad for exp, bad in zip(exposure, nonconservative, strict=True)) / count,
        sum(exp == "likely_exposed" and delta > 0 for exp, delta in zip(exposure, hydrophobic_delta, strict=True)) / count,
        sum(conf >= 0.70 and exp == "likely_buried" and bad for conf, exp, bad in zip(confidences, exposure, nonconservative, strict=True)) / count,
        _clip(min(pair_distances, default=20.0) / 20.0, 0.0, 2.0),
        _clip(_mean(pair_distances, 40.0) / 40.0, 0.0, 2.0),
        close_pairs / max(len(pair_distances), 1),
        nonlocal_close_pairs / max(nonlocal_pairs, 1),
        sum("common_cofactor_or_nucleotide" in value for value in roles) / count,
        sum("ion_or_metal" in value for value in roles) / count,
        sum("unclassified_hetero_group" in value for value in roles) / count,
        sum("common_buffer_or_crystallization_additive" in value for value in roles) / count,
        sum(ligand_contact) / count,
        float(kind == "experimental"),
        float(structure_context.get("mapped_coverage") or 0.0),
        float(structure_context.get("mapped_identity") or 0.0),
        (
            _clip(float(structure_context.get("mean_plddt") or 0.0) / 100.0, 0.0, 1.0)
            if kind == "alphafold" else 1.0
        ),
    ]
    if len(features) != STRUCTURE_FEATURE_COUNT:
        raise RuntimeError("structure-aware mutation feature count changed")
    return features


def combined_structure_mutation_features(
    reference: str,
    candidate: str,
    structure_context: dict[str, Any],
    *,
    mutation_label: str | None = None,
) -> list[float]:
    sequence_features = mutation_fitness_dense_features(
        reference, candidate, mutation_label=mutation_label
    )
    structure_features = structure_mutation_features(
        reference, candidate, structure_context, mutation_label=mutation_label
    )
    if len(sequence_features) != MUTATION_FEATURE_COUNT or not structure_features:
        return []
    return sequence_features + structure_features


@lru_cache(maxsize=4)
def _load_model(path: str | None = None) -> dict[str, Any]:
    payload = (
        Path(path).read_bytes()
        if path
        else files("protein_audit").joinpath("model_data", DEFAULT_MODEL_NAME).read_bytes()
    )
    model = json.loads(gzip.decompress(payload).decode("utf-8"))
    if model.get("schema_version") != SCHEMA:
        raise ValueError("unsupported structure-aware mutation-fitness model schema")
    if int(model.get("feature_count", -1)) != MUTATION_FEATURE_COUNT + STRUCTURE_FEATURE_COUNT:
        raise ValueError("structure-aware mutation-fitness model has the wrong feature count")
    return model


def predict_structure_mutation_fitness(
    reference: str,
    candidate: str,
    structure_context: dict[str, Any] | None,
    *,
    model_path: str | None = None,
) -> dict[str, Any]:
    """Predict substitution tolerance only when a reliable parent structure maps."""

    base = {
        "model_id": None,
        "endpoint": "ProteinGym assay-specific fit-class membership conditioned on parent structure",
        "claim_limit": (
            "structure-aware cross-assay substitution-tolerance prior; not an affinity, activity, "
            "folding, expression-yield or ligand-binding probability"
        ),
    }
    if structure_context is None:
        return {**base, "status": "not_available", "ranking_eligible": False,
                "fitness_rank_score_0_to_1": None, "applicability_reasons": ["no mapped parent structure"]}
    label = mutation_label_from_sequences(reference, candidate)
    mutations = parse_proteingym_mutations(label or "")
    if label is None or not mutations:
        return {**base, "status": "out_of_domain", "ranking_eligible": False,
                "fitness_rank_score_0_to_1": None,
                "applicability_reasons": ["requires at least one canonical substitution and no indels"]}
    features = combined_structure_mutation_features(
        reference, candidate, structure_context, mutation_label=label
    )
    if not features:
        return {**base, "status": "unmapped", "ranking_eligible": False,
                "fitness_rank_score_0_to_1": None,
                "applicability_reasons": ["no substituted residue maps to the structure"]}
    try:
        model = _load_model(str(Path(model_path).resolve()) if model_path else None)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
        return {**base, "status": "unavailable", "ranking_eligible": False,
                "fitness_rank_score_0_to_1": None, "applicability_reasons": [str(exc)]}
    reasons: list[str] = []
    mapped_fraction = features[MUTATION_FEATURE_COUNT]
    if mapped_fraction < 0.90:
        reasons.append("fewer than 90% of substituted positions map to coordinates")
    if float(structure_context.get("mapped_coverage") or 0.0) < 0.90:
        reasons.append("parent-to-structure coverage is below 90%")
    if float(structure_context.get("mapped_identity") or 0.0) < 0.90:
        reasons.append("parent-to-structure identity is below 90%")
    if (
        str(structure_context.get("kind")) == "alphafold"
        and float(structure_context.get("mean_plddt") or 0.0) < 70.0
    ):
        reasons.append("mean AlphaFold pLDDT is below 70")
    applicability = model.get("applicability") or {}
    if len(mutations) > int(applicability.get("observed_maximum_mutations", 0)):
        reasons.append("mutation count exceeds the observed training range")
    heads = {name: _head_prediction(features, head) for name, head in model["heads"].items()}
    global_head = heads["global"]
    ranking_eligible = bool(global_head["ranking_eligible"]) and not reasons
    if reasons:
        for head in heads.values():
            head["status"] = "low_support_prediction"
            head["ranking_eligible"] = False
    return {
        **base,
        "model_id": model["model_id"],
        "status": "rankable_prediction" if ranking_eligible else "low_support_prediction",
        "ranking_eligible": ranking_eligible,
        "fitness_rank_score_0_to_1": global_head["rank_score_0_to_1"],
        "fitness_probability_0_to_1": global_head["calibrated_probability_0_to_1"],
        "endpoint_heads": heads,
        "mutation_count": len(mutations),
        "mapped_mutation_fraction": round(mapped_fraction, 6),
        "structure_kind": structure_context.get("kind"),
        "mean_plddt": structure_context.get("mean_plddt"),
        "applicability_reasons": reasons,
        "validation": model.get("validation", {}),
        "training_scope": model.get("training_scope", {}),
        "claim_limit": base["claim_limit"],
    }


def structure_mutation_metric(
    reference: str,
    candidate: str,
    structure_context: dict[str, Any] | None,
    *,
    model_path: str | None = None,
) -> MetricResult:
    value = formalize_prediction_support(predict_structure_mutation_fitness(
        reference, candidate, structure_context, model_path=model_path
    ))
    return MetricResult(
        metric_id="structure_aware_mutation_fitness",
        label="Structure-aware substitution tolerance",
        value=value,
        unit=None,
        method=(
            "compact gradient-boosted sequence plus residue-microenvironment model trained on "
            "ProteinGym substitutions and AlphaFold parent structures"
        ),
        applicability="mapped canonical substitution variants with a reliable parent structure",
        evidence_level="experimentally trained, held-protein validation; conservative transfer prior",
        citation_keys=("proteingym2023", "s3f2024", "prosst2024"),
        notes=value["claim_limit"],
    )
