"""Compact sequence+structure+evolution mutation head for bounded shortlists."""

from __future__ import annotations

import gzip
import hashlib
import json
from functools import lru_cache
from importlib.resources import files
from pathlib import Path
from typing import Any

from .evolution import EVOLUTION_FEATURE_COUNT, PROFILE_SCHEMA, evolution_features
from .models import MetricResult
from .mutation_fitness import MUTATION_FEATURE_COUNT, _head_prediction, mutation_label_from_sequences
from .structure_fitness import (
    STRUCTURE_FEATURE_COUNT,
    combined_structure_mutation_features,
)
from .uncertainty import formalize_prediction_support


SCHEMA = "protein-audit-evolution-structure-mutation-fitness/1.0"
DEFAULT_MODEL_NAME = "evolution_structure_mutation_fitness_v1.json.gz"


@lru_cache(maxsize=8)
def _load_model(path: str | None) -> dict[str, Any]:
    payload = (
        Path(path).read_bytes()
        if path
        else files("protein_audit").joinpath("model_data", DEFAULT_MODEL_NAME).read_bytes()
    )
    model = json.loads(gzip.decompress(payload).decode("utf-8"))
    if model.get("schema_version") != SCHEMA:
        raise ValueError("unsupported evolution-aware model schema")
    expected = MUTATION_FEATURE_COUNT + STRUCTURE_FEATURE_COUNT + EVOLUTION_FEATURE_COUNT
    if int(model.get("feature_count", -1)) != expected:
        raise ValueError("evolution-aware model has the wrong feature count")
    return model


@lru_cache(maxsize=32)
def _load_profile(path: str) -> dict[str, Any]:
    source = Path(path)
    payload = source.read_bytes()
    text = gzip.decompress(payload).decode("utf-8") if source.suffix.lower() == ".gz" else payload.decode("utf-8")
    profile = json.loads(text)
    if profile.get("schema_version") != PROFILE_SCHEMA:
        raise ValueError("runtime evolutionary evidence must be one Protein Audit profile, not a corpus")
    return profile


def predict_evolution_structure_fitness(
    reference: str,
    candidate: str,
    structure_context: dict[str, Any] | None,
    *,
    profile_path: str | None,
    model_path: str | None = None,
) -> dict[str, Any]:
    base = {
        "endpoint": "ProteinGym assay-specific fit class with bounded evolutionary and parent-structure evidence",
        "claim_limit": "retrospective mutation-tolerance prior; not activity, affinity, expression yield or a universal success probability",
    }
    if not profile_path:
        return formalize_prediction_support({
            **base, "status": "not_available", "ranking_eligible": False,
            "fitness_rank_score_0_to_1": None,
            "applicability_reasons": ["no evolutionary profile supplied for this representative"],
        })
    if structure_context is None:
        return formalize_prediction_support({
            **base, "status": "not_available", "ranking_eligible": False,
            "fitness_rank_score_0_to_1": None,
            "applicability_reasons": ["no mapped parent structure; use independently gated non-structure evidence"],
        })
    label = mutation_label_from_sequences(reference, candidate)
    if label is None or not label:
        return formalize_prediction_support({
            **base, "status": "out_of_domain", "ranking_eligible": False,
            "fitness_rank_score_0_to_1": None,
            "applicability_reasons": ["requires at least one canonical substitution relative to the representative"],
        })
    try:
        profile = _load_profile(str(Path(profile_path).resolve()))
        model = _load_model(str(Path(model_path).resolve()) if model_path else None)
    except (FileNotFoundError, OSError, ValueError, json.JSONDecodeError) as exc:
        return formalize_prediction_support({
            **base, "status": "unavailable", "ranking_eligible": False,
            "fitness_rank_score_0_to_1": None, "applicability_reasons": [str(exc)],
        })
    start = int(profile.get("full_sequence_start", 1))
    query = str(profile.get("query_reference_sequence") or "")
    if not query or reference[start - 1 : start - 1 + len(query)] != query:
        return formalize_prediction_support({
            **base, "status": "out_of_domain", "ranking_eligible": False,
            "fitness_rank_score_0_to_1": None,
            "applicability_reasons": ["evolutionary profile query does not match the supplied parent"],
        })
    combined = combined_structure_mutation_features(
        reference, candidate, structure_context, mutation_label=label
    )
    evolutionary = evolution_features(profile, label)
    coverage = float(evolutionary[2]) if evolutionary else 0.0
    if not combined or not evolutionary or not evolutionary[0]:
        return formalize_prediction_support({
            **base, "status": "unmapped", "ranking_eligible": False,
            "fitness_rank_score_0_to_1": None,
            "applicability_reasons": ["mutation lacks structure or evolutionary-column coverage"],
        }, coverage=coverage)
    features = combined + evolutionary
    heads = {name: _head_prediction(features, head) for name, head in model["heads"].items()}
    reasons: list[str] = []
    if coverage < float(model.get("applicability", {}).get("minimum_mutation_position_coverage", 1.0)):
        reasons.append("not all substituted positions have evolutionary match-column evidence")
    global_head = heads["global"]
    eligible = bool(global_head["ranking_eligible"]) and not reasons
    value = {
        **base,
        "model_id": model["model_id"],
        "status": "rankable_prediction" if eligible else "low_support_prediction",
        "ranking_eligible": eligible,
        "fitness_rank_score_0_to_1": global_head["rank_score_0_to_1"],
        "fitness_probability_0_to_1": global_head["calibrated_probability_0_to_1"],
        "endpoint_heads": heads,
        "evolutionary_profile_source": profile.get("source", {}),
        "evolutionary_representative_id": (
            (profile.get("source") or {}).get("representative_id")
            or "sha256:" + hashlib.sha256(query.encode("ascii")).hexdigest()
        ),
        "representative_sequence_identity": round(
            sum(left == right for left, right in zip(reference, candidate))
            / max(len(reference), len(candidate), 1),
            6,
        ),
        "representative_sequence_distance": round(
            sum(left != right for left, right in zip(reference, candidate))
            / max(len(reference), len(candidate), 1),
            6,
        ),
        "representative_alignment_coverage": round(
            len(query) / max(len(reference), 1), 6
        ),
        "evolutionary_mutation_position_coverage": coverage,
        "effective_sequence_count": profile.get("effective_sequence_count"),
        "homologue_count": profile.get("sequence_count"),
        "applicability_reasons": reasons,
        "training_scope": model.get("training_scope", {}),
    }
    return formalize_prediction_support(value, coverage=coverage)


def evolution_structure_metric(
    reference: str,
    candidate: str,
    structure_context: dict[str, Any] | None,
    *,
    profile_path: str | None,
    model_path: str | None = None,
) -> MetricResult:
    value = predict_evolution_structure_fitness(
        reference, candidate, structure_context,
        profile_path=profile_path, model_path=model_path,
    )
    return MetricResult(
        metric_id="evolution_aware_mutation_fitness",
        label="Evolution-aware substitution tolerance",
        value=value,
        unit=None,
        method="compact release-gated sequence, residue-microenvironment and weighted-MSA ensemble",
        applicability="bounded shortlist representatives with a matching local profile and mapped parent structure",
        evidence_level="experimentally trained held-component benchmark; evolutionary profile provenance retained",
        citation_keys=("proteingym2023",),
        notes=value["claim_limit"],
    )
