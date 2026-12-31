"""Bounded, auditable evolutionary profiles for mutation campaigns.

This module is deliberately retrieval-agnostic.  It consumes a supplied A2M
alignment (and optional sequence weights) after the cheap library screen has
selected a representative.  Protein Audit therefore does not require a large
homology database at runtime and never implies that missing evolutionary
evidence is negative evidence.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Iterator
from typing import Any, TextIO

from .mutation_fitness import parse_proteingym_mutations


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {residue: index for index, residue in enumerate(AMINO_ACIDS)}
PROFILE_SCHEMA = "protein-audit-evolution-profile/1.0"
FEATURE_NAMES = (
    "applicable",
    "mutation_count_log1p",
    "position_coverage",
    "mean_log_odds_alt_vs_wt",
    "sum_log_odds_alt_vs_wt",
    "minimum_log_odds_alt_vs_wt",
    "maximum_log_odds_alt_vs_wt",
    "mean_wildtype_probability",
    "minimum_wildtype_probability",
    "mean_alternate_probability",
    "alternate_observed_fraction",
    "mean_normalized_entropy",
    "mean_gap_fraction",
    "log1p_effective_sequences",
    "log1p_homologue_count",
    "profile_sequence_coverage",
    "log_odds_spread",
    "full_combination_covered",
)
EVOLUTION_FEATURE_COUNT = len(FEATURE_NAMES)


def iter_a2m_sequences(handle: TextIO) -> Iterator[str]:
    """Yield A2M sequences without materialising an alignment in memory."""

    parts: list[str] = []
    for raw in handle:
        line = raw.strip()
        if not line:
            continue
        if line.startswith(">"):
            if parts:
                yield "".join(parts)
                parts.clear()
            continue
        parts.append(line)
    if parts:
        yield "".join(parts)


def _match_columns(sequence: str) -> str:
    """Remove A2M insertions while retaining aligned match columns."""

    return "".join(
        residue.upper()
        for residue in sequence
        if residue != "." and not residue.islower()
    )


def _query_position_map(sequence: str, full_sequence_start: int) -> tuple[dict[int, int], str, int]:
    """Map A2M match columns to query positions while retaining query insertions."""

    match_column = 0
    full_position = int(full_sequence_start)
    mapping: dict[int, int] = {}
    query: list[str] = []
    for residue in sequence:
        if residue == ".":
            continue
        if residue.islower():
            upper = residue.upper()
            if upper in AA_INDEX:
                query.append(upper)
                full_position += 1
            continue
        if residue == "-":
            match_column += 1
            continue
        upper = residue.upper()
        if upper in AA_INDEX:
            mapping[match_column] = full_position
            query.append(upper)
            full_position += 1
        match_column += 1
    return mapping, "".join(query), full_position - 1


def build_weighted_profile(
    sequences: Iterable[str],
    *,
    weights: Iterable[float] | None = None,
    full_sequence_start: int = 1,
    pseudocount: float = 0.5,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build compact per-position statistics from a streamed A2M alignment."""

    iterator = iter(sequences)
    try:
        first_raw = next(iterator)
    except StopIteration as exc:
        raise ValueError("the evolutionary alignment is empty") from exc
    first = _match_columns(first_raw)
    if not first:
        raise ValueError("the evolutionary alignment has no match columns")
    weight_values = iter(weights) if weights is not None else None
    first_weight = float(next(weight_values, 1.0)) if weight_values is not None else 1.0
    counts = [[0.0] * len(AMINO_ACIDS) for _ in first]
    gaps = [0.0] * len(first)
    totals = [0.0] * len(first)
    sequence_count = 0
    effective_sequences = 0.0

    def add(raw: str, weight: float) -> None:
        nonlocal sequence_count, effective_sequences
        aligned = _match_columns(raw)
        if len(aligned) != len(first) or weight < 0.0 or not math.isfinite(weight):
            return
        sequence_count += 1
        effective_sequences += weight
        for index, residue in enumerate(aligned):
            totals[index] += weight
            aa_index = AA_INDEX.get(residue)
            if aa_index is None:
                gaps[index] += weight
            else:
                counts[index][aa_index] += weight

    add(first_raw, first_weight)
    for raw in iterator:
        weight = float(next(weight_values, 1.0)) if weight_values is not None else 1.0
        add(raw, weight)

    position_map, query_reference, full_sequence_end = _query_position_map(
        first_raw, full_sequence_start
    )
    positions: dict[str, Any] = {}
    mapped = 0
    for index, target_residue in enumerate(first):
        full_position = position_map.get(index)
        if target_residue not in AA_INDEX or full_position is None:
            continue
        total = totals[index]
        canonical = sum(counts[index])
        denominator = canonical + pseudocount
        probabilities = [
            (value + pseudocount / len(AMINO_ACIDS)) / denominator
            for value in counts[index]
        ]
        entropy = -sum(value * math.log(value) for value in probabilities if value > 0.0)
        positions[str(full_position)] = {
            "reference": target_residue,
            "probabilities": [round(value, 8) for value in probabilities],
            "entropy": round(entropy / math.log(len(AMINO_ACIDS)), 8),
            "gap_fraction": round(gaps[index] / total, 8) if total else 1.0,
            "weighted_canonical_count": round(canonical, 6),
        }
        mapped += 1
    return {
        "schema_version": PROFILE_SCHEMA,
        "amino_acid_order": AMINO_ACIDS,
        "full_sequence_start": int(full_sequence_start),
        "full_sequence_end": full_sequence_end,
        "query_reference_sequence": query_reference,
        "target_match_columns": len(first),
        "mapped_positions": mapped,
        "sequence_count": sequence_count,
        "effective_sequence_count": round(effective_sequences, 6),
        "sequence_coverage": round(mapped / max(len(query_reference), 1), 8),
        "pseudocount": pseudocount,
        "source": dict(source or {}),
        "positions": positions,
    }


def evolution_features(profile: dict[str, Any], mutation_label: str) -> list[float]:
    """Return raw, named evolutionary features; zeros mean not applicable."""

    mutations = parse_proteingym_mutations(mutation_label)
    if not mutations:
        return [0.0] * EVOLUTION_FEATURE_COUNT
    amino_acids = str(profile.get("amino_acid_order", AMINO_ACIDS))
    lookup = {residue: index for index, residue in enumerate(amino_acids)}
    positions = profile.get("positions", {})
    rows: list[dict[str, float]] = []
    for position, wildtype, alternate in mutations:
        item = positions.get(str(position))
        if not isinstance(item, dict) or item.get("reference") != wildtype:
            continue
        probabilities = item.get("probabilities")
        if not isinstance(probabilities, list):
            continue
        left_index = lookup.get(wildtype)
        right_index = lookup.get(alternate)
        if left_index is None or right_index is None:
            continue
        try:
            left = max(float(probabilities[left_index]), 1e-12)
            right = max(float(probabilities[right_index]), 1e-12)
        except (IndexError, TypeError, ValueError):
            continue
        rows.append({
            "log_odds": math.log(right / left),
            "wildtype": left,
            "alternate": right,
            "observed": float(right > float(profile.get("pseudocount", 0.5)) / max(float(item.get("weighted_canonical_count", 0.0)) + float(profile.get("pseudocount", 0.5)), 1e-12) / len(AMINO_ACIDS)),
            "entropy": float(item.get("entropy", 1.0)),
            "gap": float(item.get("gap_fraction", 1.0)),
        })
    if not rows:
        return [0.0] * EVOLUTION_FEATURE_COUNT
    log_odds = [row["log_odds"] for row in rows]
    mean_log_odds = sum(log_odds) / len(log_odds)
    spread = (
        math.sqrt(sum((value - mean_log_odds) ** 2 for value in log_odds) / len(log_odds))
        if len(log_odds) > 1 else 0.0
    )
    return [
        1.0,
        math.log1p(len(mutations)),
        len(rows) / len(mutations),
        mean_log_odds,
        sum(log_odds),
        min(log_odds),
        max(log_odds),
        sum(row["wildtype"] for row in rows) / len(rows),
        min(row["wildtype"] for row in rows),
        sum(row["alternate"] for row in rows) / len(rows),
        sum(row["observed"] for row in rows) / len(rows),
        sum(row["entropy"] for row in rows) / len(rows),
        sum(row["gap"] for row in rows) / len(rows),
        math.log1p(float(profile.get("effective_sequence_count", 0.0))),
        math.log1p(float(profile.get("sequence_count", 0.0))),
        float(profile.get("sequence_coverage", 0.0)),
        spread,
        float(len(rows) == len(mutations)),
    ]


def explain_evolution(profile: dict[str, Any], mutation_label: str) -> dict[str, Any]:
    """Return applicability and auditable raw evolutionary evidence."""

    features = evolution_features(profile, mutation_label)
    coverage = features[2] if features[0] else 0.0
    effective = float(profile.get("effective_sequence_count", 0.0))
    if not features[0]:
        status = "unavailable"
    elif coverage < 1.0 or effective < 2.0:
        status = "weak_support"
    elif effective < 16.0:
        status = "moderate_support"
    else:
        status = "well_supported"
    return {
        "applicable": bool(features[0]),
        "support": status,
        "mutation_position_coverage": coverage,
        "homologue_count": int(profile.get("sequence_count", 0)),
        "effective_sequence_count": effective,
        "features": dict(zip(FEATURE_NAMES, features, strict=True)),
        "source": profile.get("source", {}),
    }
