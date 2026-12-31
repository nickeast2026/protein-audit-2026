"""Protein-Sol sequence solubility model, ported from the 2017 GPLv3 release.

SPDX-License-Identifier: GPL-3.0-or-later

The original Perl implementation is Copyright (C) 2017 Jim Warwicker and
Max Hebditch. This Python port preserves the published ten-feature model and
the intermediate rounding performed by the original file-based pipeline.
"""

from __future__ import annotations

from collections import Counter
from math import log2

from .constants import KYTE_DOOLITTLE, STANDARD_AMINO_ACIDS
from .models import MetricResult


LOW_PERCENT_SOLUBILITY = 5.208
TOP_PERCENT_SOLUBILITY = 113.241
POPULATION_PERCENT_SOLUBILITY = 53.347

# name: (low-set mean, top-set mean, absolute z-difference weight)
# Values are from seq_reference_data.txt in the official October 2017 release.
MODEL_FEATURES = {
    "k_minus_r_percent": (-2.651, 1.042, 1.096),
    "length": (437.096, 188.055, 1.523),
    "histidine_percent": (2.923, 2.259, 0.484),
    "leucine_percent": (10.676, 9.202, 0.557),
    "valine_percent": (6.001, 7.112, 0.522),
    "acidic_percent": (11.395, 13.657, 0.876),
    "aromatic_percent": (8.918, 6.447, 0.931),
    "absolute_charge_per_residue": (0.016, 0.047, 1.105),
    "fold_index": (0.150, 0.089, 0.711),
    "sequence_entropy": (4.113, 3.995, 1.382),
}


def _rounded_feature_values(sequence: str) -> dict[str, float]:
    """Reproduce the original pipeline's composition-file rounding."""
    counts = Counter(sequence)
    length = len(sequence)

    def raw_percent(residues: str) -> float:
        return 100.0 * sum(counts[item] for item in residues) / length

    def percent(residues: str) -> float:
        return float(f"{raw_percent(residues):.2f}")

    normalized_hydropathy = sum((KYTE_DOOLITTLE[item] + 4.5) / 9.0 for item in sequence) / length
    signed_charge = (counts["K"] + counts["R"] - counts["D"] - counts["E"]) / length
    fold_index = 2.785 * normalized_hydropathy - abs(signed_charge) - 1.151
    entropy = -sum(
        (count / length) * log2(count / length)
        for count in counts.values()
        if count
    )
    return {
        "k_minus_r_percent": float(f"{raw_percent('K') - raw_percent('R'):.2f}"),
        "length": float(length),
        "histidine_percent": percent("H"),
        "leucine_percent": percent("L"),
        "valine_percent": percent("V"),
        "acidic_percent": percent("DE"),
        "aromatic_percent": percent("FWY"),
        "absolute_charge_per_residue": float(f"{abs(signed_charge):.3f}"),
        "fold_index": float(f"{fold_index:.3f}"),
        "sequence_entropy": float(f"{entropy:.3f}"),
    }


def predict_protein_sol(sequence: str) -> dict[str, object]:
    """Return the official model's fitted and scaled solubility values."""
    invalid = sorted(set(sequence) - STANDARD_AMINO_ACIDS)
    if invalid:
        raise ValueError(
            "Protein-Sol requires the 20 standard amino acids; unsupported: "
            + ", ".join(invalid)
        )
    values = _rounded_feature_values(sequence)
    weighted_sum = 0.0
    weight_sum = 0.0
    contributions: dict[str, dict[str, float]] = {}
    for name, (low, top, weight) in MODEL_FEATURES.items():
        observed = values[name]
        bounded = min(max(observed, min(low, top)), max(low, top))
        feature_prediction = LOW_PERCENT_SOLUBILITY + (
            (TOP_PERCENT_SOLUBILITY - LOW_PERCENT_SOLUBILITY)
            * ((bounded - low) / (top - low))
        )
        weighted_sum += weight * feature_prediction
        weight_sum += weight
        contributions[name] = {
            "observed": observed,
            "bounded": round(bounded, 6),
            "normalized_weight": round(weight / sum(item[2] for item in MODEL_FEATURES.values()), 6),
        }
    fitted = weighted_sum / weight_sum
    scaled = (fitted - LOW_PERCENT_SOLUBILITY) / (
        TOP_PERCENT_SOLUBILITY - LOW_PERCENT_SOLUBILITY
    )
    population_scaled = (POPULATION_PERCENT_SOLUBILITY - LOW_PERCENT_SOLUBILITY) / (
        TOP_PERCENT_SOLUBILITY - LOW_PERCENT_SOLUBILITY
    )
    return {
        "scaled_score_0_to_1": round(scaled, 6),
        "fitted_percent_solubility": round(fitted, 3),
        "population_reference_score": round(population_scaled, 6),
        "relative_to_population": "above" if scaled >= population_scaled else "below",
        "features": contributions,
    }


def protein_sol_metrics(sequence: str) -> list[MetricResult]:
    if set(sequence) - STANDARD_AMINO_ACIDS:
        value: object = None
        notes = "Not calculated because the sequence contains ambiguous or non-standard residues."
        evidence = "not calculated"
    else:
        value = predict_protein_sol(sequence)
        notes = (
            "The population reference is the model's Niwa training-set mean. "
            "The fitted percent can exceed 100 and is not a measured percentage for this construct."
        )
        evidence = "published fitted sequence model; locally reproduced port"
    return [
        MetricResult(
            metric_id="protein_sol_sequence_solubility",
            label="Protein-Sol sequence solubility score",
            value=value,
            unit=None,
            method="October 2017 Protein-Sol ten-feature linear model; native Python GPLv3 port",
            applicability=(
                "comparative sequence-based solubility estimate trained on the Niwa E. coli "
                "cell-free expression dataset; not thermodynamic solubility or host-independent yield"
            ),
            evidence_level=evidence,
            citation_keys=("protein_sol2017", "niwa2009", "protein_sol_source2017"),
            notes=notes,
        )
    ]
