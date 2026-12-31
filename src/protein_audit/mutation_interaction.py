"""Structural interaction context for multi-site variants.

The bundled mutation-fitness and structure-aware heads describe a multi-site
variant by pooling per-mutation features: sums divided by the mutation count,
plus a capped count, a primary-sequence adjacency fraction and a positional
spread term (see ``MUTATION_FEATURE_NAMES``). Every interaction-aware feature in
that vector is defined along the sequence, so two substitutions that share a
side-chain contact shell in three dimensions are indistinguishable from two on
opposite faces of the protein. The consequence is measurable: on a 3,600-variant
sample of one combinatorial library, the mean of the constituent single-mutant
scores reproduced the model's own multi-site output at Spearman 0.88-0.94.

The shipped heads cannot simply be given more features. They are gradient-boosted
trees that index ``MUTATION_FEATURE_COUNT`` positions by integer, and their
``feature_central_98pct_low``/``high`` ranges are zipped against the vector with
``strict=True``; appending columns would break the model rather than improve it,
and no local multi-site training data exists to refit it against.

So this module reports the missing geometry as evidence rather than silently
feeding a fixed-weight model. It answers one question the pooled features cannot:
can these substitutions physically interact?

It does not change any score. An earlier version withheld the rank when positions
contacted; validation/additivity-0.26 then measured how additive the *outcomes*
are and found the model only +0.0039 more additive than the biology, an excess
whose interval spans zero. Withholding on that basis discards a usable rank to
avoid an error the data does not show, so the flag is reported and the decision
is left to the reader.
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Any

_POSITIVE = frozenset("KRH")
_NEGATIVE = frozenset("DE")
_VOLUME = {
    "A": 88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9,
    "G": 60.1, "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7,
    "M": 162.9, "N": 114.1, "P": 112.7, "Q": 143.8, "R": 173.4,
    "S": 89.0, "T": 116.1, "V": 140.0, "W": 227.8, "Y": 193.6,
}

# CA-CA separation below which two side chains are treated as sharing a contact
# shell. This matches the 10 A neighbourhood the structure module already uses
# for ``ca_neighbor_count_10a`` and ``exposure_proxy``, so "contacting" here means
# the same thing it means everywhere else in the package. It is a coordinate
# threshold, not a measured interaction.
CONTACT_DISTANCE_ANGSTROM = 10.0

SINGLE = "single_substitution"
NO_CONTACT = "additive_estimate_no_contact"
CONTACTING = "additive_estimate_contacting"
UNMAPPED = "additive_estimate_unmapped_positions"
NOT_APPLICABLE = "not_a_substitution_variant"


def _charge(residue: str) -> int:
    return int(residue in _POSITIVE) - int(residue in _NEGATIVE)


def _parse(label: str) -> tuple[str, int, str] | None:
    """Split a ``W168F``-style label; returns None for anything else."""
    if len(label) < 3 or not label[0].isalpha() or not label[-1].isalpha():
        return None
    digits = label[1:-1]
    if not digits.isdigit():
        return None
    return label[0], int(digits), label[-1]


def mutation_interaction_context(
    mutation_contexts: list[dict[str, Any]] | None,
    *,
    contact_distance: float = CONTACT_DISTANCE_ANGSTROM,
) -> dict[str, Any]:
    """Describe whether the mutated positions of one variant can interact.

    ``mutation_contexts`` is the list produced by the structure module: each item
    carries ``mutation``, ``reference_position``, ``ca_xyz`` and
    ``exposure_proxy``. Positions the structure could not map are absent, and are
    reported rather than assumed non-contacting.
    """
    contexts = list(mutation_contexts or [])
    parsed: list[tuple[tuple[str, int, str], dict[str, Any]]] = []
    for item in contexts:
        label = _parse(str(item.get("mutation", "")))
        xyz = item.get("ca_xyz")
        if label is None or not xyz:
            continue
        parsed.append((label, item))

    count = len(parsed)
    result: dict[str, Any] = {
        "schema": "protein-audit-mutation-interaction/1.0",
        "mapped_mutation_count": count,
        "contact_distance_angstrom": contact_distance,
        "mapped_pair_count": 0,
        "contacting_pair_count": 0,
        "buried_contacting_pair_count": 0,
        "min_pair_distance_angstrom": None,
        "mean_pair_distance_angstrom": None,
        "contacting_pairs": [],
        "contacting_volume_increase_angstrom3": 0.0,
        "contacting_charge_change": 0,
        "interaction_status": NOT_APPLICABLE,
        "additivity_assumption_violated": False,
        "claim_limit": (
            "coordinate proximity between mutated positions; the heads pool "
            "per-mutation features and model no interaction term"
        ),
    }
    if count == 0:
        return result
    if count == 1:
        result["interaction_status"] = SINGLE
        return result

    distances: list[float] = []
    contacting: list[dict[str, Any]] = []
    volume_increase = 0.0
    charge_change = 0
    buried_pairs = 0
    for (left, left_item), (right, right_item) in combinations(parsed, 2):
        distance = math.dist(
            [float(value) for value in left_item["ca_xyz"]],
            [float(value) for value in right_item["ca_xyz"]],
        )
        distances.append(distance)
        if distance > contact_distance:
            continue
        both_buried = (
            left_item.get("exposure_proxy") == "likely_buried"
            and right_item.get("exposure_proxy") == "likely_buried"
        )
        buried_pairs += int(both_buried)
        pair_volume = (
            _VOLUME.get(left[2], 0.0) - _VOLUME.get(left[0], 0.0)
            + _VOLUME.get(right[2], 0.0) - _VOLUME.get(right[0], 0.0)
        )
        volume_increase += max(pair_volume, 0.0)
        charge_change += (
            _charge(left[2]) - _charge(left[0]) + _charge(right[2]) - _charge(right[0])
        )
        contacting.append({
            "pair": f"{left[0]}{left[1]}{left[2]}+{right[0]}{right[1]}{right[2]}",
            "distance_angstrom": round(distance, 2),
            "both_buried": both_buried,
            "combined_volume_change_angstrom3": round(pair_volume, 1),
        })

    result["mapped_pair_count"] = len(distances)
    result["min_pair_distance_angstrom"] = round(min(distances), 2)
    result["mean_pair_distance_angstrom"] = round(sum(distances) / len(distances), 2)
    result["contacting_pair_count"] = len(contacting)
    result["buried_contacting_pair_count"] = buried_pairs
    result["contacting_pairs"] = sorted(contacting, key=lambda item: item["distance_angstrom"])
    result["contacting_volume_increase_angstrom3"] = round(volume_increase, 1)
    result["contacting_charge_change"] = charge_change
    result["interaction_status"] = CONTACTING if contacting else NO_CONTACT
    result["additivity_assumption_violated"] = bool(contacting)
    return result


def unmapped_interaction_context(mutation_count: int) -> dict[str, Any]:
    """Context for a multi-site variant whose positions have no coordinates.

    Absent geometry is not evidence of independence, so this reports the
    unmapped status rather than defaulting to ``no_contact``.
    """
    result = mutation_interaction_context(None)
    if mutation_count > 1:
        result["interaction_status"] = UNMAPPED
    elif mutation_count == 1:
        result["interaction_status"] = SINGLE
    return result
