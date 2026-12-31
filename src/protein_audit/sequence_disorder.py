"""Disorder and charge patterning from sequence, with no new dependency.

Disorder predicts expression failure and this package could not see it. The
obvious route was `metapredict`, which cannot be installed on Windows at all -
its sdist carries a test file whose name contains pipe characters, and there is
no wheel, so pip fails while unpacking. `aggrescan3d` fails to build. DeepTMHMM
runs as a cloud call and breaks the offline guarantee outright.

So this follows the precedent already set by the vendored Protein-Sol port:
implement the published algorithm rather than depend on a package. Everything
here is computed from primitives the package already has - the Kyte-Doolittle
scale and the residue composition - so it adds no dependency, works on every
platform, and is deterministic by construction.

**What is implemented, and why these.**

``fold_index``
    Prilusky et al. 2005. A sequence is predicted disordered when its mean
    hydrophobicity is too low to overcome its net charge. Three constants and
    two quantities this package already computes, which is why it can be
    implemented exactly rather than approximately.
``fraction_of_charged_residues`` and ``net_charge_per_residue``
    The two axes of the Das-Pappu diagram, which classifies a disordered
    sequence by the conformations it can adopt. Both are composition counts.
``das_pappu_region``
    The region boundaries as published, reported by name rather than number so
    a reader does not have to hold a legend.

**What is deliberately not implemented.** The instability index (Guruprasad
1990) and the published aggregation scales (TANGO, AGGRESCAN, Zyggregator) all
depend on lookup tables - 400 dipeptide weights in the first case - that would
have to be reproduced exactly. Reciting a 400-entry table from memory produces a
number that looks right, cannot be checked by eye and is silently wrong, which is
worse than not having it. They stay unimplemented until the tables can be taken
from a citable source rather than recalled.

Every function here is a whole-sequence property. None of it is a probability of
anything, and none of it has been shown to improve this package's ranking; see
the claim limits carried in the returned payload.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from .constants import KYTE_DOOLITTLE, STANDARD_AMINO_ACIDS


# Prilusky et al. 2005, Bioinformatics 21(16):3435-3438. FoldIndex is
# 2.785<H> - |<R>| - 1.151, where <H> is mean Kyte-Doolittle hydrophobicity
# scaled to [0, 1] and <R> is mean net charge. Negative predicts disorder.
FOLD_INDEX_HYDROPHOBICITY_WEIGHT = 2.785
FOLD_INDEX_OFFSET = 1.151
# Kyte-Doolittle runs from -4.5 (arginine) to +4.5 (isoleucine).
KD_MINIMUM, KD_RANGE = -4.5, 9.0
DEFAULT_WINDOW = 51
POSITIVE = frozenset("KR")
NEGATIVE = frozenset("DE")
# Das & Pappu 2013, PNAS 110(33):13392-13397. Boundaries on the fraction of
# charged residues and the absolute net charge per residue.
WEAK_FCR = 0.25
STRONG_FCR = 0.35
POLYELECTROLYTE_NCPR = 0.35


def _clean(sequence: str) -> str:
    return "".join(r for r in str(sequence).upper() if r in STANDARD_AMINO_ACIDS)


def scaled_hydrophobicity(sequence: str) -> float:
    """Mean Kyte-Doolittle hydrophobicity on [0, 1], as FoldIndex defines it."""

    residues = _clean(sequence)
    if not residues:
        return 0.0
    raw = sum(KYTE_DOOLITTLE[r] for r in residues) / len(residues)
    return (raw - KD_MINIMUM) / KD_RANGE


def net_charge_per_residue(sequence: str) -> float:
    """Signed mean charge from composition, counting K/R as +1 and D/E as -1.

    Composition rather than a pH titration, because that is what both FoldIndex
    and the Das-Pappu diagram are defined on. `metrics.charge_at_ph` remains the
    right function for an actual charge at an actual pH.
    """

    residues = _clean(sequence)
    if not residues:
        return 0.0
    counts = Counter(residues)
    positive = sum(counts[r] for r in POSITIVE)
    negative = sum(counts[r] for r in NEGATIVE)
    return (positive - negative) / len(residues)


def fraction_of_charged_residues(sequence: str) -> float:
    residues = _clean(sequence)
    if not residues:
        return 0.0
    counts = Counter(residues)
    charged = sum(counts[r] for r in POSITIVE | NEGATIVE)
    return charged / len(residues)


def fold_index(sequence: str) -> float:
    """Prilusky's FoldIndex. Negative predicts intrinsic disorder."""

    residues = _clean(sequence)
    if not residues:
        return 0.0
    return (
        FOLD_INDEX_HYDROPHOBICITY_WEIGHT * scaled_hydrophobicity(residues)
        - abs(net_charge_per_residue(residues))
        - FOLD_INDEX_OFFSET
    )


def fold_index_profile(
    sequence: str, *, window: int = DEFAULT_WINDOW
) -> list[float]:
    """FoldIndex in a sliding window, so a disordered region can be located.

    A whole-sequence value averages a disordered tail into an ordered domain and
    reports neither. Windows shorter than the sequence are what make the measure
    useful on a multi-domain protein.
    """

    residues = _clean(sequence)
    if not residues:
        return []
    if window <= 0:
        raise ValueError("window must be positive")
    if len(residues) <= window:
        return [fold_index(residues)]
    return [
        fold_index(residues[start:start + window])
        for start in range(len(residues) - window + 1)
    ]


def das_pappu_region(sequence: str) -> dict[str, Any]:
    """Which Das-Pappu region a sequence falls in, named rather than numbered."""

    fcr = fraction_of_charged_residues(sequence)
    ncpr = net_charge_per_residue(sequence)
    if fcr < WEAK_FCR:
        region, label = 1, "weak polyampholyte; globule or tadpole"
    elif fcr <= STRONG_FCR:
        region, label = 2, "boundary; context dependent"
    elif abs(ncpr) <= POLYELECTROLYTE_NCPR:
        region, label = 3, "strong polyampholyte; coil, hairpin or chimera"
    elif ncpr > 0:
        region, label = 4, "strong positive polyelectrolyte; swollen coil"
    else:
        region, label = 5, "strong negative polyelectrolyte; swollen coil"
    return {"region": region, "description": label}


def disorder_evidence(
    sequence: str, *, window: int = DEFAULT_WINDOW
) -> dict[str, Any]:
    """Whole-sequence disorder and charge-patterning evidence.

    Reported as evidence. None of it is a probability, and none of it has been
    shown to improve this package's ranking.
    """

    residues = _clean(sequence)
    if not residues:
        return {
            "status": "out_of_domain",
            "reason": "no canonical residues",
        }
    profile = fold_index_profile(residues, window=window)
    disordered = [value for value in profile if value < 0.0]
    region = das_pappu_region(residues)
    return {
        "status": "assessed",
        "residues": len(residues),
        "fold_index": round(fold_index(residues), 6),
        "predicted_disordered": fold_index(residues) < 0.0,
        "window": window,
        "windows_scored": len(profile),
        "disordered_window_fraction": round(len(disordered) / len(profile), 6),
        "minimum_window_fold_index": round(min(profile), 6),
        "maximum_window_fold_index": round(max(profile), 6),
        "fraction_of_charged_residues": round(
            fraction_of_charged_residues(residues), 6
        ),
        "net_charge_per_residue": round(net_charge_per_residue(residues), 6),
        "das_pappu_region": region["region"],
        "das_pappu_description": region["description"],
        "method": (
            "FoldIndex (Prilusky et al. 2005) on the Kyte-Doolittle scale, with "
            "Das-Pappu (2013) charge-patterning axes from composition"
        ),
        "claim_limit": (
            "a prediction of intrinsic disorder from sequence composition, not a "
            "measurement, not a probability of expression failure, and not shown "
            "to improve this package's ranking"
        ),
    }
