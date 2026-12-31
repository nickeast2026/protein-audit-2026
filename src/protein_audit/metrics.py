"""Deterministic physicochemical calculations with explicit assumptions."""

from __future__ import annotations

from collections import Counter

from .constants import (
    ACIDIC_RESIDUES,
    AVERAGE_RESIDUE_MASS,
    BASIC_RESIDUES,
    DIPEPTIDE_INSTABILITY,
    HYDROPHOBIC_RESIDUES,
    KYTE_DOOLITTLE,
    PKA,
    STANDARD_AMINO_ACIDS,
    WATER_AVERAGE_MASS,
)
from .models import MetricResult
from .sequence_disorder import disorder_evidence


def molecular_weight(sequence: str) -> float:
    return sum(AVERAGE_RESIDUE_MASS[residue] for residue in sequence) + WATER_AVERAGE_MASS


def charge_at_ph(sequence: str, ph: float) -> float:
    counts = Counter(sequence)
    positive = 1.0 / (1.0 + 10 ** (ph - PKA["n_term"]))
    positive += counts["K"] / (1.0 + 10 ** (ph - PKA["K"]))
    positive += counts["R"] / (1.0 + 10 ** (ph - PKA["R"]))
    positive += counts["H"] / (1.0 + 10 ** (ph - PKA["H"]))

    negative = 1.0 / (1.0 + 10 ** (PKA["c_term"] - ph))
    negative += counts["D"] / (1.0 + 10 ** (PKA["D"] - ph))
    negative += counts["E"] / (1.0 + 10 ** (PKA["E"] - ph))
    negative += counts["C"] / (1.0 + 10 ** (PKA["C"] - ph))
    negative += counts["Y"] / (1.0 + 10 ** (PKA["Y"] - ph))
    return positive - negative


def theoretical_pi(sequence: str, *, tolerance: float = 1e-4) -> float:
    low, high = 0.0, 14.0
    while high - low > tolerance:
        midpoint = (low + high) / 2.0
        if charge_at_ph(sequence, midpoint) > 0:
            low = midpoint
        else:
            high = midpoint
    return (low + high) / 2.0


def gravy(sequence: str) -> float:
    return sum(KYTE_DOOLITTLE[residue] for residue in sequence) / len(sequence)


def aliphatic_index(sequence: str) -> float:
    counts = Counter(sequence)
    length = len(sequence)
    return 100.0 * (
        counts["A"] / length
        + 2.9 * counts["V"] / length
        + 3.9 * (counts["I"] + counts["L"]) / length
    )


def instability_index(sequence: str) -> float | None:
    """Guruprasad's instability index; above 40 predicts an unstable protein.

    Ten times the mean dipeptide weight over the sequence's consecutive
    dipeptides. The four hundred weights are reference data and were generated
    into `constants` from a published source rather than transcribed; the
    implementation is checked against an independent one in
    `scripts/verify_instability_index.py`.

    A single residue has no dipeptide and no index, which is a stated absence
    rather than a zero.
    """
    if len(sequence) < 2:
        return None
    total = sum(
        DIPEPTIDE_INSTABILITY[(first, second)]
        for first, second in zip(sequence, sequence[1:], strict=False)
    )
    return 10.0 * total / len(sequence)


def extinction_coefficients(sequence: str) -> tuple[int, int]:
    counts = Counter(sequence)
    reduced = 5500 * counts["W"] + 1490 * counts["Y"]
    oxidized = reduced + 125 * (counts["C"] // 2)
    return reduced, oxidized


def calculate_metrics(sequence: str, *, ph: float = 7.0) -> list[MetricResult]:
    counts = Counter(sequence)
    length = len(sequence)
    exact = set(sequence) <= STANDARD_AMINO_ACIDS
    unknown_note = None if exact else "Not calculated because the sequence contains ambiguous residues."
    composition = {residue: counts[residue] / length for residue in sorted(counts)}

    def result(
        metric_id: str,
        label: str,
        value: float | int | str | dict[str, float] | None,
        unit: str | None,
        method: str,
        applicability: str,
        evidence: str,
        citations: tuple[str, ...] = (),
        notes: str | None = None,
    ) -> MetricResult:
        return MetricResult(
            metric_id=metric_id,
            label=label,
            value=value,
            unit=unit,
            method=method,
            applicability=applicability,
            evidence_level=evidence,
            citation_keys=citations,
            notes=notes,
        )

    metrics: list[MetricResult] = [
        result("sequence_length", "Sequence length", length, "residues", "direct count", "all sequences", "exact"),
        result("amino_acid_composition", "Amino-acid composition", composition, "fraction", "direct count / length", "all sequences", "exact"),
        result(
            "intrinsic_disorder",
            "Predicted intrinsic disorder and charge patterning",
            disorder_evidence(sequence) if exact else None,
            None,
            "FoldIndex (Prilusky 2005) with Das-Pappu (2013) charge-patterning axes",
            "unmodified linear chains containing standard amino acids",
            "sequence-based prediction",
            ("prilusky2005", "das2013"),
            unknown_note,
        ),
        result(
            "molecular_weight_average",
            "Average molecular weight",
            round(molecular_weight(sequence), 6) if exact else None,
            "Da",
            "sum of average residue masses plus one water molecule",
            "unmodified linear chains containing standard amino acids",
            "deterministic estimate",
            ("gasteiger2005",),
            unknown_note,
        ),
        result(
            "theoretical_pi",
            "Theoretical isoelectric point",
            round(theoretical_pi(sequence), 4) if exact else None,
            None,
            "Henderson-Hasselbalch bisection using the package pKa table",
            "unmodified chains; solution conditions can shift observed pI",
            "theoretical estimate",
            ("gasteiger2005",),
            unknown_note,
        ),
        result(
            "net_charge",
            f"Estimated net charge at pH {ph:g}",
            round(charge_at_ph(sequence, ph), 4) if exact else None,
            "elementary charges",
            "Henderson-Hasselbalch using the package pKa table",
            "unmodified chains in dilute solution",
            "theoretical estimate",
            ("gasteiger2005",),
            unknown_note,
        ),
        result(
            "gravy",
            "GRAVY hydropathy",
            round(gravy(sequence), 4) if exact else None,
            None,
            "mean Kyte-Doolittle hydropathy",
            "sequence-level comparative descriptor; not a solubility measurement",
            "empirical scale",
            ("kyte_doolittle1982",),
            unknown_note,
        ),
        result(
            "aromaticity_fraction",
            "Aromatic residue fraction",
            round((counts["F"] + counts["W"] + counts["Y"]) / length, 6),
            "fraction",
            "fraction of F/W/Y residues",
            "all sequences",
            "exact count",
        ),
        result(
            "hydrophobic_fraction",
            "Hydrophobic residue fraction",
            round(sum(counts[r] for r in HYDROPHOBIC_RESIDUES) / length, 6),
            "fraction",
            "fraction of A/V/I/L/M/F/W/Y residues",
            "comparative sequence descriptor",
            "defined heuristic",
        ),
        result(
            "basic_fraction",
            "Basic residue fraction",
            round(sum(counts[r] for r in BASIC_RESIDUES) / length, 6),
            "fraction",
            "fraction of K/R/H residues",
            "comparative sequence descriptor",
            "exact count",
        ),
        result(
            "acidic_fraction",
            "Acidic residue fraction",
            round(sum(counts[r] for r in ACIDIC_RESIDUES) / length, 6),
            "fraction",
            "fraction of D/E residues",
            "comparative sequence descriptor",
            "exact count",
        ),
        result(
            "instability_index",
            "Instability index",
            round(instability_index(sequence), 4)
            if exact and len(sequence) >= 2 else None,
            None,
            "Guruprasad dipeptide instability weights, ten times the mean over "
            "consecutive dipeptides",
            "unmodified chains of at least two standard residues; a value above "
            "40 predicts instability in vivo and is a classification, not a "
            "measured half-life",
            "reference weights from Guruprasad, Reddy and Pandit 1990",
            ("guruprasad1990",),
            unknown_note if not exact else (
                None if len(sequence) >= 2
                else "A single residue has no dipeptide and therefore no index."
            ),
        ),
        result(
            "aliphatic_index",
            "Aliphatic index",
            round(aliphatic_index(sequence), 4) if exact else None,
            None,
            "Ikai aliphatic index",
            "comparative sequence descriptor; not a direct thermostability measurement",
            "empirical scale",
            ("ikai1980",),
            unknown_note,
        ),
        result("cysteine_count", "Cysteine count", counts["C"], "residues", "direct count", "all sequences", "exact count"),
    ]

    reduced, oxidized = extinction_coefficients(sequence) if exact else (None, None)
    metrics.extend(
        [
            result(
                "extinction_coefficient_reduced",
                "Molar extinction coefficient (reduced Cys)",
                reduced,
                "M^-1 cm^-1",
                "5500*Trp + 1490*Tyr",
                "A280 estimate for an unfolded/reduced chain",
                "sequence estimate",
                ("gill_vonhippel1989",),
                unknown_note,
            ),
            result(
                "extinction_coefficient_oxidized",
                "Molar extinction coefficient (cystines)",
                oxidized,
                "M^-1 cm^-1",
                "5500*Trp + 1490*Tyr + 125*cystine",
                "A280 estimate assuming maximal intrachain cystine pairing",
                "sequence estimate",
                ("gill_vonhippel1989",),
                unknown_note,
            ),
        ]
    )
    return metrics
