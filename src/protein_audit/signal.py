"""Explainable N-terminal signal-peptide-like sequence heuristic."""

from __future__ import annotations

from .constants import KYTE_DOOLITTLE
from .models import Annotation, MetricResult


SMALL_NEUTRAL = frozenset("ACGSTV")


def signal_peptide_evidence(sequence: str) -> tuple[MetricResult, list[Annotation]]:
    n_terminal = sequence[: min(45, len(sequence))]
    candidates: list[int] = []
    best_start = 0
    best_end = 0
    best_hydropathy = -10.0
    window = 8
    skipped_ambiguous_windows = 0
    for start in range(1, max(1, min(25, len(n_terminal) - window + 1))):
        segment = n_terminal[start : start + window]
        if len(segment) < window:
            continue
        if any(residue not in KYTE_DOOLITTLE for residue in segment):
            skipped_ambiguous_windows += 1
            continue
        score = sum(KYTE_DOOLITTLE[residue] for residue in segment) / window
        if score > best_hydropathy:
            best_hydropathy = score
            best_start, best_end = start, start + window

    for cut_after in range(15, min(35, len(sequence) - 1) + 1):
        minus_one = sequence[cut_after - 1]
        minus_three = sequence[cut_after - 3]
        core_to_cut = cut_after - best_end
        if (
            minus_one in SMALL_NEUTRAL
            and minus_three in SMALL_NEUTRAL
            and 2 <= core_to_cut <= 10
        ):
            candidates.append(cut_after)

    positive_n = sum(residue in "KR" for residue in sequence[:8])
    acidic_n = sum(residue in "DE" for residue in sequence[:8])
    hydrophobic_component = max(0.0, min(1.0, (best_hydropathy - 1.0) / 1.2))
    n_region_component = max(0.0, min(1.0, (positive_n - acidic_n + 1) / 3.0))
    cleavage_component = 1.0 if candidates else 0.0
    likeness = round(0.60 * hydrophobic_component + 0.15 * n_region_component + 0.25 * cleavage_component, 4)
    detected = (
        likeness >= 0.55
        and bool(candidates)
        and best_hydropathy >= 1.3
        and acidic_n <= 1
    )
    value = {
        "detected": detected,
        "likeness_0_to_1": likeness,
        "candidate_cleavage_after_positions": candidates,
        "best_hydrophobic_core": {
            "start": best_start + 1 if best_end else None,
            "end": best_end if best_end else None,
            "mean_kyte_doolittle": round(best_hydropathy, 4) if best_end else None,
        },
        "n_region_basic_count": positive_n,
        "n_region_acidic_count": acidic_n,
        "ambiguous_n_terminal_residue_count": sum(
            residue not in KYTE_DOOLITTLE for residue in n_terminal
        ),
        "skipped_ambiguous_hydropathy_windows": skipped_ambiguous_windows,
    }
    metric = MetricResult(
        metric_id="signal_peptide_heuristic",
        label="N-terminal signal-peptide-like evidence",
        value=value,
        unit=None,
        method="N-region charge, 8-residue hydrophobic core and von Heijne (-3,-1) cleavage-site rule",
        applicability="classical N-terminal secretion signals; cannot reliably distinguish signal peptides from signal anchors and is not SignalP",
        evidence_level="defined sequence heuristic",
        citation_keys=("vonheijne1986",),
        notes=(
            "Use a licensed local SignalP model for production-grade signal-peptide classification. "
            "Hydropathy windows containing ambiguous or non-canonical residues are skipped."
        ),
    )
    annotations: list[Annotation] = []
    if detected:
        primary = min(candidates, key=lambda cut: abs(cut - best_end - 3))
        annotations.append(
            Annotation(
                annotation_id="localization.signal_peptide_like",
                category="localization signal",
                label="Signal-peptide-like N-terminal region",
                description=f"N-region/hydrophobic-core evidence with candidate cleavage after residue {primary}; verify with an organism-aware signal-peptide model.",
                start=1,
                end=primary,
                matched_sequence=sequence[:primary],
                confidence="medium",
                evidence_level="defined sequence heuristic",
                citation_keys=("vonheijne1986",),
                details={**value, "primary_candidate_cleavage_after": primary},
            )
        )
    return metric, annotations
