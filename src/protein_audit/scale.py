"""Length-aware routing that keeps every valid protein in the audit."""

from __future__ import annotations

from .models import MetricResult


def sequence_scale_metric(sequence: str) -> MetricResult:
    """Describe how a sequence is routed without claiming a validated fold."""
    length = len(sequence)
    if length < 40:
        scale_class = "peptide_or_very_small_protein"
        strategy = "whole_sequence_peptide_triage"
        interpretation = "Whole-sequence composition and liability analysis; protein-fold claims require separate evidence."
    elif length <= 100:
        scale_class = "miniprotein_sized"
        strategy = "whole_sequence_miniprotein_triage"
        interpretation = "Whole-sequence analysis; only predictors whose own applicability includes this length are used."
    elif length <= 400:
        scale_class = "single_domain_sized"
        strategy = "whole_sequence_plus_domain_evidence"
        interpretation = "Whole-sequence developability evidence is combined with any supplied or discovered domains."
    elif length <= 1500:
        scale_class = "multi_domain_sized"
        strategy = "construct_and_domain_routing"
        interpretation = "Whole-construct metrics are retained, while function and mutation claims should be interpreted per component."
    else:
        scale_class = "very_large_protein"
        strategy = "bounded_whole_sequence_plus_component_routing"
        interpretation = "Linear-time whole-sequence checks remain available; quadratic alignments are bounded and may abstain."
    return MetricResult(
        metric_id="sequence_scale_routing",
        label="Sequence-size analysis route",
        value={
            "status": "routed",
            "sequence_length": length,
            "scale_class": scale_class,
            "analysis_strategy": strategy,
            "whole_sequence_audit_available": True,
            "predictor_applicability_is_independent": True,
            "interpretation": interpretation,
        },
        unit=None,
        method="deterministic length-aware analysis routing",
        applicability="all non-empty validated amino-acid sequences",
        evidence_level="engineering applicability control; not a biological prediction",
        notes="Routing prevents an out-of-domain specialist predictor from excluding the protein from the wider audit.",
    )
