"""Interpretable sequence-liability and sequence-quality rules.

These are intentionally findings, not predictions of physical degradation. A
motif's actual risk depends on solvent exposure, formulation, pH, temperature,
expression system, and the protein's conformational ensemble.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from .constants import AMBIGUOUS_AMINO_ACIDS, HYDROPHOBIC_RESIDUES
from .models import AuditConfig, Finding


def _finding(
    rule_id: str,
    category: str,
    severity: str,
    title: str,
    description: str,
    *,
    start: int | None = None,
    end: int | None = None,
    matched: str | None = None,
    citations: tuple[str, ...] = (),
    evidence: str = "sequence motif",
) -> Finding:
    return Finding(
        rule_id=rule_id,
        category=category,
        severity=severity,
        title=title,
        description=description,
        start=start,
        end=end,
        matched_sequence=matched,
        evidence_level=evidence,
        citation_keys=citations,
    )


def _regex_findings(
    sequence: str,
    pattern: str,
    *,
    rule_id: str,
    category: str,
    severity: str,
    title: str,
    description: str,
    citations: tuple[str, ...] = (),
) -> list[Finding]:
    return [
        _finding(
            rule_id,
            category,
            severity,
            title,
            description,
            start=match.start() + 1,
            end=match.end(),
            matched=match.group(0),
            citations=citations,
        )
        for match in re.finditer(pattern, sequence)
    ]


def _shannon_entropy(window: str) -> float:
    counts = Counter(window)
    return -sum((count / len(window)) * math.log2(count / len(window)) for count in counts.values())


def _merged_flagged_windows(
    sequence: str,
    window_size: int,
    predicate,
) -> list[tuple[int, int]]:
    windows = [
        (start, start + window_size)
        for start in range(0, len(sequence) - window_size + 1)
        if predicate(sequence[start : start + window_size])
    ]
    if not windows:
        return []
    merged: list[list[int]] = [[windows[0][0], windows[0][1]]]
    for start, end in windows[1:]:
        if start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged]


def _overlap_fraction(start: int, end: int, regions: list[tuple[int, int]]) -> float:
    overlap = sum(max(0, min(end, right) - max(start, left)) for left, right in regions)
    return overlap / max(1, end - start)


def scan_liabilities(
    sequence: str,
    config: AuditConfig,
    *,
    masked_low_complexity: list[tuple[int, int]] | None = None,
) -> list[Finding]:
    masked_low_complexity = masked_low_complexity or []
    findings: list[Finding] = []
    findings += _regex_findings(
        sequence,
        r"NG",
        rule_id="chemical.deamidation.ng",
        category="chemical_liability",
        severity="medium",
        title="Asn-Gly deamidation motif",
        description="NG can be deamidation-prone; confirm structural exposure and formulation context.",
        citations=("bak2015",),
    )
    findings += _regex_findings(
        sequence,
        r"N[ST]",
        rule_id="chemical.deamidation.ns_nt",
        category="chemical_liability",
        severity="low",
        title="Asn deamidation context",
        description="NS/NT can be deamidation-prone, but sequence alone is not sufficient to assign reaction risk.",
        citations=("bak2015",),
    )
    findings += _regex_findings(
        sequence,
        r"DG",
        rule_id="chemical.isomerization.dg",
        category="chemical_liability",
        severity="medium",
        title="Asp-Gly isomerization motif",
        description="DG can favor Asp isomerization/succinimide chemistry in susceptible contexts.",
        citations=("bak2015",),
    )
    findings += _regex_findings(
        sequence,
        r"D[ST]",
        rule_id="chemical.isomerization.ds_dt",
        category="chemical_liability",
        severity="low",
        title="Asp isomerization context",
        description="DS/DT is a sequence-level Asp isomerization flag requiring structural and formulation review.",
        citations=("bak2015",),
    )
    findings += _regex_findings(
        sequence,
        r"N[^P][ST]",
        rule_id="ptm.n_linked_glycosylation",
        category="post_translational_modification",
        severity="medium",
        title="N-linked glycosylation sequon",
        description="N-X-S/T (X != Pro) may be glycosylated in compatible secretory expression systems.",
        citations=("netNGlyc_motif",),
    )
    findings += _regex_findings(
        sequence,
        r"DP",
        rule_id="chemical.asp_pro_cleavage",
        category="chemical_liability",
        severity="low",
        title="Asp-Pro cleavage context",
        description="Asp-Pro peptide bonds can be acid-labile; relevance depends on process and formulation conditions.",
        citations=("bak2015",),
    )

    for index, residue in enumerate(sequence, start=1):
        if residue in "MW":
            findings.append(
                _finding(
                    f"chemical.oxidation.{residue.lower()}",
                    "chemical_liability",
                    "low",
                    f"Potential {residue} oxidation site",
                    "Met and Trp can be oxidation-sensitive; sequence-only presence is a review flag, not a rate prediction.",
                    start=index,
                    end=index,
                    matched=residue,
                    citations=("bak2015",),
                )
            )

    cysteine_count = sequence.count("C")
    if cysteine_count % 2:
        findings.append(
            _finding(
                "structure.odd_cysteine_count",
                "folding_risk",
                "medium",
                "Odd cysteine count",
                "An odd number of cysteines guarantees at least one cysteine cannot participate in an intrachain disulfide pair; intended intermolecular disulfides may be valid.",
                citations=("bak2015",),
                evidence="exact count with context-dependent interpretation",
            )
        )

    if sequence[0] in "QE":
        findings.append(
            _finding(
                "chemical.n_terminal_pyroglutamate",
                "chemical_liability",
                "low",
                "N-terminal pyroglutamate context",
                "N-terminal Gln, and less readily Glu, can cyclize; signal-peptide processing and construct boundaries matter.",
                start=1,
                end=1,
                matched=sequence[0],
                citations=("bak2015",),
            )
        )

    homopolymer_pattern = re.compile(rf"(.)\1{{{config.homopolymer_min_run - 1},}}")
    for match in homopolymer_pattern.finditer(sequence):
        if _overlap_fraction(match.start(), match.end(), masked_low_complexity) >= 0.8:
            continue
        findings.append(
            _finding(
                "sequence.homopolymer",
                "sequence_quality",
                "low",
                "Long homopolymer run",
                "Long single-residue runs can indicate low complexity or create synthesis/expression issues.",
                start=match.start() + 1,
                end=match.end(),
                matched=match.group(0),
                evidence="defined heuristic",
            )
        )

    findings += _regex_findings(
        sequence,
        r"[KR]{4,}",
        rule_id="sequence.polybasic_run",
        category="sequence_quality",
        severity="low",
        title="Polybasic run",
        description="A run of four or more Lys/Arg residues can affect processing, localization, and nonspecific interactions.",
    )

    hydrophobic_regions = _merged_flagged_windows(
        sequence,
        config.hydrophobic_window,
        lambda window: sum(residue in HYDROPHOBIC_RESIDUES for residue in window)
        >= config.hydrophobic_min_count,
    )
    for start, end in hydrophobic_regions:
        findings.append(
            _finding(
                "sequence.hydrophobic_region",
                "aggregation_or_membrane_context",
                "medium",
                "Hydrophobic sequence region",
                f"At least {config.hydrophobic_min_count} of {config.hydrophobic_window} residues are hydrophobic in one or more overlapping windows. This may be valid for membrane proteins or buried cores.",
                start=start + 1,
                end=end,
                matched=sequence[start:end],
                evidence="defined sliding-window heuristic",
            )
        )

    low_complexity_regions = _merged_flagged_windows(
        sequence,
        config.low_complexity_window,
        lambda window: _shannon_entropy(window) < config.low_complexity_entropy,
    )
    for start, end in low_complexity_regions:
        if _overlap_fraction(start, end, masked_low_complexity) >= 0.5:
            continue
        findings.append(
            _finding(
                "sequence.low_complexity",
                "sequence_quality",
                "low",
                "Low-complexity region",
                f"Shannon entropy is below {config.low_complexity_entropy:g} bits in a {config.low_complexity_window}-residue window.",
                start=start + 1,
                end=end,
                matched=sequence[start:end],
                evidence="defined sliding-window heuristic",
            )
        )

    for index, residue in enumerate(sequence, start=1):
        if residue in AMBIGUOUS_AMINO_ACIDS:
            findings.append(
                _finding(
                    "input.ambiguous_residue",
                    "input_quality",
                    "medium",
                    "Ambiguous or non-canonical residue",
                    "Exact mass, charge, pI, and hydropathy calculations are withheld for sequences containing B/J/O/U/X/Z.",
                    start=index,
                    end=index,
                    matched=residue,
                    evidence="exact input check",
                )
            )

    severity_order = {"high": 0, "medium": 1, "low": 2, "info": 3}
    return sorted(
        findings,
        key=lambda item: (severity_order[item.severity], item.start or 0, item.rule_id),
    )
