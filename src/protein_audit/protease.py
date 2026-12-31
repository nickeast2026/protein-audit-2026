"""Transparent sequence-rule maps for common laboratory proteases."""

from __future__ import annotations

import statistics
from typing import Callable

from .models import MetricResult


def _context(sequence: str, cut_after: int, radius: int = 4) -> str:
    left = max(0, cut_after - radius)
    right = min(len(sequence), cut_after + radius)
    return sequence[left:cut_after] + "|" + sequence[cut_after:right]


def _cuts_after(sequence: str, residues: set[str], blocked_next: set[str] | None = None) -> list[int]:
    blocked_next = blocked_next or set()
    return [
        index + 1
        for index, residue in enumerate(sequence[:-1])
        if residue in residues and sequence[index + 1] not in blocked_next
    ]


def _trypsin_cuts(sequence: str) -> list[int]:
    cuts: list[int] = []
    for index, residue in enumerate(sequence[:-1]):
        if residue not in "KR" or sequence[index + 1] == "P":
            continue
        p2 = sequence[index - 1] if index else ""
        p1_prime = sequence[index + 1]
        blocked = (
            residue == "K" and p1_prime == "D" and p2 in "CD"
        ) or (
            residue == "K" and p2 == "C" and p1_prime in "HY"
        ) or (
            residue == "R" and p2 == "C" and p1_prime == "K"
        ) or (
            residue == "R" and p2 == "R" and p1_prime in "HR"
        )
        if not blocked:
            cuts.append(index + 1)
    return cuts


def _asp_n_cuts(sequence: str) -> list[int]:
    return [index for index, residue in enumerate(sequence) if residue == "D" and index > 0]


PROTEASE_RULES: dict[str, tuple[str, Callable[[str], list[int]]]] = {
    "trypsin": ("C-terminal to K/R, not before P, with documented local exceptions", _trypsin_cuts),
    "chymotrypsin_high": ("C-terminal to F/Y/W, not before P", lambda seq: _cuts_after(seq, set("FYW"), {"P"})),
    "lys_c": ("C-terminal to K", lambda seq: _cuts_after(seq, {"K"})),
    "arg_c": ("C-terminal to R", lambda seq: _cuts_after(seq, {"R"})),
    "glu_c_e_only": ("C-terminal to E (E-specific rule)", lambda seq: _cuts_after(seq, {"E"})),
    "asp_n": ("N-terminal to D", _asp_n_cuts),
}


def _fragment_lengths(sequence_length: int, cuts: list[int]) -> list[int]:
    boundaries = [0, *sorted(set(cuts)), sequence_length]
    return [right - left for left, right in zip(boundaries, boundaries[1:]) if right > left]


def protease_profile(sequence: str) -> dict[str, dict[str, object]]:
    profile: dict[str, dict[str, object]] = {}
    for enzyme, (rule, finder) in PROTEASE_RULES.items():
        cuts = sorted(set(finder(sequence)))
        fragments = _fragment_lengths(len(sequence), cuts)
        profile[enzyme] = {
            "rule": rule,
            "cut_count": len(cuts),
            "cut_after_positions": cuts,
            "contexts": [_context(sequence, cut) for cut in cuts],
            "site_density_per_100_residues": round(100.0 * len(cuts) / len(sequence), 4),
            "median_complete_digest_fragment_length": statistics.median(fragments),
            "smallest_complete_digest_fragment_length": min(fragments),
        }
    return profile


def protease_metrics(sequence: str) -> list[MetricResult]:
    return [
        MetricResult(
            metric_id="protease_susceptibility_map",
            label="Theoretical protease cleavage map",
            value=protease_profile(sequence),
            unit=None,
            method="deterministic sequence rules for six common laboratory proteases",
            applicability="potential cleavage of accessible, unmodified sites; enzyme, buffer, folding and accessibility strongly affect observed digestion",
            evidence_level="sequence-rule estimate",
            citation_keys=("peptidecutter_rules",),
            notes="Site density is not an in vivo half-life or degradation probability.",
        )
    ]
