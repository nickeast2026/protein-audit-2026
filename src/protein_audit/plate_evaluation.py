"""Outcome-blind helpers for retrospective purchase-plate evaluation.

The selector in this module deliberately accepts ranks and sequence-derived
grouping information, but never assay outcomes.  Benchmark scripts can therefore
fix a plate first and join experimental labels only after selection.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence


@dataclass(frozen=True)
class PortfolioSelection:
    """A selected candidate index and its auditable plate role."""

    index: int
    role: str


def mutation_jaccard(left: frozenset, right: frozenset) -> float:
    """Return Jaccard similarity between two mutation-token sets."""

    union = left | right
    return len(left & right) / len(union) if union else 1.0


def select_ranked_portfolio(
    ranked_indices: Iterable[int],
    *,
    plate_size: int,
    exploitation_slots: int,
    family_slots: int,
    coverage_slots: int,
    family_ids: Sequence[str],
    coverage_strata: Sequence[str],
    similarity: Callable[[int, int], float],
    diversity_threshold: float | None,
    family_cap: int | None = None,
    eligible: Sequence[bool] | None = None,
    coverage_ranked_indices: Iterable[int] | None = None,
) -> list[PortfolioSelection]:
    """Build an exploitation/family/coverage plate without access to outcomes.

    Unfillable reserved slots are recovered by the final ranked-backfill stage.
    A candidate passes diversity when its similarity to every selected member is
    strictly below ``diversity_threshold``, matching the production selector.
    """

    if plate_size < 1:
        raise ValueError("plate_size must be positive")
    if min(exploitation_slots, family_slots, coverage_slots) < 0:
        raise ValueError("slot counts cannot be negative")
    if exploitation_slots + family_slots + coverage_slots > plate_size:
        raise ValueError("reserved slots exceed plate capacity")
    if family_cap is not None and family_cap < 1:
        raise ValueError("family_cap must be positive")
    if diversity_threshold is not None and not 0.0 <= diversity_threshold <= 1.0:
        raise ValueError("diversity_threshold must be between zero and one")
    if len(family_ids) != len(coverage_strata):
        raise ValueError("family and coverage arrays must have equal length")
    if eligible is not None and len(eligible) != len(family_ids):
        raise ValueError("eligibility array has the wrong length")

    order = list(ranked_indices)
    coverage_order = list(coverage_ranked_indices) if coverage_ranked_indices is not None else order
    if len(set(order)) != len(order):
        raise ValueError("ranked_indices contains duplicates")
    if len(set(coverage_order)) != len(coverage_order):
        raise ValueError("coverage_ranked_indices contains duplicates")
    if any(index < 0 or index >= len(family_ids) for index in order):
        raise ValueError("ranked index is outside the candidate arrays")
    if any(index < 0 or index >= len(family_ids) for index in coverage_order):
        raise ValueError("coverage-ranked index is outside the candidate arrays")

    selected: list[PortfolioSelection] = []
    selected_indices: set[int] = set()
    family_counts: dict[str, int] = {}
    represented_families: set[str] = set()
    represented_strata: set[str] = set()

    def add(index: int, role: str) -> bool:
        if index in selected_indices or (eligible is not None and not eligible[index]):
            return False
        family = str(family_ids[index])
        if family_cap is not None and family_counts.get(family, 0) >= family_cap:
            return False
        if diversity_threshold is not None and any(
            similarity(index, existing.index) >= diversity_threshold
            for existing in selected
        ):
            return False
        selected.append(PortfolioSelection(index=index, role=role))
        selected_indices.add(index)
        family_counts[family] = family_counts.get(family, 0) + 1
        represented_families.add(family)
        represented_strata.add(str(coverage_strata[index]))
        return True

    exploitation_target = min(plate_size, exploitation_slots)
    for index in order:
        if len(selected) >= exploitation_target:
            break
        add(index, "exploitation")

    family_added = 0
    for index in order:
        if family_added >= family_slots or len(selected) >= plate_size:
            break
        if str(family_ids[index]) in represented_families:
            continue
        if add(index, "family-coverage"):
            family_added += 1

    # Production prioritizes the first coverage-ranked member of every new
    # stratum, then uses the remaining coverage-ranked candidates. Strata are
    # reserved before diversity/cap filtering so a rejected representative does
    # not silently turn its duplicate stratum into another "new" one.
    known_strata = set(represented_strata)
    new_strata: list[int] = []
    remaining: list[int] = []
    for index in coverage_order:
        stratum = str(coverage_strata[index])
        if stratum and stratum not in known_strata:
            new_strata.append(index)
            known_strata.add(stratum)
        else:
            remaining.append(index)
    coverage_added = 0
    for index in new_strata + remaining:
        if coverage_added >= coverage_slots or len(selected) >= plate_size:
            break
        if add(index, "coverage-learning"):
            coverage_added += 1

    for index in order:
        if len(selected) >= plate_size:
            break
        add(index, "ranked-backfill")
    return selected
