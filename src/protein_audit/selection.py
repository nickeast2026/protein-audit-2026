"""Deterministic, constraint-aware, diversity-first panel selection."""

from __future__ import annotations

from collections import Counter
from typing import Iterable

from .constants import SEVERITY_PENALTY
from .models import AnalysisResult, PanelConfig, PanelSelection
from .sequence import sequence_identity


def finding_penalty(result: AnalysisResult) -> float:
    return sum(SEVERITY_PENALTY[finding.severity] for finding in result.findings)


def _severity_counts(result: AnalysisResult) -> Counter[str]:
    return Counter(finding.severity for finding in result.findings)


def _residue_at_reference_position(result: AnalysisResult, position: int) -> str | None:
    if result.comparison is None:
        return result.record.sequence[position - 1] if position <= len(result.record.sequence) else None
    aligned_reference = str(result.comparison["aligned_reference"])
    aligned_query = str(result.comparison["aligned_query"])
    reference_position = 0
    for ref_residue, query_residue in zip(aligned_reference, aligned_query, strict=True):
        if ref_residue != "-":
            reference_position += 1
        if reference_position == position and ref_residue != "-":
            return None if query_residue == "-" else query_residue
    return None


def _hard_exclusion_reasons(result: AnalysisResult, config: PanelConfig) -> list[str]:
    reasons: list[str] = []
    counts = _severity_counts(result)
    if config.maximum_high_findings is not None and counts["high"] > config.maximum_high_findings:
        reasons.append(f"high findings {counts['high']} > {config.maximum_high_findings}")
    if config.maximum_medium_findings is not None and counts["medium"] > config.maximum_medium_findings:
        reasons.append(f"medium findings {counts['medium']} > {config.maximum_medium_findings}")
    for position, required_residue in sorted(config.fixed_positions.items()):
        observed = _residue_at_reference_position(result, position)
        if observed != required_residue.upper():
            reasons.append(
                f"fixed reference position {position} requires {required_residue.upper()}, observed {observed or 'deletion/missing'}"
            )
    return reasons


def _diverse_greedy(
    candidates: list[AnalysisResult],
    count: int,
    *,
    already_selected: list[AnalysisResult] | None = None,
) -> list[AnalysisResult]:
    selected = list(already_selected or [])
    available = [candidate for candidate in sorted(candidates, key=lambda r: r.record.identifier) if candidate not in selected]
    added: list[AnalysisResult] = []
    while available and len(added) < count:
        if not selected:
            choice = min(available, key=lambda item: (finding_penalty(item), item.record.identifier))
        else:
            def score(item: AnalysisResult) -> tuple[float, float]:
                minimum_distance = min(
                    1.0 - sequence_identity(item.record.sequence, chosen.record.sequence)
                    for chosen in selected
                )
                return minimum_distance, -finding_penalty(item)

            choice = max(available, key=score)
        selected.append(choice)
        added.append(choice)
        available.remove(choice)
    return added


def _cluster(results: list[AnalysisResult], threshold: float) -> dict[str, int]:
    clusters: list[AnalysisResult] = []
    assignment: dict[str, int] = {}
    for result in sorted(results, key=lambda item: (finding_penalty(item), item.record.identifier)):
        cluster_index = next(
            (
                index
                for index, representative in enumerate(clusters)
                if sequence_identity(result.record.sequence, representative.record.sequence) >= threshold
            ),
            None,
        )
        if cluster_index is None:
            clusters.append(result)
            cluster_index = len(clusters) - 1
        assignment[result.record.identifier] = cluster_index
    return assignment


def pareto_front(points: Iterable[tuple[str, tuple[float, ...]]]) -> set[str]:
    """Return non-dominated IDs for objectives where lower is better."""
    materialized = list(points)
    front: set[str] = set()
    for identifier, values in materialized:
        dominated = any(
            other_id != identifier
            and all(other <= current for other, current in zip(other_values, values, strict=True))
            and any(other < current for other, current in zip(other_values, values, strict=True))
            for other_id, other_values in materialized
        )
        if not dominated:
            front.add(identifier)
    return front


def select_panel(results: list[AnalysisResult], config: PanelConfig | None = None) -> PanelSelection:
    config = config or PanelConfig()
    excluded: dict[str, list[str]] = {}
    eligible: list[AnalysisResult] = []
    best_by_sequence: dict[str, AnalysisResult] = {}

    for result in results:
        reasons = _hard_exclusion_reasons(result, config)
        if reasons:
            excluded[result.record.identifier] = reasons
            continue
        existing = best_by_sequence.get(result.record.sequence)
        if existing is None or (finding_penalty(result), result.record.identifier) < (
            finding_penalty(existing),
            existing.record.identifier,
        ):
            if existing is not None:
                excluded[existing.record.identifier] = [f"exact duplicate of {result.record.identifier}"]
            best_by_sequence[result.record.sequence] = result
        else:
            excluded[result.record.identifier] = [f"exact duplicate of {existing.record.identifier}"]
    eligible = list(best_by_sequence.values())
    cluster_by_id = _cluster(eligible, config.cluster_identity)

    representatives: dict[int, AnalysisResult] = {}
    for result in sorted(eligible, key=lambda item: (finding_penalty(item), item.record.identifier)):
        representatives.setdefault(cluster_by_id[result.record.identifier], result)
    representative_list = list(representatives.values())

    if len(representative_list) >= config.size:
        selected = _diverse_greedy(representative_list, config.size)
    else:
        selected = sorted(representative_list, key=lambda item: (finding_penalty(item), item.record.identifier))
        remaining = [result for result in eligible if result not in selected]
        selected.extend(
            _diverse_greedy(remaining, config.size - len(selected), already_selected=selected)
        )

    selection_details: dict[str, dict[str, object]] = {}
    for order, result in enumerate(selected, start=1):
        counts = _severity_counts(result)
        selection_details[result.record.identifier] = {
            "selection_order": order,
            "cluster": cluster_by_id[result.record.identifier],
            "selection_penalty": finding_penalty(result),
            "high_findings": counts["high"],
            "medium_findings": counts["medium"],
            "low_findings": counts["low"],
        }

    return PanelSelection(
        requested_size=config.size,
        selected_ids=[result.record.identifier for result in selected],
        eligible_ids=sorted(result.record.identifier for result in eligible),
        excluded=excluded,
        cluster_by_id=cluster_by_id,
        selection_details=selection_details,
    )
