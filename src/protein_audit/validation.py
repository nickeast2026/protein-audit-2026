"""Outcome-aware validation of a selected protein-design panel.

This module measures selection behavior against user-supplied experimental
outcomes. It does not train on those outcomes or reinterpret missing values as
experimental failures.
"""

from __future__ import annotations

import csv
import math
import statistics
from io import StringIO
from typing import Any

from .models import AnalysisResult, PanelSelection, SCHEMA_VERSION


class OutcomeValidationError(ValueError):
    """Raised when an outcomes table or objective cannot be interpreted safely."""


def parse_outcomes_csv(text: str) -> list[dict[str, str]]:
    reader = csv.DictReader(StringIO(text))
    if not reader.fieldnames:
        raise OutcomeValidationError("outcomes CSV has no header")
    if "sequence_id" not in reader.fieldnames:
        raise OutcomeValidationError("outcomes CSV requires a sequence_id column")
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for line_number, row in enumerate(reader, start=2):
        normalized = {str(key): (value or "").strip() for key, value in row.items() if key is not None}
        identifier = normalized.get("sequence_id", "")
        if not identifier:
            raise OutcomeValidationError(f"missing sequence_id at CSV line {line_number}")
        if identifier in seen:
            raise OutcomeValidationError(f"duplicate sequence_id in outcomes CSV: {identifier}")
        seen.add(identifier)
        rows.append(normalized)
    if not rows:
        raise OutcomeValidationError("outcomes CSV has no data rows")
    return rows


def parse_objective(value: str) -> tuple[str, str]:
    try:
        column, direction = (part.strip() for part in value.rsplit(":", maxsplit=1))
    except ValueError as exc:
        raise OutcomeValidationError(
            "objectives use COLUMN:max or COLUMN:min, for example yield_mg_l:max"
        ) from exc
    direction = direction.lower()
    if not column or direction not in {"max", "min"}:
        raise OutcomeValidationError(
            "objectives use COLUMN:max or COLUMN:min, for example yield_mg_l:max"
        )
    return column, direction


def _summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "minimum": None, "maximum": None}
    return {
        "count": len(values),
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def _finite_number(raw: str, *, identifier: str, column: str) -> float | None:
    if raw == "":
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise OutcomeValidationError(
            f"non-numeric value for {column!r} at sequence {identifier!r}: {raw!r}"
        ) from exc
    if not math.isfinite(value):
        raise OutcomeValidationError(
            f"non-finite value for {column!r} at sequence {identifier!r}: {raw!r}"
        )
    return value


def validate_selection(
    results: list[AnalysisResult],
    selection: PanelSelection,
    outcome_rows: list[dict[str, str]],
    objectives: dict[str, str],
) -> dict[str, Any]:
    if not objectives:
        raise OutcomeValidationError("at least one outcome objective is required")
    for column, direction in objectives.items():
        if direction not in {"max", "min"}:
            raise OutcomeValidationError(f"unsupported direction for {column}: {direction}")

    audited_ids = {result.record.identifier for result in results}
    selected_ids = set(selection.selected_ids)
    outcome_ids = {row["sequence_id"] for row in outcome_rows}
    matched_ids = audited_ids & outcome_ids
    missing_outcome_ids = sorted(audited_ids - outcome_ids)
    unknown_outcome_ids = sorted(outcome_ids - audited_ids)
    by_id = {row["sequence_id"]: row for row in outcome_rows}

    objective_results: dict[str, Any] = {}
    for column, direction in objectives.items():
        observations: list[tuple[str, float]] = []
        missing_value_ids: list[str] = []
        for identifier in sorted(matched_ids):
            row = by_id[identifier]
            if column not in row:
                raise OutcomeValidationError(f"outcomes CSV has no column named {column!r}")
            value = _finite_number(row[column], identifier=identifier, column=column)
            if value is None:
                missing_value_ids.append(identifier)
            else:
                observations.append((identifier, value))

        selected_values = [value for identifier, value in observations if identifier in selected_ids]
        unselected_values = [value for identifier, value in observations if identifier not in selected_ids]
        selected_summary = _summary(selected_values)
        unselected_summary = _summary(unselected_values)
        raw_delta = None
        desired_delta = None
        if selected_summary["mean"] is not None and unselected_summary["mean"] is not None:
            raw_delta = float(selected_summary["mean"]) - float(unselected_summary["mean"])
            desired_delta = raw_delta if direction == "max" else -raw_delta

        empirical_panel_size = min(len(selection.selected_ids), len(observations))
        ordered = sorted(observations, key=lambda item: item[1], reverse=direction == "max")
        cutoff = ordered[empirical_panel_size - 1][1] if empirical_panel_size else None
        empirical_best_ids = {
            identifier
            for identifier, value in ordered
            if cutoff is not None and (value >= cutoff if direction == "max" else value <= cutoff)
        }
        overlap_count = len(selected_ids & empirical_best_ids)
        overlap_denominator = min(len(selected_ids), len(empirical_best_ids))
        overlap_fraction = overlap_count / overlap_denominator if overlap_denominator else None
        binary_values = {value for _, value in observations}

        objective_results[column] = {
            "direction": direction,
            "observed_count": len(observations),
            "missing_value_ids": missing_value_ids,
            "selected": selected_summary,
            "unselected": unselected_summary,
            "selected_minus_unselected_mean": raw_delta,
            "difference_in_desired_direction": desired_delta,
            "empirical_best_panel_size": empirical_panel_size,
            "empirical_best_tie_set_size": len(empirical_best_ids),
            "empirical_best_ids": sorted(empirical_best_ids),
            "selected_empirical_best_overlap_count": overlap_count,
            "selected_empirical_best_overlap_fraction": overlap_fraction,
            "selected_positive_rate": (
                statistics.fmean(selected_values) if selected_values and binary_values <= {0.0, 1.0} else None
            ),
            "interpretation": (
                "Positive difference_in_desired_direction favors the selected panel; "
                "this is a retrospective comparison, not a causal or prospective performance claim."
            ),
        }

    return {
        "schema_version": SCHEMA_VERSION,
        "audited_sequence_count": len(audited_ids),
        "selected_sequence_count": len(selected_ids),
        "outcome_row_count": len(outcome_rows),
        "matched_sequence_count": len(matched_ids),
        "sequence_coverage_fraction": len(matched_ids) / len(audited_ids) if audited_ids else None,
        "missing_outcome_ids": missing_outcome_ids,
        "unknown_outcome_ids": unknown_outcome_ids,
        "objectives": objective_results,
        "limitations": [
            "Missing outcome values are excluded, not treated as failures.",
            "Small or selectively measured datasets can produce unstable comparisons.",
            "Retrospective overlap does not establish prospective improvement.",
        ],
    }
