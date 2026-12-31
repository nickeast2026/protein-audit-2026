"""Auditable cold-start scoring for a first experimental purchase plate.

The module deliberately avoids pretending that one sequence-only score predicts
activity.  It combines explicitly declared upstream design objectives by within-
library percentile, detects fixed-construct mutation libraries, and creates
coverage strata for a mixed exploitation/learning plate.
"""

from __future__ import annotations

import csv
import json
import math
import sqlite3
import statistics
from collections import Counter
from pathlib import Path
from typing import Any


_AA = "ARNDCQEGHILKMFPSTWYV"
_BLOSUM62_ROWS = (
    "4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0",
    "-1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -3 -2 -3",
    "-2 0 6 1 -3 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3",
    "-2 -2 1 6 -3 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3",
    "0 -3 -3 -3 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1",
    "-1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2",
    "-1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2",
    "0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3",
    "-2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3",
    "-1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3",
    "-1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1",
    "-1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2",
    "-1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -1 -1 1",
    "-2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -2 -2 1 3 -1",
    "-1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2",
    "1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -2 -1 4 1 -3 -2 -2",
    "0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0",
    "-3 -3 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -1 1 -4 -3 -2 11 2 -3",
    "-2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -1",
    "0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -1 4",
)
_BLOSUM62 = {
    (left, right): value
    for left, row in zip(_AA, _BLOSUM62_ROWS, strict=True)
    for right, value in zip(_AA, map(int, row.split()), strict=True)
}


def _finite(value: str, label: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise ValueError(f"non-numeric first-plate objective {label}: {value!r}") from exc
    if not math.isfinite(number):
        raise ValueError(f"non-finite first-plate objective {label}: {value!r}")
    return number


def _percentiles(values: dict[str, float], direction: str) -> dict[str, float]:
    ordered = sorted(values.items(), key=lambda item: (item[1], item[0]))
    if direction == "min":
        ordered.reverse()
    denominator = max(1, len(ordered) - 1)
    result: dict[str, float] = {}
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][1] == ordered[index][1]:
            end += 1
        percentile = ((index + end - 1) / 2.0) / denominator
        for identifier, _ in ordered[index:end]:
            result[identifier] = percentile
        index = end
    return result


def _load_metadata(
    path: Path,
    candidate_ids: set[str],
    objectives: tuple[tuple[str, str], ...],
    id_column: str,
) -> tuple[dict[str, dict[str, float]], dict[str, Any]]:
    rows: dict[str, dict[str, float]] = {}
    extra_count = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {id_column, *(name for name, _ in objectives)}
        missing = required - set(reader.fieldnames or ())
        if missing:
            raise ValueError("candidate metadata is missing columns: " + ", ".join(sorted(missing)))
        for row_number, row in enumerate(reader, start=2):
            identifier = str(row.get(id_column) or "").strip()
            if not identifier:
                raise ValueError(f"empty candidate metadata identifier at row {row_number}")
            if identifier in rows:
                raise ValueError(f"duplicate candidate metadata identifier: {identifier}")
            if identifier not in candidate_ids:
                extra_count += 1
                continue
            values: dict[str, float] = {}
            for name, _ in objectives:
                raw = str(row.get(name) or "").strip()
                if raw:
                    values[name] = _finite(raw, f"{name} at row {row_number}")
            rows[identifier] = values
    return rows, {
        "matched_candidate_count": len(rows),
        "candidate_count": len(candidate_ids),
        "extra_metadata_row_count": extra_count,
    }


def _length_class(length: int) -> str:
    if length < 40:
        return "lt40"
    if length <= 100:
        return "40-100"
    if length <= 400:
        return "101-400"
    if length <= 1500:
        return "401-1500"
    return "gt1500"


def _distance_bin(distance: int) -> str:
    if distance <= 1:
        return str(distance)
    if distance == 2:
        return "2"
    if distance <= 4:
        return "3-4"
    if distance <= 8:
        return "5-8"
    return "9+"


def _score_bin(score: float | None) -> str:
    if score is None:
        return "no-design-score"
    if score >= 2 / 3:
        return "high-design-score"
    if score >= 1 / 3:
        return "mid-design-score"
    return "low-design-score"


def _mutation_coverage_signature(
    mutations: list[tuple[int, str, str]], length: int
) -> str:
    chemistry = Counter()
    regions = Counter()
    for position, _, residue in mutations:
        if residue in "AVILMFWY":
            chemistry["hydrophobic"] += 1
        elif residue in "STNQ":
            chemistry["polar"] += 1
        elif residue in "KRH":
            chemistry["positive"] += 1
        elif residue in "DE":
            chemistry["negative"] += 1
        else:
            chemistry["special"] += 1
        regions[("N", "M", "C")[min(2, 3 * position // max(length, 1))]] += 1
    region_text = "".join(f"{name}{regions[name]}" for name in ("N", "M", "C") if regions[name]) or "none"
    chemistry_text = ",".join(
        f"{name}:{chemistry[name]}"
        for name in ("hydrophobic", "polar", "positive", "negative", "special")
        if chemistry[name]
    ) or "none"
    return f"regions:{region_text}|chemistry:{chemistry_text}"


def prepare_first_plate(
    database: sqlite3.Connection,
    *,
    metadata_path: str | None,
    objectives: tuple[tuple[str, str], ...],
    metadata_id_column: str,
) -> dict[str, Any]:
    """Populate cold-start score columns and return applicability diagnostics."""
    for definition in (
        "first_plate_metadata_score REAL",
        "first_plate_metadata_coverage REAL NOT NULL DEFAULT 0",
        "first_plate_consensus_score REAL",
        "first_plate_mutation_distance INTEGER",
        "first_plate_stratum TEXT",
    ):
        database.execute(f"ALTER TABLE candidates ADD COLUMN {definition}")
    database.execute(
        """
        CREATE TABLE first_plate_objective_values (
            sequence_id TEXT NOT NULL, objective TEXT NOT NULL, direction TEXT NOT NULL,
            raw_value REAL NOT NULL, percentile REAL NOT NULL,
            PRIMARY KEY (sequence_id, objective)
        )
        """
    )
    candidate_rows = list(database.execute(
        """
        SELECT c.sequence_id, c.sequence, c.sequence_length, c.function_status,
               f.sequence_family_id FROM candidates c
        JOIN sequence_family_assignments f USING (sequence_id)
        ORDER BY c.sequence_number
        """
    ))
    candidate_ids = {str(row[0]) for row in candidate_rows}
    metadata: dict[str, dict[str, float]] = {}
    metadata_summary: dict[str, Any] = {
        "configured": False, "matched_candidate_count": 0,
        "candidate_count": len(candidate_ids), "extra_metadata_row_count": 0,
    }
    if metadata_path:
        metadata, metadata_summary = _load_metadata(
            Path(metadata_path), candidate_ids, objectives, metadata_id_column
        )
        metadata_summary["configured"] = True
        by_objective = {
            name: {
                identifier: values[name]
                for identifier, values in metadata.items() if name in values
            }
            for name, _ in objectives
        }
        percentiles = {
            name: _percentiles(by_objective[name], direction)
            for name, direction in objectives
        }
        for identifier in candidate_ids:
            values = metadata.get(identifier, {})
            available = [percentiles[name][identifier] for name, _ in objectives if identifier in percentiles[name]]
            coverage = len(available) / len(objectives) if objectives else 0.0
            score = statistics.fmean(available) if len(available) == len(objectives) and available else None
            database.execute(
                "UPDATE candidates SET first_plate_metadata_score = ?, first_plate_metadata_coverage = ? WHERE sequence_id = ?",
                (score, coverage, identifier),
            )
            for name, direction in objectives:
                if name in values:
                    database.execute(
                        "INSERT INTO first_plate_objective_values VALUES (?, ?, ?, ?, ?)",
                        (identifier, name, direction, values[name], percentiles[name][identifier]),
                    )

    def detect_consensus(rows) -> tuple[str | None, int | None, float, float | None]:
        if not rows:
            return None, None, 0.0, None
        lengths = Counter(int(row[2]) for row in rows)
        dominant_length, dominant_count = max(lengths.items(), key=lambda item: (item[1], -item[0]))
        dominant_fraction = dominant_count / len(rows)
        if dominant_fraction < 0.90 or dominant_length > 5000:
            return None, dominant_length, dominant_fraction, None
        columns = [Counter() for _ in range(dominant_length)]
        for row in rows:
            sequence, length = row[1], row[2]
            if int(length) == dominant_length:
                for index, residue in enumerate(str(sequence)):
                    columns[index][residue] += 1
        proposed = "".join(max(column.items(), key=lambda item: (item[1], item[0]))[0] for column in columns)
        sampled = [str(row[1]) for row in rows if int(row[2]) == dominant_length][:500]
        identities = [sum(a == b for a, b in zip(sequence, proposed, strict=True)) / dominant_length for sequence in sampled]
        mean_identity = statistics.fmean(identities)
        if mean_identity >= 0.70 and len(set(sampled)) > 1:
            return proposed, dominant_length, dominant_fraction, mean_identity
        return None, dominant_length, dominant_fraction, mean_identity

    consensus, dominant_length, dominant_fraction, mean_identity = detect_consensus(candidate_rows)
    family_rows: dict[str, list] = {}
    for row in candidate_rows:
        family_rows.setdefault(str(row[4]), []).append(row)
    family_consensus_sequences: dict[str, str] = {}
    family_diagnostics: dict[str, dict[str, float | int | None]] = {}
    if consensus is None:
        for family, rows in family_rows.items():
            family_consensus, family_length, family_fraction, family_identity = detect_consensus(rows)
            if family_consensus is not None:
                family_consensus_sequences[family] = family_consensus
                family_diagnostics[family] = {
                    "member_count": len(rows), "length": family_length,
                    "dominant_length_fraction": family_fraction,
                    "sample_mean_identity_to_consensus": family_identity,
                }

    for identifier, sequence, length, function_status, sequence_family in candidate_rows:
        metadata_score_row = database.execute(
            "SELECT first_plate_metadata_score FROM candidates WHERE sequence_id = ?", (identifier,)
        ).fetchone()
        metadata_score = metadata_score_row[0] if metadata_score_row else None
        distance: int | None = None
        consensus_score: float | None = None
        applicable_consensus = consensus or family_consensus_sequences.get(str(sequence_family))
        if applicable_consensus is not None and int(length) == len(applicable_consensus):
            mutations = [
                (position, reference, residue)
                for position, (reference, residue) in enumerate(
                    zip(applicable_consensus, str(sequence), strict=True)
                )
                if reference != residue
            ]
            distance = len(mutations)
            consensus_score = float(sum(
                _BLOSUM62[(reference, residue)] - _BLOSUM62[(reference, reference)]
                for _, reference, residue in mutations
            ))
            stratum = (
                f"mutations:{_distance_bin(distance)}|"
                f"{_mutation_coverage_signature(mutations, len(applicable_consensus))}|"
                f"{_score_bin(metadata_score)}"
            )
        else:
            evidence = (
                "function-supported"
                if str(function_status or "") in {"supported_hypothesis", "family_level_only", "reference_context_only"}
                else "function-unresolved"
            )
            stratum = f"length:{_length_class(int(length))}|{evidence}|{_score_bin(metadata_score)}"
        database.execute(
            """
            UPDATE candidates SET first_plate_consensus_score = ?,
                first_plate_mutation_distance = ?, first_plate_stratum = ?
            WHERE sequence_id = ?
            """,
            (consensus_score, distance, stratum, identifier),
        )
    database.commit()
    return {
        "policy": (
            "fixed-construct mutation portfolio using library-consensus BLOSUM62 substitution plausibility and mutation-space diversity"
            if consensus is not None else
            "mixed-library portfolio using per-family consensus plausibility and within-family mutation-space diversity"
            if family_consensus_sequences else
            "general sequence portfolio using whole-sequence diversity; no fixed-construct naturalness score applied"
        ),
        "fixed_construct_detected": consensus is not None,
        "consensus_sequence": consensus,
        "family_consensus_sequences": family_consensus_sequences,
        "detected_mutation_family_count": len(family_consensus_sequences),
        "mutation_family_diagnostics": family_diagnostics,
        "dominant_length": dominant_length if candidate_rows else None,
        "dominant_length_fraction": dominant_fraction,
        "sample_mean_identity_to_consensus": mean_identity,
        "metadata": metadata_summary,
        "objectives": [{"column": name, "direction": direction} for name, direction in objectives],
        "claim_limit": (
            "first-plate priorities are auditable within-library heuristics, not probabilities of expression or activity; "
            "BLOSUM62 plausibility is used only for detected fixed-construct libraries and user objectives retain their declared meaning"
        ),
    }


def write_first_plate_scorecard(database: sqlite3.Connection, path: Path) -> None:
    objective_rows: dict[str, dict[str, dict[str, float | str]]] = {}
    for identifier, objective, direction, raw, percentile in database.execute(
        "SELECT sequence_id, objective, direction, raw_value, percentile FROM first_plate_objective_values ORDER BY sequence_id, objective"
    ):
        objective_rows.setdefault(str(identifier), {})[str(objective)] = {
            "direction": str(direction), "raw": float(raw), "percentile": float(percentile)
        }
    with path.open("w", encoding="utf-8", newline="") as handle:
        fieldnames = [
            "sequence_id", "metadata_score", "metadata_coverage",
            "consensus_substitution_score", "mutation_distance", "coverage_stratum",
            "objective_values_json",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in database.execute(
            """
            SELECT sequence_id, first_plate_metadata_score, first_plate_metadata_coverage,
                   first_plate_consensus_score, first_plate_mutation_distance,
                   first_plate_stratum FROM candidates ORDER BY sequence_number
            """
        ):
            writer.writerow({
                "sequence_id": row[0], "metadata_score": row[1], "metadata_coverage": row[2],
                "consensus_substitution_score": row[3], "mutation_distance": row[4],
                "coverage_stratum": row[5],
                "objective_values_json": json.dumps(objective_rows.get(str(row[0]), {}), sort_keys=True),
            })
