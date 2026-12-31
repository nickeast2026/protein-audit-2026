"""Outcome-feedback calibration with explicit context and no hidden retraining."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from functools import lru_cache
from pathlib import Path
from typing import Any


SCHEMA = "protein-audit-outcome-calibration/1.0"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "sequence_id" not in rows[0]:
        raise ValueError(f"{path.name} must contain sequence_id and at least one data row")
    identifiers = [str(row.get("sequence_id") or "").strip() for row in rows]
    if any(not item for item in identifiers) or len(set(identifiers)) != len(identifiers):
        raise ValueError(f"{path.name} has missing or duplicate sequence identifiers")
    return rows


def _number(raw: Any, label: str) -> float | None:
    text = str(raw or "").strip()
    if not text:
        return None
    try:
        value = float(text)
    except ValueError as exc:
        raise ValueError(f"non-numeric {label}: {text!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite {label}: {text!r}")
    return value


def _ranks(values: list[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[index]]:
            end += 1
        rank = (index + end - 1) / 2.0
        for position in ordered[index:end]:
            ranks[position] = rank
        index = end
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3:
        return None
    x, y = _ranks(left), _ranks(right)
    x_mean, y_mean = statistics.fmean(x), statistics.fmean(y)
    numerator = sum((a - x_mean) * (b - y_mean) for a, b in zip(x, y, strict=True))
    denominator = math.sqrt(sum((a - x_mean) ** 2 for a in x) * sum((b - y_mean) ** 2 for b in y))
    return numerator / denominator if denominator else None


def _fit_bins(
    pairs: list[tuple[float, float]], direction: str, bin_count: int
) -> list[dict[str, Any]]:
    ordered = sorted(pairs)
    effective_bins = min(max(2, bin_count), len(ordered) // 5)
    if effective_bins < 2:
        return []
    bins: list[dict[str, Any]] = []
    for index in range(effective_bins):
        start = round(index * len(ordered) / effective_bins)
        end = round((index + 1) * len(ordered) / effective_bins)
        chunk = ordered[start:end]
        observed = statistics.fmean(value for _, value in chunk)
        bins.append({
            "predictor_min": chunk[0][0], "predictor_max": chunk[-1][0],
            "count": len(chunk), "observed_outcome_mean": observed,
            "oriented_score": observed if direction == "max" else -observed,
        })
    return bins


def build_outcome_calibration(
    summary_path: str | Path,
    outcomes_path: str | Path,
    *,
    predictor: str,
    outcome: str,
    direction: str,
    context: str,
    bin_count: int = 5,
) -> dict[str, Any]:
    if direction not in {"max", "min"}:
        raise ValueError("direction must be max or min")
    if not context.strip() or context == "unspecified":
        raise ValueError("provide the assay/host/context in which these outcomes were measured")
    summary_path, outcomes_path = Path(summary_path), Path(outcomes_path)
    summary = {row["sequence_id"]: row for row in _read_csv(summary_path)}
    outcomes = {row["sequence_id"]: row for row in _read_csv(outcomes_path)}
    pairs: list[tuple[float, float, str | None]] = []
    for identifier in sorted(summary.keys() & outcomes.keys()):
        if predictor not in summary[identifier]:
            raise ValueError(f"summary CSV has no predictor column {predictor!r}")
        if outcome not in outcomes[identifier]:
            raise ValueError(f"outcomes CSV has no outcome column {outcome!r}")
        x = _number(summary[identifier][predictor], f"{predictor} for {identifier}")
        y = _number(outcomes[identifier][outcome], f"{outcome} for {identifier}")
        if x is not None and y is not None:
            pairs.append((x, y, str(summary[identifier].get("sequence_family_id") or "").strip() or None))
    if len(pairs) < 30:
        raise ValueError(f"at least 30 matched numeric observations are required; found {len(pairs)}")
    pairs.sort()
    bins = _fit_bins([(x, y) for x, y, _ in pairs], direction, bin_count)
    x_values = [item[0] for item in pairs]
    y_values = [item[1] for item in pairs]
    family_values = [item[2] for item in pairs]
    if any(value is None for value in family_values):
        family_validation: dict[str, Any] = {
            "status": "unavailable_missing_family_assignments",
            "family_count": len({value for value in family_values if value}),
            "evaluated_observation_count": 0,
        }
    else:
        predictions: list[float] = []
        observed_values: list[float] = []
        families = sorted({str(value) for value in family_values})
        for held_out in families:
            training = [(x, y) for x, y, family in pairs if family != held_out]
            if len(training) < 10:
                continue
            held_bins = _fit_bins(training, direction, bin_count)
            if not held_bins:
                continue
            lower = min(x for x, _ in training)
            upper = max(x for x, _ in training)
            for x, y, family in pairs:
                if family != held_out or x < lower or x > upper:
                    continue
                selected = min(
                    held_bins,
                    key=lambda item: 0.0
                    if float(item["predictor_min"]) <= x <= float(item["predictor_max"])
                    else min(
                        abs(x - float(item["predictor_min"])),
                        abs(x - float(item["predictor_max"])),
                    ),
                )
                predictions.append(float(selected["observed_outcome_mean"]))
                observed_values.append(y)
        family_validation = {
            "status": "leave_sequence_family_out",
            "family_count": len(families),
            "evaluated_observation_count": len(predictions),
            "coverage": len(predictions) / len(pairs),
            "spearman": _spearman(predictions, observed_values),
            "mean_absolute_error": (
                statistics.fmean(abs(predicted - observed) for predicted, observed in zip(predictions, observed_values, strict=True))
                if predictions else None
            ),
        }
    return {
        "schema_version": SCHEMA,
        "predictor": predictor, "outcome": outcome, "direction": direction,
        "context": context.strip(), "training_observation_count": len(pairs),
        "predictor_min": min(x_values), "predictor_max": max(x_values),
        "spearman": _spearman(x_values, y_values), "bins": bins,
        "family_disjoint_validation": family_validation,
        "source_sha256": {
            "summary_csv": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            "outcomes_csv": hashlib.sha256(outcomes_path.read_bytes()).hexdigest(),
        },
        "claim_limit": "descriptive same-context calibration; not prospectively validated and not transportable to a different assay, host or protocol without revalidation",
    }


@lru_cache(maxsize=8)
def load_outcome_calibration(path: str, modified_ns: int, size: int) -> dict[str, Any]:
    del modified_ns, size
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if payload.get("schema_version") != SCHEMA:
        raise ValueError(f"outcome calibration must use {SCHEMA}")
    if int(payload.get("training_observation_count", 0)) < 30 or not payload.get("bins"):
        raise ValueError("outcome calibration is incomplete or below the 30-observation floor")
    return payload


def apply_outcome_calibration(summary: dict[str, Any], path: str | None) -> dict[str, Any]:
    if not path:
        return {"status": "not_configured", "score": None}
    source = Path(path)
    stat = source.stat()
    pack = load_outcome_calibration(str(source.resolve()), stat.st_mtime_ns, stat.st_size)
    value = _number(summary.get(pack["predictor"]), str(pack["predictor"]))
    if value is None:
        return {"status": "predictor_missing", "score": None, "predictor": pack["predictor"]}
    if value < float(pack["predictor_min"]) or value > float(pack["predictor_max"]):
        return {"status": "out_of_calibration_range", "score": None, "predictor": pack["predictor"], "value": value}
    selected = min(
        pack["bins"],
        key=lambda item: 0.0 if float(item["predictor_min"]) <= value <= float(item["predictor_max"])
        else min(abs(value - float(item["predictor_min"])), abs(value - float(item["predictor_max"]))),
    )
    return {
        "status": "same_context_descriptive_estimate", "score": float(selected["oriented_score"]),
        "observed_outcome_mean": float(selected["observed_outcome_mean"]),
        "bin_count": int(selected["count"]), "predictor": pack["predictor"],
        "outcome": pack["outcome"], "context": pack["context"],
    }
