"""Normalize replicated purchase-plate outcomes without mixing endpoints."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


SCHEMA = "protein-audit-plate-outcomes/1.0"


def parse_endpoint_spec(value: str) -> tuple[str, str, str | None]:
    parts = value.split(":", 2)
    if len(parts) < 2 or parts[1] not in {"max", "min"} or not parts[0].strip():
        raise ValueError("endpoint must use COLUMN:max[:UNIT] or COLUMN:min[:UNIT]")
    return parts[0].strip(), parts[1], parts[2].strip() if len(parts) == 3 and parts[2].strip() else None


def _number(raw: str, label: str) -> float | None:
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


def import_plate_outcomes(
    input_path: str | Path,
    summary_path: str | Path,
    output_dir: str | Path,
    *,
    endpoints: list[tuple[str, str, str | None]],
    context: str,
) -> dict[str, Any]:
    """Validate, retain and aggregate replicated endpoint measurements."""
    if not endpoints:
        raise ValueError("provide at least one endpoint")
    names = [item[0] for item in endpoints]
    if len(set(names)) != len(names):
        raise ValueError("endpoint columns must be unique")
    if not context.strip() or context.strip().lower() == "unspecified":
        raise ValueError("provide the expression host, assay and protocol context")
    input_path, summary_path, output_dir = Path(input_path), Path(summary_path), Path(output_dir)
    with summary_path.open("r", encoding="utf-8-sig", newline="") as handle:
        summary_rows = list(csv.DictReader(handle))
    if not summary_rows or "sequence_id" not in summary_rows[0]:
        raise ValueError("summary CSV must contain sequence_id")
    summary = {str(row["sequence_id"]): row for row in summary_rows}
    if len(summary) != len(summary_rows):
        raise ValueError("summary CSV contains duplicate sequence identifiers")
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "sequence_id" not in reader.fieldnames:
            raise ValueError("plate outcome CSV must contain sequence_id")
        missing = [name for name in names if name not in reader.fieldnames]
        if missing:
            raise ValueError("plate outcome CSV is missing endpoints: " + ", ".join(missing))
        raw_rows = [dict(row) for row in reader]
    if not raw_rows:
        raise ValueError("plate outcome CSV has no data rows")
    unknown = sorted({str(row.get("sequence_id") or "").strip() for row in raw_rows} - set(summary))
    if "" in unknown:
        raise ValueError("plate outcome CSV contains a missing sequence_id")
    if unknown:
        raise ValueError("outcome identifiers are absent from the campaign summary: " + ", ".join(unknown[:10]))

    values: dict[tuple[str, str], list[float]] = defaultdict(list)
    retained: list[dict[str, Any]] = []
    for row_number, row in enumerate(raw_rows, start=2):
        identifier = str(row["sequence_id"]).strip()
        observation: dict[str, Any] = {
            "sequence_id": identifier,
            "sequence_family_id": summary[identifier].get("sequence_family_id") or None,
            "plate_number": str(row.get("plate_number") or "").strip() or None,
            "well": str(row.get("well") or "").strip() or None,
            "replicate": str(row.get("replicate") or "").strip() or None,
            "measurements": {},
        }
        for name, direction, unit in endpoints:
            value = _number(str(row.get(name) or ""), f"{name} at row {row_number}")
            if value is not None:
                values[(identifier, name)].append(value)
                observation["measurements"][name] = {
                    "value": value, "direction": direction, "unit": unit,
                }
        if observation["measurements"]:
            retained.append(observation)
    if not retained:
        raise ValueError("no numeric endpoint measurements were found")

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "plate-outcomes.csv"
    fieldnames = ["sequence_id", "sequence_family_id"]
    for name in names:
        fieldnames.extend([name, f"{name}_replicate_count", f"{name}_standard_deviation"])
    sequence_ids = sorted({identifier for identifier, _ in values})
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for identifier in sequence_ids:
            row: dict[str, Any] = {
                "sequence_id": identifier,
                "sequence_family_id": summary[identifier].get("sequence_family_id") or "",
            }
            for name in names:
                endpoint_values = values.get((identifier, name), [])
                row[name] = statistics.fmean(endpoint_values) if endpoint_values else ""
                row[f"{name}_replicate_count"] = len(endpoint_values)
                row[f"{name}_standard_deviation"] = (
                    statistics.stdev(endpoint_values) if len(endpoint_values) > 1 else ""
                )
            writer.writerow(row)
    endpoint_summary = {
        name: {
            "direction": direction,
            "unit": unit,
            "sequence_count": sum(bool(values.get((identifier, name))) for identifier in sequence_ids),
            "observation_count": sum(len(values.get((identifier, name), [])) for identifier in sequence_ids),
        }
        for name, direction, unit in endpoints
    }
    payload = {
        "schema_version": SCHEMA,
        "context": context.strip(),
        "endpoints": endpoint_summary,
        "sequence_count": len(sequence_ids),
        "family_count": len({
            summary[identifier].get("sequence_family_id")
            for identifier in sequence_ids
            if summary[identifier].get("sequence_family_id")
        }),
        "observation_count": len(retained),
        "observations": retained,
        "source_sha256": {
            "campaign_summary_csv": hashlib.sha256(summary_path.read_bytes()).hexdigest(),
            "raw_outcomes_csv": hashlib.sha256(input_path.read_bytes()).hexdigest(),
        },
        "aggregated_csv": csv_path.name,
        "claim_limit": (
            "endpoints remain separate and context-bound; aggregation summarizes replicates and does not establish causal effects"
        ),
    }
    json_path = output_dir / "plate-outcomes.json"
    json_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline=""
    )
    return {
        "csv": csv_path,
        "json": json_path,
        "sequence_count": len(sequence_ids),
        "observation_count": len(retained),
        "family_count": payload["family_count"],
        "endpoints": endpoint_summary,
    }
