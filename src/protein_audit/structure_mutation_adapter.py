"""Validated import of precomputed structure-based mutation effects.

Protein Audit does not silently run a heavyweight structure network. This adapter
accepts locally generated results and binds every result to the exact parent and
candidate sequence hashes so scores cannot drift onto the wrong construct.
"""

from __future__ import annotations

import csv
import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from .models import MetricResult, SequenceRecord


SCHEMA = "protein-audit-structure-mutation-results/1.0"
REQUIRED = {
    "sequence_id", "candidate_sha256", "reference_sha256", "effect_value",
    "unit", "effect_direction", "model_name", "model_version", "structure_sha256",
}


def _sha(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


@lru_cache(maxsize=8)
def _load(path: str, modified_ns: int, size: int) -> tuple[dict[str, str], ...]:
    del modified_ns, size
    source = Path(path)
    if source.suffix.lower() == ".json":
        payload = json.loads(source.read_text(encoding="utf-8-sig"))
        if payload.get("schema_version") != SCHEMA:
            raise ValueError(f"structure mutation JSON must use {SCHEMA}")
        rows = payload.get("results")
        if not isinstance(rows, list):
            raise ValueError("structure mutation JSON requires a results list")
    else:
        with source.open("r", encoding="utf-8-sig", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t" if source.suffix.lower() == ".tsv" else ","))
    normalized: list[dict[str, str]] = []
    for number, raw in enumerate(rows, start=1):
        if not isinstance(raw, dict):
            raise ValueError(f"structure mutation row {number} is not an object")
        row = {str(key): str(value).strip() for key, value in raw.items() if value is not None}
        missing = sorted(key for key in REQUIRED if not row.get(key))
        if missing:
            raise ValueError(f"structure mutation row {number} is missing: {', '.join(missing)}")
        if row["effect_direction"] not in {"stabilizing", "destabilizing", "neutral", "uncertain"}:
            raise ValueError(f"structure mutation row {number} has an invalid effect_direction")
        try:
            float(row["effect_value"])
        except ValueError as exc:
            raise ValueError(f"structure mutation row {number} has a non-numeric effect_value") from exc
        for key in ("candidate_sha256", "reference_sha256", "structure_sha256"):
            if len(row[key]) != 64 or any(character not in "0123456789abcdefABCDEF" for character in row[key]):
                raise ValueError(f"structure mutation row {number} has an invalid {key}")
            row[key] = row[key].lower()
        normalized.append(row)
    return tuple(normalized)


def structure_mutation_metric(
    record: SequenceRecord,
    reference: SequenceRecord | None,
    path: str | None,
) -> MetricResult | None:
    if not path:
        return None
    source = Path(path)
    stat = source.stat()
    rows = _load(str(source.resolve()), stat.st_mtime_ns, stat.st_size)
    candidate_hash = _sha(record.sequence)
    reference_hash = _sha(reference.sequence) if reference else None
    matching_id = [row for row in rows if row["sequence_id"] == record.identifier]
    exact = [
        row for row in matching_id
        if row["candidate_sha256"] == candidate_hash
        and reference_hash is not None
        and row["reference_sha256"] == reference_hash
    ]
    if len(exact) > 1:
        raise ValueError(f"multiple structure mutation results match {record.identifier}")
    if exact:
        row = exact[0]
        value: dict[str, Any] = {
            "status": "validated_precomputed_result",
            "effect_value": float(row["effect_value"]),
            "unit": row["unit"],
            "effect_direction": row["effect_direction"],
            "model_name": row["model_name"],
            "model_version": row["model_version"],
            "structure_sha256": row["structure_sha256"],
            "candidate_sha256": candidate_hash,
            "reference_sha256": reference_hash,
            "claim_limit": row.get("claim_limit") or "precomputed model output; direction is supplied by the producer and is not reinterpreted as measured stability",
        }
    else:
        reason = (
            "no parent/reference was supplied"
            if reference is None else
            "identifier exists but exact candidate/reference hashes do not match"
            if matching_id else
            "no result exists for this sequence identifier"
        )
        value = {"status": "no_validated_match", "reason": reason}
    return MetricResult(
        metric_id="structure_based_mutation_effect",
        label="Imported structure-based mutation effect",
        value=value,
        unit=None,
        method="exact identifier plus SHA-256 binding of local precomputed candidate, parent and structure results",
        applicability="optional structure-based mutation models generated outside Protein Audit",
        evidence_level="validated external model result" if exact else "explicitly unresolved",
        notes="The producing model, version, unit and direction remain visible; Protein Audit does not invent a delta-G convention.",
    )
