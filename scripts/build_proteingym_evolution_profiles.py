"""Compile ProteinGym A2Ms into small weighted, auditable profiles.

The 5.2 GB uncompressed alignment corpus remains development-only.  The output
contains per-position probabilities and support metadata, not raw homologues.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from protein_audit.evolution import (  # noqa: E402
    AMINO_ACIDS, PROFILE_SCHEMA, _query_position_map, iter_a2m_sequences,
)


_A2M_DELETE = str.maketrans("", "", ".abcdefghijklmnopqrstuvwxyz")


def _weighted_profile_numpy(
    sequences,
    *,
    weights: np.ndarray | None,
    full_sequence_start: int,
    pseudocount: float = 0.5,
    source: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Vectorised equivalent of the dependency-free runtime profile builder."""

    iterator = iter(sequences)
    try:
        first_raw = next(iterator)
    except StopIteration as exc:
        raise ValueError("the evolutionary alignment is empty") from exc
    first = first_raw.translate(_A2M_DELETE).upper()
    if not first:
        raise ValueError("the evolutionary alignment has no match columns")
    length = len(first)
    counts = np.zeros((length, len(AMINO_ACIDS)), dtype=np.float64)
    gaps = np.zeros(length, dtype=np.float64)
    totals = np.zeros(length, dtype=np.float64)
    lookup = np.full(256, len(AMINO_ACIDS), dtype=np.uint8)
    for index, residue in enumerate(AMINO_ACIDS):
        lookup[ord(residue)] = index
    column_offsets = np.arange(length, dtype=np.int64) * (len(AMINO_ACIDS) + 1)
    chunk_size = max(128, min(4096, 4_000_000 // max(length, 1)))
    pending = [first_raw]
    pending_indices = [0]
    raw_index = 1
    sequence_count = 0
    effective_sequences = 0.0

    def consume(raws: list[str], indices: list[int]) -> None:
        nonlocal sequence_count, effective_sequences
        aligned: list[str] = []
        used_weights: list[float] = []
        for raw, index in zip(raws, indices, strict=True):
            normalized = raw.translate(_A2M_DELETE).upper()
            weight = float(weights[index]) if weights is not None and index < len(weights) else 1.0
            if len(normalized) != length or weight < 0.0 or not math.isfinite(weight):
                continue
            aligned.append(normalized)
            used_weights.append(weight)
        if not aligned:
            return
        matrix = np.frombuffer("".join(aligned).encode("ascii"), dtype=np.uint8).reshape(len(aligned), length)
        codes = lookup[matrix]
        combined = codes.astype(np.int64, copy=False) + column_offsets
        weight_array = np.asarray(used_weights, dtype=np.float64)
        bins = np.bincount(
            combined.ravel(),
            weights=np.repeat(weight_array, length),
            minlength=length * (len(AMINO_ACIDS) + 1),
        ).reshape(length, len(AMINO_ACIDS) + 1)
        counts[:] += bins[:, : len(AMINO_ACIDS)]
        gaps[:] += bins[:, len(AMINO_ACIDS)]
        totals[:] += bins.sum(axis=1)
        sequence_count += len(aligned)
        effective_sequences += float(weight_array.sum())

    for raw in iterator:
        pending.append(raw)
        pending_indices.append(raw_index)
        raw_index += 1
        if len(pending) >= chunk_size:
            consume(pending, pending_indices)
            pending.clear()
            pending_indices.clear()
    consume(pending, pending_indices)

    position_map, query_reference, full_sequence_end = _query_position_map(
        first_raw, full_sequence_start
    )
    positions: dict[str, Any] = {}
    mapped = 0
    for index, target_residue in enumerate(first):
        full_position = position_map.get(index)
        if target_residue not in AMINO_ACIDS or full_position is None:
            continue
        canonical = float(counts[index].sum())
        denominator = canonical + pseudocount
        probabilities = (counts[index] + pseudocount / len(AMINO_ACIDS)) / denominator
        entropy = -float(np.sum(probabilities * np.log(probabilities)))
        positions[str(full_position)] = {
            "reference": target_residue,
            "probabilities": [round(float(value), 8) for value in probabilities],
            "entropy": round(entropy / math.log(len(AMINO_ACIDS)), 8),
            "gap_fraction": round(float(gaps[index] / totals[index]), 8) if totals[index] else 1.0,
            "weighted_canonical_count": round(canonical, 6),
        }
        mapped += 1
    return {
        "schema_version": PROFILE_SCHEMA,
        "amino_acid_order": AMINO_ACIDS,
        "full_sequence_start": int(full_sequence_start),
        "full_sequence_end": full_sequence_end,
        "query_reference_sequence": query_reference,
        "target_match_columns": len(first),
        "mapped_positions": mapped,
        "sequence_count": sequence_count,
        "effective_sequence_count": round(effective_sequences, 6),
        "sequence_coverage": round(mapped / max(len(query_reference), 1), 8),
        "pseudocount": pseudocount,
        "source": dict(source or {}),
        "positions": positions,
    }


def _basename_index(archive: zipfile.ZipFile, suffix: str) -> dict[str, zipfile.ZipInfo]:
    result: dict[str, zipfile.ZipInfo] = {}
    duplicates: set[str] = set()
    for item in archive.infolist():
        if (
            "__MACOSX/" in item.filename
            or "DMS_msa_weights_for_MSA_Transformer/" in item.filename
            or not item.filename.lower().endswith(suffix)
        ):
            continue
        name = Path(item.filename).name
        if name in result:
            duplicates.add(name)
        result[name] = item
    if duplicates:
        raise ValueError(f"duplicate archive basenames: {sorted(duplicates)[:5]}")
    return result


def build(metadata: Path, msa_archive: Path, weights_archive: Path) -> dict[str, Any]:
    with metadata.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row.get("DMS_id") and row.get("MSA_filename")]
    profiles: dict[str, Any] = {}
    assignments: dict[str, str] = {}
    failures: dict[str, str] = {}
    started = time.perf_counter()
    with zipfile.ZipFile(msa_archive) as msa_zip, zipfile.ZipFile(weights_archive) as weight_zip:
        msa_files = _basename_index(msa_zip, ".a2m")
        weight_files = _basename_index(weight_zip, ".npy")
        for number, row in enumerate(rows, start=1):
            assay = str(row["DMS_id"])
            msa_name = Path(str(row["MSA_filename"])).name
            weight_name = Path(str(row.get("weight_file_name") or "")).name
            profile_id = hashlib.sha256(
                f"{msa_name}\0{weight_name}\0{row.get('MSA_start')}\0{row.get('MSA_end')}".encode("utf-8")
            ).hexdigest()[:20]
            if profile_id in profiles:
                assignments[assay] = profile_id
                continue
            msa_info = msa_files.get(msa_name)
            weight_info = weight_files.get(weight_name)
            if msa_info is None:
                failures[assay] = f"missing MSA {msa_name}"
                continue
            try:
                weights = None
                if weight_info is not None:
                    weights = np.load(io.BytesIO(weight_zip.read(weight_info)), allow_pickle=False).astype(np.float64)
                with msa_zip.open(msa_info) as binary, io.TextIOWrapper(binary, encoding="utf-8") as text:
                    profile = _weighted_profile_numpy(
                        iter_a2m_sequences(text),
                        weights=weights,
                        full_sequence_start=int(float(row.get("MSA_start") or 1)),
                        source={
                            "kind": "ProteinGym_v1.3_MSA",
                            "msa_filename": msa_name,
                            "weight_filename": weight_name or None,
                            "theta": float(row["MSA_theta"]) if row.get("MSA_theta") else None,
                            "reported_sequence_count": int(float(row["MSA_num_seqs"])) if row.get("MSA_num_seqs") else None,
                            "reported_effective_sequence_count": float(row["MSA_N_eff"]) if row.get("MSA_N_eff") else None,
                        },
                    )
                target = str(row.get("target_seq") or "").upper()
                start = int(float(row.get("MSA_start") or 1))
                end = int(float(row.get("MSA_end") or (start + profile["mapped_positions"] - 1)))
                expected = target[start - 1 : end]
                observed = str(profile.get("query_reference_sequence") or "")
                profile["reference_check"] = {
                    "expected_length": len(expected),
                    "profile_length": len(observed),
                    "exact_match": expected == observed,
                    "identity": (
                        sum(left == right for left, right in zip(expected, observed))
                        / max(len(expected), len(observed), 1)
                    ),
                }
                profiles[profile_id] = profile
                assignments[assay] = profile_id
            except (OSError, ValueError, zipfile.BadZipFile) as exc:
                failures[assay] = f"{type(exc).__name__}: {exc}"
            if number == 1 or number % 10 == 0 or number == len(rows):
                print(
                    f"profiles {number}/{len(rows)}; built={len(profiles)}; "
                    f"failed={len(failures)}; elapsed={time.perf_counter() - started:.1f}s",
                    flush=True,
                )
    exact = sum(bool(item.get("reference_check", {}).get("exact_match")) for item in profiles.values())
    return {
        "schema_version": "protein-audit-evolution-profile-collection/1.0",
        "source": {
            "metadata": str(metadata),
            "metadata_sha256": hashlib.sha256(metadata.read_bytes()).hexdigest(),
            "msa_archive": str(msa_archive),
            "msa_archive_sha256": hashlib.sha256(msa_archive.read_bytes()).hexdigest(),
            "weights_archive": str(weights_archive),
            "weights_archive_sha256": hashlib.sha256(weights_archive.read_bytes()).hexdigest(),
        },
        "assay_count": len(rows),
        "profile_count": len(profiles),
        "exact_reference_profile_count": exact,
        "failures": failures,
        "assay_profiles": assignments,
        "profiles": profiles,
        "wall_seconds": round(time.perf_counter() - started, 3),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--msa-archive", type=Path, required=True)
    parser.add_argument("--weights-archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = build(args.metadata, args.msa_archive, args.weights_archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.output, "wt", encoding="utf-8", compresslevel=9) as handle:
        json.dump(report, handle, separators=(",", ":"), sort_keys=True)
    print(json.dumps({
        "profiles": report["profile_count"],
        "assays": len(report["assay_profiles"]),
        "failures": len(report["failures"]),
        "exact_reference_profiles": report["exact_reference_profile_count"],
        "wall_seconds": report["wall_seconds"],
        "output_bytes": args.output.stat().st_size,
    }, indent=2))
    return 0 if not report["failures"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
