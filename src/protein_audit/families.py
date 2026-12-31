"""Disk-backed sequence-family assignment for purchase campaigns."""

from __future__ import annotations

import csv
import sqlite3
from pathlib import Path
from typing import Any

from .sequence import scalable_sequence_identity, sequence_sketch


FAMILY_METHOD = "greedy representative clustering with bottom-k candidate index and verified sequence similarity"
FAMILY_BUCKET_HASHES = 8
FAMILY_CANDIDATE_LIMIT = 200


def _family_id(sequence_sha256: str) -> str:
    return "SF-" + sequence_sha256[:16].upper()


def _bucket_keys(sequence: str, sketch: tuple[int, ...]) -> tuple[str, ...]:
    keys = [f"H:{value}" for value in sketch[:FAMILY_BUCKET_HASHES]]
    if len(sequence) < 40:
        keys.append(f"SHORT_LENGTH:{len(sequence)}")
    return tuple(keys)


def assign_sequence_families(
    database: sqlite3.Connection,
    *,
    identity_threshold: float = 0.50,
    candidate_limit: int = FAMILY_CANDIDATE_LIMIT,
) -> dict[str, Any]:
    """Assign every candidate to a deterministic sequence family.

    The inverted sketch index is only a candidate generator. Every accepted
    assignment is checked with the package's exact-or-bounded sequence similarity
    path and records that method next to the assignment.
    """
    if not 0.0 <= identity_threshold <= 1.0:
        raise ValueError("family identity threshold must be between zero and one")
    if candidate_limit < 1:
        raise ValueError("family candidate limit must be positive")
    database.row_factory = sqlite3.Row
    for table in ("sequence_family_assignments", "sequence_family_representatives", "sequence_family_buckets"):
        database.execute(f"DROP TABLE IF EXISTS {table}")
    database.execute(
        """
        CREATE TABLE sequence_family_assignments (
            sequence_id TEXT PRIMARY KEY,
            sequence_family_id TEXT NOT NULL,
            family_representative_id TEXT NOT NULL,
            family_identity_to_representative REAL NOT NULL,
            family_assignment_method TEXT NOT NULL,
            family_size INTEGER NOT NULL DEFAULT 1
        )
        """
    )
    database.execute(
        """
        CREATE TABLE sequence_family_representatives (
            sequence_family_id TEXT PRIMARY KEY,
            sequence_id TEXT UNIQUE NOT NULL,
            sequence TEXT NOT NULL,
            sequence_length INTEGER NOT NULL
        )
        """
    )
    database.execute(
        """
        CREATE TABLE sequence_family_buckets (
            sketch_hash TEXT NOT NULL,
            sequence_family_id TEXT NOT NULL,
            PRIMARY KEY (sketch_hash, sequence_family_id)
        )
        """
    )
    database.execute("CREATE INDEX sequence_family_bucket_lookup ON sequence_family_buckets(sketch_hash)")

    assignment_methods: dict[str, int] = {}
    family_count = 0
    for row in database.execute(
        "SELECT sequence_id, sequence, sequence_length, sequence_sha256 FROM candidates ORDER BY sequence_number"
    ):
        sequence = str(row["sequence"])
        sketch = sequence_sketch(sequence)
        bucket_hashes = _bucket_keys(sequence, sketch)
        candidates: list[sqlite3.Row] = []
        if bucket_hashes:
            placeholders = ",".join("?" for _ in bucket_hashes)
            candidates = list(database.execute(
                f"""
                SELECT b.sequence_family_id, COUNT(*) AS shared_buckets,
                       r.sequence_id, r.sequence, r.sequence_length
                FROM sequence_family_buckets b
                JOIN sequence_family_representatives r USING (sequence_family_id)
                WHERE b.sketch_hash IN ({placeholders})
                GROUP BY b.sequence_family_id
                ORDER BY shared_buckets DESC, b.sequence_family_id
                LIMIT ?
                """,
                (*bucket_hashes, candidate_limit),
            ))
        best: tuple[float, str, str, str] | None = None
        for candidate in candidates:
            length_ratio = min(len(sequence), int(candidate["sequence_length"])) / max(
                len(sequence), int(candidate["sequence_length"]), 1
            )
            if length_ratio < identity_threshold:
                continue
            identity, method = scalable_sequence_identity(sequence, str(candidate["sequence"]))
            if identity < identity_threshold:
                continue
            proposal = (
                identity,
                str(candidate["sequence_family_id"]),
                str(candidate["sequence_id"]),
                method,
            )
            if best is None or proposal[0] > best[0] or (
                proposal[0] == best[0] and proposal[1] < best[1]
            ):
                best = proposal
        if best is None:
            family_id = _family_id(str(row["sequence_sha256"]))
            collision = database.execute(
                "SELECT sequence FROM sequence_family_representatives WHERE sequence_family_id = ?",
                (family_id,),
            ).fetchone()
            if collision is not None and str(collision["sequence"]) != sequence:
                family_id = "SF-" + str(row["sequence_sha256"]).upper()
            representative_id = str(row["sequence_id"])
            identity = 1.0
            method = "new_family_representative"
            database.execute(
                "INSERT INTO sequence_family_representatives VALUES (?, ?, ?, ?)",
                (family_id, representative_id, sequence, len(sequence)),
            )
            database.executemany(
                "INSERT OR IGNORE INTO sequence_family_buckets VALUES (?, ?)",
                ((value, family_id) for value in bucket_hashes),
            )
            family_count += 1
        else:
            identity, family_id, representative_id, method = best
        database.execute(
            "INSERT INTO sequence_family_assignments VALUES (?, ?, ?, ?, ?, 1)",
            (str(row["sequence_id"]), family_id, representative_id, round(identity, 6), method),
        )
        assignment_methods[method] = assignment_methods.get(method, 0) + 1
    database.execute(
        """
        WITH sizes AS (
            SELECT sequence_family_id, COUNT(*) AS family_size
            FROM sequence_family_assignments GROUP BY sequence_family_id
        )
        UPDATE sequence_family_assignments
        SET family_size = (
            SELECT family_size FROM sizes
            WHERE sizes.sequence_family_id = sequence_family_assignments.sequence_family_id
        )
        """
    )
    database.execute("CREATE INDEX sequence_family_assignment_family ON sequence_family_assignments(sequence_family_id)")
    database.commit()
    sizes = [
        int(row[0]) for row in database.execute(
            "SELECT COUNT(*) FROM sequence_family_assignments GROUP BY sequence_family_id"
        )
    ]
    return {
        "status": "complete",
        "method": FAMILY_METHOD,
        "identity_threshold": identity_threshold,
        "candidate_limit": candidate_limit,
        "family_count": family_count,
        "singleton_family_count": sum(size == 1 for size in sizes),
        "largest_family_size": max(sizes, default=0),
        "mean_family_size": (sum(sizes) / len(sizes)) if sizes else 0.0,
        "assignment_method_counts": dict(sorted(assignment_methods.items())),
        "claim_limit": (
            "sequence-similarity campaign clusters; not curated evolutionary families, Pfam calls or proof of shared function"
        ),
    }


def write_family_summary(database: sqlite3.Connection, path: Path) -> None:
    """Write one auditable row per assigned sequence family."""
    database.row_factory = sqlite3.Row
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "sequence_family_id", "family_size", "family_representative_id",
            "representative_length", "best_campaign_rank", "selected_count",
        ])
        writer.writeheader()
        for row in database.execute(
            """
            SELECT a.sequence_family_id, MAX(a.family_size) AS family_size,
                   MAX(a.family_representative_id) AS family_representative_id,
                   MAX(r.sequence_length) AS representative_length,
                   MIN(k.campaign_rank) AS best_campaign_rank,
                   SUM(COALESCE(k.plate_selected, 0)) AS selected_count
            FROM sequence_family_assignments a
            JOIN sequence_family_representatives r USING (sequence_family_id)
            LEFT JOIN ranking k USING (sequence_id)
            GROUP BY a.sequence_family_id
            ORDER BY best_campaign_rank, a.sequence_family_id
            """
        ):
            writer.writerow(dict(row))
