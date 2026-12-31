"""Disk-backed cheap screening before bounded rich analysis."""

from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import time
from pathlib import Path
from typing import Any, Callable

from .protein_sol import predict_protein_sol
from .sequence import iter_fasta


PREFILTER_PROFILES = ("general", "soluble-production")

# A library is treated as one fixed construct when this fraction of its unique
# sequences share the dominant length and stay close to the consensus.
FIXED_CONSTRUCT_LENGTH_FRACTION = 0.90
FIXED_CONSTRUCT_MINIMUM_IDENTITY = 0.70
CONSENSUS_IDENTITY_SAMPLE = 500
# The modal residue per position converges long before a whole large library is
# read, so the consensus is built from a bounded deterministic sample. This keeps
# consensus cost constant instead of linear in library size.
CONSENSUS_SAMPLE = 20_000

_SOLUBILITY_ORDER = "protein_sol_score IS NULL ASC, protein_sol_score DESC"
_CONSERVATION_ORDER = "conservation_score IS NULL ASC, conservation_score DESC"


def _consensus_sequence(database: sqlite3.Connection, length: int) -> str:
    """Return the per-position modal residue over a bounded deterministic sample."""

    columns: list[dict[str, int]] = [{} for _ in range(length)]
    for (sequence,) in database.execute(
        "SELECT sequence FROM candidates WHERE LENGTH(sequence) = ? "
        "ORDER BY deterministic_key LIMIT ?",
        (length, CONSENSUS_SAMPLE),
    ):
        for position, residue in enumerate(sequence):
            column = columns[position]
            column[residue] = column.get(residue, 0) + 1
    return "".join(
        max(sorted(column), key=column.__getitem__) if column else "X" for column in columns
    )


def _conservation_score(sequence: str, consensus: str) -> float:
    """Return the summed BLOSUM62 penalty for departing from the consensus.

    Zero for the consensus itself and increasingly negative for substitutions
    that BLOSUM62 considers unlikely, so a plain DESC sort puts the most
    conservative candidates first.
    """

    from .first_plate import _BLOSUM62

    total = 0
    for residue, reference in zip(sequence, consensus):
        if residue == reference:
            continue
        pair = _BLOSUM62.get((reference, residue))
        identity = _BLOSUM62.get((reference, reference))
        total += (pair - identity) if pair is not None and identity is not None else -4
    return float(total)


def _exploitation_score(
    database: sqlite3.Connection, profile: str, length_counts: dict[int, int]
) -> dict[str, Any]:
    """Choose the cheap score that ranks the exploitation slots, or decline to.

    Ranking a raw library by a solubility prior is only defensible when soluble
    production is the endpoint.  Measured on five public mutation landscapes, a
    solubility-ranked shortlist retained fewer of the eventual best candidates
    than a hash-ordered one did, so for a general campaign this either finds an
    on-endpoint conservation score or declines to exploit at all.
    """

    if profile == "soluble-production":
        return {
            "order_by": _SOLUBILITY_ORDER,
            "score": "protein_sol",
            "reason": "soluble production is the declared endpoint, so the solubility prescreen is on-endpoint",
        }
    total = sum(length_counts.values())
    if not total:
        return {"order_by": None, "score": None, "reason": "no sequences were read"}
    dominant_length, dominant_count = max(length_counts.items(), key=lambda item: (item[1], -item[0]))
    length_fraction = dominant_count / total
    if length_fraction < FIXED_CONSTRUCT_LENGTH_FRACTION:
        return {
            "order_by": None,
            "score": None,
            "reason": (
                f"library is not one fixed construct ({length_fraction:.1%} share the dominant "
                f"length, below {FIXED_CONSTRUCT_LENGTH_FRACTION:.0%}), so no consensus-relative "
                "score is defined and no cheap on-endpoint score is available"
            ),
            "dominant_length_fraction": round(length_fraction, 6),
        }
    consensus = _consensus_sequence(database, dominant_length)
    sampled = [
        str(row[0])
        for row in database.execute(
            "SELECT sequence FROM candidates WHERE LENGTH(sequence) = ? "
            "ORDER BY deterministic_key LIMIT ?",
            (dominant_length, CONSENSUS_IDENTITY_SAMPLE),
        )
    ]
    identity = (
        sum(
            sum(a == b for a, b in zip(sequence, consensus)) / max(dominant_length, 1)
            for sequence in sampled
        )
        / len(sampled)
        if sampled else 0.0
    )
    if identity < FIXED_CONSTRUCT_MINIMUM_IDENTITY:
        return {
            "order_by": None,
            "score": None,
            "reason": (
                f"sequences of the dominant length average {identity:.1%} identity to their "
                f"consensus, below {FIXED_CONSTRUCT_MINIMUM_IDENTITY:.0%}, so the library is a "
                "diverse collection rather than one mutated construct"
            ),
            "mean_identity_to_consensus": round(identity, 6),
        }
    database.executemany(
        "UPDATE candidates SET conservation_score = ? WHERE sequence_number = ?",
        (
            (_conservation_score(str(sequence), consensus), int(number))
            for number, sequence in database.execute(
                "SELECT sequence_number, sequence FROM candidates WHERE LENGTH(sequence) = ?",
                (dominant_length,),
            )
        ),
    )
    database.commit()
    return {
        "order_by": _CONSERVATION_ORDER,
        "score": "consensus_conservation_blosum62",
        "reason": (
            "library is one fixed construct, so consensus-relative BLOSUM62 conservation is "
            "available and is on-endpoint for mutation-tolerance campaigns"
        ),
        "dominant_length": dominant_length,
        "dominant_length_fraction": round(length_fraction, 6),
        "mean_identity_to_consensus": round(identity, 6),
        "consensus_sha256": hashlib.sha256(consensus.encode("ascii")).hexdigest(),
    }


def prefilter_fasta(
    input_path: str | Path,
    output_fasta: str | Path,
    *,
    shortlist_size: int,
    profile: str = "general",
    allow_ambiguous: bool = False,
    progress: Callable[[int, str], None] | None = None,
    progress_every: int = 100_000,
) -> dict[str, Any]:
    """Stream a raw library into an auditable bounded shortlist.

    The score is never reported as purchase success.  Source coverage prevents
    one run from dominating, and deterministic exploration retains candidates
    independent of any prescreen.

    The exploitation score depends on the profile and the library: the published
    Protein-Sol prescreen when soluble production is the declared endpoint,
    consensus-relative BLOSUM62 conservation for a fixed-construct library, and
    no exploitation at all when neither applies. See ``_exploitation_score``.
    """

    if shortlist_size < 1:
        raise ValueError("shortlist size must be positive")
    if profile not in PREFILTER_PROFILES:
        raise ValueError("unknown prefilter profile")
    source = Path(input_path)
    destination = Path(output_fasta)
    destination.parent.mkdir(parents=True, exist_ok=True)
    database_path = destination.with_suffix(destination.suffix + ".prefilter.sqlite3")
    if database_path.exists():
        database_path.unlink()
    started = time.perf_counter()
    database = sqlite3.connect(database_path)
    database.execute("PRAGMA journal_mode=WAL")
    database.execute("PRAGMA synchronous=NORMAL")
    database.execute(
        """
        CREATE TABLE candidates (
            sequence_number INTEGER PRIMARY KEY, sequence_id TEXT UNIQUE NOT NULL,
            description TEXT NOT NULL, sequence TEXT NOT NULL,
            sequence_sha256 TEXT UNIQUE NOT NULL, source_id TEXT NOT NULL,
            protein_sol_score REAL, deterministic_key TEXT NOT NULL,
            conservation_score REAL
        )
        """
    )
    input_count = unique_count = residues = exact_duplicates = 0
    length_counts: dict[int, int] = {}
    scores_solubility = profile == "soluble-production"
    try:
        for record in iter_fasta(source, allow_ambiguous=allow_ambiguous, check_duplicates=True):
            input_count += 1
            residues += len(record.sequence)
            length_counts[len(record.sequence)] = length_counts.get(len(record.sequence), 0) + 1
            digest = hashlib.sha256(record.sequence.encode("ascii")).hexdigest()
            source_id = record.identifier.partition("::")[0] if "::" in record.identifier else "unassigned"
            if scores_solubility:
                try:
                    solubility = float(predict_protein_sol(record.sequence)["scaled_score_0_to_1"])
                except ValueError:
                    solubility = None
            else:
                # Only the soluble-production profile ranks on this score, and the
                # prefilter database is discarded at the end of the run, so for
                # every other profile computing it is pure cost. It was over half
                # of prefilter wall time.
                solubility = None
            deterministic = hashlib.blake2b(
                f"protein-audit-prefilter-v1\0{record.identifier}\0{digest}".encode("utf-8"),
                digest_size=16,
            ).hexdigest()
            try:
                database.execute(
                    "INSERT INTO candidates VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL)",
                    (input_count, record.identifier, record.description, record.sequence, digest, source_id, solubility, deterministic),
                )
                unique_count += 1
            except sqlite3.IntegrityError:
                exact_duplicates += 1
            if input_count % 10_000 == 0:
                database.commit()
            if progress and progress_every and input_count % progress_every == 0:
                progress(input_count, record.identifier)
        database.commit()
        exploitation = _exploitation_score(database, profile, length_counts)
        target = min(shortlist_size, unique_count)
        exploitation_fraction, source_fraction = (
            (0.70, 0.20) if profile == "soluble-production" else (0.50, 0.25)
        )
        if exploitation["order_by"] is None:
            # No cheap score is on-endpoint for this profile and library. An
            # off-endpoint score is worse than an unbiased sample here: ranking a
            # raw library by a solubility prior retains fewer of the eventual
            # best candidates than a hash does. Spend the slots on exploration
            # instead of pretending to exploit.
            exploitation_fraction = 0.0
        exploitation_target = min(target, int(round(target * exploitation_fraction)))
        source_target = min(target - exploitation_target, int(round(target * source_fraction)))
        coverage_order = exploitation["order_by"] or "deterministic_key"
        database.execute("CREATE TABLE selected (sequence_number INTEGER PRIMARY KEY, role TEXT NOT NULL)")
        if exploitation_target:
            database.execute(
                f"""
                INSERT INTO selected
                SELECT sequence_number, 'cheap-exploitation' FROM candidates
                ORDER BY {exploitation['order_by']}, deterministic_key
                LIMIT ?
                """,
                (exploitation_target,),
            )
        sources = int(database.execute("SELECT COUNT(DISTINCT source_id) FROM candidates").fetchone()[0])
        quota = math.ceil(source_target / max(sources, 1)) if source_target else 0
        if quota:
            database.execute(
                f"""
                INSERT OR IGNORE INTO selected
                SELECT sequence_number, 'source-coverage' FROM (
                    SELECT sequence_number, source_id,
                           ROW_NUMBER() OVER (
                               PARTITION BY source_id
                               ORDER BY {coverage_order}, deterministic_key
                           ) AS source_rank
                    FROM candidates
                ) WHERE source_rank <= ? LIMIT ?
                """,
                (quota, exploitation_target + source_target),
            )
        selected_count = int(database.execute("SELECT COUNT(*) FROM selected").fetchone()[0])
        remaining = target - selected_count
        if remaining:
            database.execute(
                """
                INSERT OR IGNORE INTO selected
                SELECT c.sequence_number, 'deterministic-exploration'
                FROM candidates c LEFT JOIN selected s USING (sequence_number)
                WHERE s.sequence_number IS NULL ORDER BY c.deterministic_key LIMIT ?
                """,
                (remaining,),
            )
        selected_count = int(database.execute("SELECT COUNT(*) FROM selected").fetchone()[0])
        if selected_count < target:
            database.execute(
                f"""
                INSERT OR IGNORE INTO selected
                SELECT c.sequence_number, 'ranked-backfill'
                FROM candidates c LEFT JOIN selected s USING (sequence_number)
                WHERE s.sequence_number IS NULL
                ORDER BY {coverage_order.replace('sequence_number', 'c.sequence_number')}, c.deterministic_key
                LIMIT ?
                """,
                (target - selected_count,),
            )
        role_counts = {
            str(role): int(count)
            for role, count in database.execute("SELECT role, COUNT(*) FROM selected GROUP BY role")
        }
        with destination.open("w", encoding="utf-8", newline="\n") as handle:
            for row in database.execute(
                """
                SELECT c.sequence_id, c.description, c.sequence, s.role
                FROM selected s JOIN candidates c USING (sequence_number)
                ORDER BY c.sequence_number
                """
            ):
                handle.write(f">{row[0]} prefilter_role={row[3]} {row[1]}\n")
                sequence = str(row[2])
                for start in range(0, len(sequence), 80):
                    handle.write(sequence[start : start + 80] + "\n")
    finally:
        database.close()
        for candidate in (database_path, Path(str(database_path) + "-wal"), Path(str(database_path) + "-shm")):
            if candidate.exists():
                candidate.unlink()
    report = {
        "schema_version": "protein-audit-hierarchical-prefilter/1.0",
        "profile": profile,
        "input_candidates": input_count,
        "input_residues": residues,
        "unique_sequences": unique_count,
        "exact_duplicate_sequences_removed": exact_duplicates,
        "rich_shortlist_candidates": sum(role_counts.values()),
        "role_counts": role_counts,
        "exploitation_score": exploitation,
        "wall_seconds": round(time.perf_counter() - started, 3),
        "output_bytes": destination.stat().st_size,
        "claim_limit": "cheap prescreen portfolio, not predicted success; full scientific ranking occurs only after rich analysis",
        "missing_evidence_policy": "structure, family, MSA and function evidence are not required at this stage",
    }
    return report
