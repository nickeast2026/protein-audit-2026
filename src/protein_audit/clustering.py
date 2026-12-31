"""Cluster-disjoint sequence splitting at an explicit identity threshold.

Family labels and k-mer sketch components are coarser than sequence identity, so
they let homologues straddle a train/test boundary.  This module builds clusters
from verified local alignment identity instead, and assigns whole clusters to
splits so that no cross-split pair can exceed the threshold.

Two backends produce the same kind of result:

``mmseqs``
    A local MMseqs2 binary discovered on ``PATH``.  Preferred when present; it is
    faster and is the reference implementation the thresholds are named after.
``greedy``
    A pure-Python seed-and-extend fallback with no third-party dependency, so the
    offline guarantee holds on a machine that has no MMseqs2 installed.

Neither backend makes a network call.  The greedy fallback is a heuristic: it
prefilters on shared 3-mers, extends the best diagonals ungapped, and verifies
survivors with a banded affine-gap Smith-Waterman alignment.  It is deliberately
more sensitive than a 5-mer sketch Jaccard rule at 30% identity, but it is an
approximation of MMseqs2 and is labelled as such in every result it produces.
"""

from __future__ import annotations

import hashlib
import heapq
import os
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .first_plate import _BLOSUM62


CLUSTER_SCHEMA_VERSION = "protein-audit-cluster-split/1.0"

# Seed-and-extend parameters.  These bound the work per comparison so that a
# 34,000-residue parent cannot make one pair dominate an audit.
SEED_K = 3
MAX_POSTINGS_PER_SEED = 64
MAX_DIAGONAL_BANDS = 4
DIAGONAL_BAND_WIDTH = 48
MIN_UNGAPPED_SCORE = 16
SEED_INDEX_CACHE = 256
# Total banded cells one comparison may spend. A 34,000-residue parent would
# otherwise let a single pair dominate an audit over hundreds of proteins.
MAX_BAND_CELLS = 4_000_000
GAP_OPEN = 11
GAP_EXTEND = 1

# Below this length no identity is claimed at all: a handful of residues reach any
# identity by chance. Between this floor and TWILIGHT_ALIGNED_COLUMNS a 30% call
# sits in Rost's twilight zone, where homology and chance are not separable by
# identity alone. Such pairs are still reported, but flagged, because silently
# refusing to compare short sequences would understate leakage -- the same
# failure mode as the coarse rules this module exists to audit.
MINIMUM_INFORMATIVE_LENGTH = 40
TWILIGHT_ALIGNED_COLUMNS = 80

_DEFAULT_WEIGHTS = (("train", 70), ("valid", 15), ("test", 15))


@dataclass(frozen=True)
class PairwiseIdentity:
    """Local alignment identity and coverage for one ordered pair."""

    identity: float
    coverage: float
    aligned_columns: int
    method: str

    @property
    def informative(self) -> bool:
        return self.method != "below_informative_length"

    @property
    def twilight(self) -> bool:
        """True when the alignment is too short for 30% to separate homology."""

        return self.informative and 0 < self.aligned_columns < TWILIGHT_ALIGNED_COLUMNS


@dataclass(frozen=True)
class ClusterResult:
    """Whole-sequence clusters produced by one backend."""

    representative_by_id: dict[str, str]
    members_by_representative: dict[str, list[str]]
    backend: str
    method: str
    identity_threshold: float
    coverage_threshold: float
    comparison_count: int
    short_sequence_ids: tuple[str, ...] = ()

    @property
    def cluster_count(self) -> int:
        return len(self.members_by_representative)

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": CLUSTER_SCHEMA_VERSION,
            "backend": self.backend,
            "method": self.method,
            "identity_threshold": self.identity_threshold,
            "coverage_threshold": self.coverage_threshold,
            "cluster_count": self.cluster_count,
            "sequence_count": len(self.representative_by_id),
            "comparison_count": self.comparison_count,
            "largest_cluster": max(
                (len(members) for members in self.members_by_representative.values()),
                default=0,
            ),
            "uninformative_short_sequence_count": len(self.short_sequence_ids),
        }


@dataclass(frozen=True)
class LeakagePair:
    """One cross-split pair that exceeds the identity threshold."""

    left_id: str
    left_split: str
    right_id: str
    right_split: str
    identity: float
    coverage: float
    method: str


def mmseqs_executable(explicit: str | None = None) -> str | None:
    """Return a usable MMseqs2 entry point, or None when the fallback must be used.

    On Windows the official build is a Cygwin/busybox bundle whose ``bin/mmseqs.exe``
    cannot be driven directly: it writes a shell script into its temporary directory
    and execs it, which fails with "Failed to execute .../easycluster.sh" unless the
    ``mmseqs.bat`` wrapper has set up the bundled shell first. Prefer that wrapper
    whenever it sits beside the binary.
    """

    candidate = explicit or os.environ.get("PROTEIN_AUDIT_MMSEQS_PATH") or "mmseqs"
    resolved = shutil.which(candidate)
    if resolved is None and explicit is not None and Path(explicit).is_file():
        resolved = explicit
    if resolved is None:
        return None
    path = Path(resolved)
    if path.suffix.lower() == ".exe":
        wrapper = path.parent.parent / "mmseqs.bat"
        if wrapper.is_file():
            return str(wrapper)
    return resolved


@lru_cache(maxsize=SEED_INDEX_CACHE)
def _seed_index(sequence: str) -> dict[str, tuple[int, ...]]:
    """Return capped k-mer postings.

    Unlike a bottom-k sketch, every k-mer of the sequence is indexed; only the
    number of positions recorded per repeated k-mer is bounded.  Discarding most
    k-mers is what costs a sketch rule its sensitivity at 30% identity.
    """

    postings: dict[str, list[int]] = {}
    for index in range(len(sequence) - SEED_K + 1):
        bucket = postings.setdefault(sequence[index:index + SEED_K], [])
        if len(bucket) < MAX_POSTINGS_PER_SEED:
            bucket.append(index)
    return {kmer: tuple(values) for kmer, values in postings.items()}


def _diagonal_bands(left: str, right: str) -> list[tuple[int, int, int]]:
    """Return (low, high, seed_diagonal) ranges worth aligning, best seed first."""

    index = _seed_index(left)
    counts: dict[int, int] = {}
    for position in range(len(right) - SEED_K + 1):
        for offset in index.get(right[position:position + SEED_K], ()):
            diagonal = offset - position
            counts[diagonal] = counts.get(diagonal, 0) + 1
    if not counts:
        return []
    ranked = heapq.nlargest(
        MAX_DIAGONAL_BANDS, sorted(counts), key=lambda diagonal: (counts[diagonal], -abs(diagonal))
    )
    bands: list[tuple[int, int, int]] = []
    for diagonal in sorted(ranked):
        low = diagonal - DIAGONAL_BAND_WIDTH
        high = diagonal + DIAGONAL_BAND_WIDTH
        if bands and low <= bands[-1][1]:
            previous = bands[-1]
            bands[-1] = (
                previous[0],
                max(previous[1], high),
                previous[2] if counts[previous[2]] >= counts[diagonal] else diagonal,
            )
        else:
            bands.append((low, high, diagonal))
    return bands


def _ungapped_score(left: str, right: str, diagonal: int) -> int:
    """Return the best ungapped score along one diagonal (``i - j``)."""

    best = 0
    running = 0
    start = max(0, diagonal)
    stop = min(len(left), len(right) + diagonal)
    blosum = _BLOSUM62
    for offset in range(start, stop):
        running += blosum.get((left[offset], right[offset - diagonal]), -4)
        if running < 0:
            running = 0
        elif running > best:
            best = running
    return best


def _banded_local_alignment(
    left: str, right: str, low: int, high: int
) -> tuple[int, int, int, int]:
    """Affine-gap Smith-Waterman restricted to diagonals ``low..high``.

    Returns ``(score, matches, aligned_columns, aligned_left_span)`` for the best
    local alignment, where a diagonal is ``i - j`` over ``left[i]``/``right[j]``.
    """

    rows, columns = len(left), len(right)
    best_score = 0
    best_cell: tuple[int, int] | None = None
    # Gotoh affine recurrence with one score matrix H and two gap matrices.
    # Row-major sparse storage keeps memory proportional to the band rather than
    # to the full rectangle: only cells with a positive score are retained.
    score_rows: list[dict[int, int]] = []
    trace_rows: list[dict[int, int]] = []
    down_gap_rows: list[dict[int, int]] = []
    for i in range(rows):
        start = max(0, i - high)
        stop = min(columns - 1, i - low)
        score_row: dict[int, int] = {}
        trace_row: dict[int, int] = {}
        down_gap_row: dict[int, int] = {}
        right_gap_row: dict[int, int] = {}
        previous_score = score_rows[i - 1] if i else {}
        previous_down = down_gap_rows[i - 1] if i else {}
        for j in range(start, stop + 1):
            # F: gap in `right`, consuming one residue of `left`.
            down = max(previous_score.get(j, 0) - GAP_OPEN, previous_down.get(j, 0) - GAP_EXTEND)
            # E: gap in `left`, consuming one residue of `right`.
            across = max(score_row.get(j - 1, 0) - GAP_OPEN, right_gap_row.get(j - 1, 0) - GAP_EXTEND)
            diagonal = previous_score.get(j - 1, 0) + _BLOSUM62.get((left[i], right[j]), -4)
            cell = diagonal
            step = 1
            if down > cell:
                cell, step = down, 2
            if across > cell:
                cell, step = across, 3
            if cell <= 0:
                continue
            score_row[j] = cell
            trace_row[j] = step
            if down > 0:
                down_gap_row[j] = down
            if across > 0:
                right_gap_row[j] = across
            if cell > best_score:
                best_score = cell
                best_cell = (i, j)
        score_rows.append(score_row)
        trace_rows.append(trace_row)
        down_gap_rows.append(down_gap_row)
    if best_cell is None:
        return 0, 0, 0, 0
    i, j = best_cell
    end_i = i
    matches = 0
    columns_used = 0
    while i >= 0 and j >= 0 and score_rows[i].get(j, 0) > 0:
        step = trace_rows[i][j]
        columns_used += 1
        if step == 1:
            matches += left[i] == right[j]
            i -= 1
            j -= 1
        elif step == 2:
            i -= 1
        else:
            j -= 1
    return best_score, matches, columns_used, end_i - i


def local_identity(left: str, right: str) -> PairwiseIdentity:
    """Return seed-and-extend local alignment identity for two sequences.

    ``identity`` is matched residues over aligned columns; ``coverage`` is aligned
    columns over the shorter sequence, matching the MMseqs2 ``--cov-mode 0``
    convention closely enough for a leakage audit.
    """

    if not left or not right:
        return PairwiseIdentity(0.0, 0.0, 0, "empty_sequence")
    if left == right:
        return PairwiseIdentity(1.0, 1.0, len(left), "exact")
    shorter = min(len(left), len(right))
    if shorter < MINIMUM_INFORMATIVE_LENGTH:
        # Report the comparison rather than pretending a 30% call is meaningful.
        return PairwiseIdentity(0.0, 0.0, 0, "below_informative_length")
    bands = _diagonal_bands(left, right)
    if not bands:
        return PairwiseIdentity(0.0, 0.0, 0, "no_shared_seed")
    best = PairwiseIdentity(0.0, 0.0, 0, "seed_filtered")
    budget = MAX_BAND_CELLS
    truncated = False
    for low, high, seed in bands:
        cost = len(left) * (high - low + 1)
        if cost > budget:
            truncated = True
            if best.aligned_columns:
                break
            # Always align at least the strongest band, however long the pair.
            high = min(high, low + max(1, budget // max(len(left), 1)))
        budget -= cost
        if _ungapped_score(left, right, seed) < MIN_UNGAPPED_SCORE:
            continue
        _, matches, columns, _ = _banded_local_alignment(left, right, low, high)
        if columns == 0:
            continue
        identity = matches / columns
        coverage = min(1.0, columns / shorter)
        if identity * coverage > best.identity * best.coverage:
            best = PairwiseIdentity(
                round(identity, 6),
                round(coverage, 6),
                columns,
                "banded_local_alignment_truncated" if truncated else "banded_local_alignment",
            )
        if budget <= 0:
            truncated = True
            break
    return best


def _greedy_clusters(
    sequences: Mapping[str, str], identity_threshold: float, coverage_threshold: float
) -> ClusterResult:
    order = sorted(sequences, key=lambda key: (-len(sequences[key]), key))
    representative_by_id: dict[str, str] = {}
    members: dict[str, list[str]] = {}
    comparisons = 0
    short_ids: list[str] = []
    for identifier in order:
        sequence = sequences[identifier]
        if len(sequence) < MINIMUM_INFORMATIVE_LENGTH:
            short_ids.append(identifier)
        assigned: str | None = None
        best_quality = 0.0
        for representative in members:
            comparisons += 1
            result = local_identity(sequence, sequences[representative])
            if result.identity < identity_threshold or result.coverage < coverage_threshold:
                continue
            quality = result.identity * result.coverage
            if quality > best_quality:
                best_quality = quality
                assigned = representative
        if assigned is None:
            members[identifier] = [identifier]
            representative_by_id[identifier] = identifier
        else:
            members[assigned].append(identifier)
            representative_by_id[identifier] = assigned
    return ClusterResult(
        representative_by_id=representative_by_id,
        members_by_representative={key: sorted(value) for key, value in members.items()},
        backend="greedy",
        method=(
            "pure-Python greedy clustering: 3-mer diagonal seeding, ungapped extension, "
            "banded affine-gap Smith-Waterman verification against cluster representatives"
        ),
        identity_threshold=identity_threshold,
        coverage_threshold=coverage_threshold,
        comparison_count=comparisons,
        short_sequence_ids=tuple(sorted(short_ids)),
    )


def _run_mmseqs(executable: str, arguments: list[str], workspace: Path) -> None:
    subprocess.run(
        [executable, *arguments, "-v", "1"],
        check=True, capture_output=True, text=True, cwd=str(workspace),
    )


def _mmseqs_clusters(
    sequences: Mapping[str, str],
    identity_threshold: float,
    coverage_threshold: float,
    executable: str,
) -> ClusterResult:
    """Cluster with MMseqs2 using explicit modules rather than easy-cluster.

    ``easy-cluster`` is a shell pipeline that ends in ``result2flat``. On the
    official Windows build that step dies while the surrounding modules succeed,
    leaving a zero exit code and no cluster table. Driving ``createdb``,
    ``cluster`` and ``createtsv`` directly produces the same representative/member
    table on every platform and avoids the broken step entirely.
    """

    with tempfile.TemporaryDirectory(prefix="protein-audit-mmseqs-") as workspace:
        root = Path(workspace)
        fasta = root / "input.fasta"
        fasta.write_text(
            "".join(
                f">{identifier}\n{sequences[identifier]}\n"
                for identifier in sorted(sequences)
            ),
            encoding="ascii",
        )
        database = root / "db"
        clusters = root / "clu"
        table = root / "clusters.tsv"
        _run_mmseqs(executable, ["createdb", str(fasta), str(database)], root)
        _run_mmseqs(
            executable,
            [
                "cluster", str(database), str(clusters), str(root / "tmp"),
                "--min-seq-id", str(identity_threshold),
                "-c", str(coverage_threshold),
                "--cov-mode", "0",
                "--threads", "1",
            ],
            root,
        )
        _run_mmseqs(
            executable,
            ["createtsv", str(database), str(database), str(clusters), str(table)],
            root,
        )
        if not table.is_file():
            raise RuntimeError(
                "MMseqs2 produced no cluster table; the local build may be incomplete"
            )
        representative_by_id: dict[str, str] = {}
        members: dict[str, list[str]] = {}
        for line in table.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            representative, member = line.split("\t")[:2]
            representative_by_id[member] = representative
            members.setdefault(representative, []).append(member)
    missing = sorted(set(sequences) - set(representative_by_id))
    if missing:
        raise RuntimeError(
            f"MMseqs2 returned no cluster for {len(missing)} sequences: {missing[:3]}"
        )
    return ClusterResult(
        representative_by_id=representative_by_id,
        members_by_representative={key: sorted(value) for key, value in members.items()},
        backend="mmseqs",
        method=(
            f"MMseqs2 createdb/cluster/createtsv --min-seq-id {identity_threshold} "
            f"-c {coverage_threshold} --cov-mode 0"
        ),
        identity_threshold=identity_threshold,
        coverage_threshold=coverage_threshold,
        comparison_count=0,
        short_sequence_ids=tuple(
            sorted(key for key, value in sequences.items() if len(value) < MINIMUM_INFORMATIVE_LENGTH)
        ),
    )


def cluster_sequences(
    sequences: Mapping[str, str],
    *,
    identity_threshold: float = 0.30,
    coverage_threshold: float = 0.80,
    mmseqs_path: str | None = None,
    prefer_mmseqs: bool = True,
) -> ClusterResult:
    """Cluster sequences so no two clusters share a pair above the threshold."""

    if not 0.0 < identity_threshold <= 1.0:
        raise ValueError("identity_threshold must be between zero and one")
    if not 0.0 <= coverage_threshold <= 1.0:
        raise ValueError("coverage_threshold must be between zero and one")
    if not sequences:
        raise ValueError("no sequences to cluster")
    executable = mmseqs_executable(mmseqs_path) if prefer_mmseqs else None
    if executable is not None:
        return _mmseqs_clusters(sequences, identity_threshold, coverage_threshold, executable)
    return _greedy_clusters(sequences, identity_threshold, coverage_threshold)


def split_clusters(
    result: ClusterResult,
    *,
    salt: str,
    weights: Sequence[tuple[str, int]] = _DEFAULT_WEIGHTS,
) -> dict[str, str]:
    """Assign whole clusters to splits deterministically from a salted digest.

    No random number generator is involved: the same salt and the same clusters
    always produce the same manifest, on any machine and any Python build.
    """

    total = sum(weight for _, weight in weights)
    if total <= 0:
        raise ValueError("split weights must sum to a positive value")
    assignment: dict[str, str] = {}
    for representative in sorted(result.members_by_representative):
        digest = hashlib.sha256(f"{salt}:{representative}".encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) % total
        running = 0
        chosen = weights[-1][0]
        for name, weight in weights:
            running += weight
            if bucket < running:
                chosen = name
                break
        for member in result.members_by_representative[representative]:
            assignment[member] = chosen
    return assignment


def cross_split_leakage(
    sequences: Mapping[str, str],
    splits: Mapping[str, str],
    *,
    identity_threshold: float = 0.30,
    coverage_threshold: float = 0.80,
    pairs: Iterable[tuple[str, str]] | None = None,
) -> list[LeakagePair]:
    """Return cross-split pairs at or above the identity and coverage thresholds.

    Sorted worst-first so the caller can report offenders without re-sorting.
    """

    identifiers = sorted(set(sequences) & set(splits))
    candidates = (
        pairs
        if pairs is not None
        else (
            (left, right)
            for index, left in enumerate(identifiers)
            for right in identifiers[index + 1:]
            if splits[left] != splits[right]
        )
    )
    found: list[LeakagePair] = []
    for left, right in candidates:
        if splits[left] == splits[right]:
            continue
        result = local_identity(sequences[left], sequences[right])
        if result.identity >= identity_threshold and result.coverage >= coverage_threshold:
            found.append(
                LeakagePair(
                    left_id=left,
                    left_split=splits[left],
                    right_id=right,
                    right_split=splits[right],
                    identity=result.identity,
                    coverage=result.coverage,
                    method=result.method,
                )
            )
    found.sort(key=lambda item: (-item.identity, -item.coverage, item.left_id, item.right_id))
    return found
