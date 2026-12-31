"""Strict sequence parsing, validation, alignment, and comparison."""

from __future__ import annotations

from pathlib import Path
from collections.abc import Iterator
import hashlib
import heapq
from functools import lru_cache

from .constants import AMBIGUOUS_AMINO_ACIDS, STANDARD_AMINO_ACIDS
from .models import SequenceRecord


class SequenceValidationError(ValueError):
    """Raised when input cannot be interpreted without guessing."""


# Above this number, a dense dynamic-programming matrix is not constructed.
# Equal-length variants and exact embedded components still use exact O(n) paths.
MAX_EXACT_ALIGNMENT_CELLS = 2_000_000
SEQUENCE_SKETCH_SIZE = 256
SEQUENCE_SKETCH_K = 5


def _alignment_cells(left: str, right: str) -> int:
    return (len(left) + 1) * (len(right) + 1)


@lru_cache(maxsize=512)
def _sequence_sketch(sequence: str) -> tuple[int, ...]:
    """Return a deterministic bounded-memory bottom-k amino-acid sketch."""
    if len(sequence) < SEQUENCE_SKETCH_K:
        kmers = (sequence,)
    else:
        kmers = (
            sequence[index:index + SEQUENCE_SKETCH_K]
            for index in range(len(sequence) - SEQUENCE_SKETCH_K + 1)
        )
    smallest: list[int] = []
    seen: set[int] = set()
    for kmer in kmers:
        value = int.from_bytes(
            hashlib.blake2b(kmer.encode("ascii"), digest_size=8).digest(), "big"
        )
        if value in seen:
            continue
        if len(smallest) < SEQUENCE_SKETCH_SIZE:
            heapq.heappush(smallest, -value)
            seen.add(value)
        elif value < -smallest[0]:
            removed = -heapq.heapreplace(smallest, -value)
            seen.remove(removed)
            seen.add(value)
    return tuple(sorted(seen))


def sequence_sketch(sequence: str, size: int = SEQUENCE_SKETCH_SIZE) -> tuple[int, ...]:
    """Return a deterministic bounded bottom-k sketch for local indexing."""
    if size < 1:
        raise ValueError("sketch size must be positive")
    return _sequence_sketch(sequence)[:size]


def scalable_sequence_identity(left: str, right: str) -> tuple[float, str]:
    """Return exact identity when bounded, otherwise a labelled sketch estimate."""
    if left == right:
        return 1.0, "exact"
    if len(left) == len(right):
        return (
            sum(a == b for a, b in zip(left, right, strict=True)) / max(len(left), 1),
            "exact_equal_length",
        )
    if _alignment_cells(left, right) <= MAX_EXACT_ALIGNMENT_CELLS:
        return sequence_identity(left, right), "exact_global_alignment"
    shorter, longer = (left, right) if len(left) <= len(right) else (right, left)
    if shorter in longer:
        return len(shorter) / max(len(longer), 1), "exact_embedded_component"
    left_sketch, right_sketch = set(_sequence_sketch(left)), set(_sequence_sketch(right))
    union = len(left_sketch | right_sketch)
    jaccard = len(left_sketch & right_sketch) / max(union, 1)
    shared_kmer_fraction = 2.0 * jaccard / max(1.0 + jaccard, 1e-12)
    estimated_residue_identity = shared_kmer_fraction ** (1.0 / SEQUENCE_SKETCH_K)
    length_ratio = min(len(left), len(right)) / max(len(left), len(right), 1)
    return min(1.0, estimated_residue_identity * length_ratio), "bounded_minhash_estimate"


def normalize_sequence(raw: str) -> str:
    return "".join(raw.split()).upper()


def validate_sequence(sequence: str, *, allow_ambiguous: bool = False) -> None:
    if not sequence:
        raise SequenceValidationError("sequence is empty")
    allowed = STANDARD_AMINO_ACIDS | (AMBIGUOUS_AMINO_ACIDS if allow_ambiguous else frozenset())
    invalid = sorted(set(sequence) - allowed)
    if invalid:
        suffix = " (pass allow_ambiguous=True to permit B/J/O/U/X/Z)" if not allow_ambiguous else ""
        raise SequenceValidationError(f"unsupported residue symbols: {', '.join(invalid)}{suffix}")


def parse_fasta(text: str, *, allow_ambiguous: bool = False) -> list[SequenceRecord]:
    records: list[SequenceRecord] = []
    identifier: str | None = None
    description = ""
    chunks: list[str] = []
    seen: set[str] = set()

    def flush() -> None:
        nonlocal identifier, description, chunks
        if identifier is None:
            return
        sequence = normalize_sequence("".join(chunks))
        validate_sequence(sequence, allow_ambiguous=allow_ambiguous)
        if identifier in seen:
            raise SequenceValidationError(f"duplicate FASTA identifier: {identifier}")
        records.append(SequenceRecord(identifier=identifier, sequence=sequence, description=description))
        seen.add(identifier)

    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith(">"):
            flush()
            header = line[1:].strip()
            if not header:
                raise SequenceValidationError(f"empty FASTA header at line {line_number}")
            parts = header.split(maxsplit=1)
            identifier = parts[0]
            description = parts[1] if len(parts) == 2 else ""
            chunks = []
        else:
            if identifier is None:
                raise SequenceValidationError(
                    f"sequence data before the first FASTA header at line {line_number}"
                )
            chunks.append(line)
    flush()
    if not records:
        raise SequenceValidationError("no FASTA records found")
    return records


def read_fasta(path: str | Path, *, allow_ambiguous: bool = False) -> list[SequenceRecord]:
    return parse_fasta(Path(path).read_text(encoding="utf-8"), allow_ambiguous=allow_ambiguous)


def iter_fasta(
    path: str | Path,
    *,
    allow_ambiguous: bool = False,
    check_duplicates: bool = True,
) -> Iterator[SequenceRecord]:
    """Yield FASTA records without loading the full sequence collection."""
    identifier: str | None = None
    description = ""
    chunks: list[str] = []
    seen: set[str] = set()

    def record() -> SequenceRecord | None:
        if identifier is None:
            return None
        sequence = normalize_sequence("".join(chunks))
        validate_sequence(sequence, allow_ambiguous=allow_ambiguous)
        if check_duplicates:
            if identifier in seen:
                raise SequenceValidationError(f"duplicate FASTA identifier: {identifier}")
            seen.add(identifier)
        return SequenceRecord(identifier=identifier, sequence=sequence, description=description)

    with Path(path).open(encoding="utf-8-sig") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if line.startswith(">"):
                completed = record()
                if completed is not None:
                    yield completed
                header = line[1:].strip()
                if not header:
                    raise SequenceValidationError(f"empty FASTA header at line {line_number}")
                parts = header.split(maxsplit=1)
                identifier = parts[0]
                description = parts[1] if len(parts) == 2 else ""
                chunks = []
            else:
                if identifier is None:
                    raise SequenceValidationError(
                        f"sequence data before the first FASTA header at line {line_number}"
                    )
                chunks.append(line)
    completed = record()
    if completed is not None:
        yield completed
    elif identifier is None:
        raise SequenceValidationError("no FASTA records found")


def global_align(reference: str, query: str) -> tuple[str, str]:
    """Needleman-Wunsch alignment with deterministic tie-breaking.

    This is intentionally simple and is used for audit mapping, not homology search.
    Equal-length candidate sets bypass it in the common path.
    """

    rows = len(reference) + 1
    cols = len(query) + 1
    scores = [[0] * cols for _ in range(rows)]
    trace = [[""] * cols for _ in range(rows)]
    for i in range(1, rows):
        scores[i][0] = -i
        trace[i][0] = "up"
    for j in range(1, cols):
        scores[0][j] = -j
        trace[0][j] = "left"

    for i in range(1, rows):
        for j in range(1, cols):
            diagonal = scores[i - 1][j - 1] + (1 if reference[i - 1] == query[j - 1] else -1)
            up = scores[i - 1][j] - 1
            left = scores[i][j - 1] - 1
            best = max(diagonal, up, left)
            scores[i][j] = best
            trace[i][j] = "diag" if diagonal == best else ("up" if up == best else "left")

    aligned_reference: list[str] = []
    aligned_query: list[str] = []
    i, j = len(reference), len(query)
    while i > 0 or j > 0:
        direction = trace[i][j]
        if direction == "diag":
            aligned_reference.append(reference[i - 1])
            aligned_query.append(query[j - 1])
            i -= 1
            j -= 1
        elif direction == "up":
            aligned_reference.append(reference[i - 1])
            aligned_query.append("-")
            i -= 1
        else:
            aligned_reference.append("-")
            aligned_query.append(query[j - 1])
            j -= 1
    return "".join(reversed(aligned_reference)), "".join(reversed(aligned_query))


def align_reference_to_region(reference: str, query: str) -> dict[str, object]:
    """Align a complete reference to its best region in a longer query.

    Query-terminal gaps are free. This makes the operation suitable for finding a
    recognisable component inside a fusion without requiring supplied boundaries.
    It is still a pairwise relationship test, not remote-homology discovery.
    """
    if not reference or not query:
        raise ValueError("reference and query must be non-empty")
    exact_start = query.find(reference)
    if exact_start >= 0:
        return {
            "status": "exact_embedded_component",
            "aligned_reference": reference,
            "aligned_query": reference,
            "aligned_identity": 1.0,
            "reference_coverage": 1.0,
            "query_coverage": round(len(reference) / len(query), 6),
            "query_start": exact_start + 1,
            "query_end": exact_start + len(reference),
            "position_map": {
                position: exact_start + position for position in range(1, len(reference) + 1)
            },
            "score": 2 * len(reference),
        }
    if len(reference) == len(query):
        matches = sum(left == right for left, right in zip(reference, query, strict=True))
        return {
            "status": "exact_equal_length",
            "aligned_reference": reference,
            "aligned_query": query,
            "aligned_identity": round(matches / len(reference), 6),
            "reference_coverage": 1.0,
            "query_coverage": 1.0,
            "query_start": 1,
            "query_end": len(query),
            "position_map": {position: position for position in range(1, len(reference) + 1)},
            "score": 3 * matches - len(reference),
        }
    if _alignment_cells(reference, query) > MAX_EXACT_ALIGNMENT_CELLS:
        estimated_identity, method = scalable_sequence_identity(reference, query)
        return {
            "status": "alignment_abstained_size_limit",
            "aligned_reference": None,
            "aligned_query": None,
            "aligned_identity": round(estimated_identity, 6),
            "reference_coverage": 0.0,
            "query_coverage": 0.0,
            "query_start": None,
            "query_end": None,
            "position_map": {},
            "score": None,
            "similarity_estimate_method": method,
            "reason": (
                f"dense alignment would require {_alignment_cells(reference, query):,} cells; "
                "component coordinates and mutation mapping were withheld"
            ),
        }
    rows, cols = len(reference) + 1, len(query) + 1
    scores = [[0] * cols for _ in range(rows)]
    trace = [[""] * cols for _ in range(rows)]
    for j in range(1, cols):
        trace[0][j] = "left"
    for i in range(1, rows):
        scores[i][0] = -2 * i
        trace[i][0] = "up"
    for i in range(1, rows):
        for j in range(1, cols):
            diagonal = scores[i - 1][j - 1] + (2 if reference[i - 1] == query[j - 1] else -1)
            up = scores[i - 1][j] - 2
            left = scores[i][j - 1] - 2
            best = max(diagonal, up, left)
            scores[i][j] = best
            trace[i][j] = "diag" if diagonal == best else ("up" if up == best else "left")
    end_j = max(range(cols), key=lambda j: (scores[-1][j], -j))
    i, j = len(reference), end_j
    aligned_reference: list[str] = []
    aligned_query: list[str] = []
    while i > 0:
        direction = trace[i][j]
        if direction == "diag":
            aligned_reference.append(reference[i - 1])
            aligned_query.append(query[j - 1])
            i -= 1
            j -= 1
        elif direction == "up" or j == 0:
            aligned_reference.append(reference[i - 1])
            aligned_query.append("-")
            i -= 1
        else:
            aligned_reference.append("-")
            aligned_query.append(query[j - 1])
            j -= 1
    start_j = j
    aligned_reference_text = "".join(reversed(aligned_reference))
    aligned_query_text = "".join(reversed(aligned_query))
    reference_position = 0
    query_position = start_j
    position_map: dict[int, int | None] = {}
    matches = paired = 0
    mapped_positions: list[int] = []
    for left, right in zip(aligned_reference_text, aligned_query_text, strict=True):
        if left != "-":
            reference_position += 1
        if right != "-":
            query_position += 1
        if left != "-":
            position_map[reference_position] = query_position if right != "-" else None
        if left != "-" and right != "-":
            paired += 1
            mapped_positions.append(query_position)
            matches += left == right
    alignment_length = max(len(aligned_reference_text), 1)
    return {
        "status": "exact_semiglobal_alignment",
        "aligned_reference": aligned_reference_text,
        "aligned_query": aligned_query_text,
        "aligned_identity": round(matches / alignment_length, 6),
        "reference_coverage": round(paired / len(reference), 6),
        "query_coverage": round(paired / len(query), 6),
        "query_start": min(mapped_positions) if mapped_positions else None,
        "query_end": max(mapped_positions) if mapped_positions else None,
        "position_map": position_map,
        "score": scores[-1][end_j],
    }


def sequence_identity(left: str, right: str) -> float:
    """Return aligned identity as matching columns / all alignment columns.

    Gap-bearing columns remain in the denominator so insertions and deletions
    reduce identity. This explicit definition avoids silently treating an indel
    variant as identical to its ungapped parent.
    """
    if left == right:
        return 1.0
    if len(left) == len(right):
        return sum(a == b for a, b in zip(left, right, strict=True)) / max(len(left), 1)
    if _alignment_cells(left, right) > MAX_EXACT_ALIGNMENT_CELLS:
        return scalable_sequence_identity(left, right)[0]
    aligned_left, aligned_right = global_align(left, right)
    alignment_length = len(aligned_left)
    if alignment_length == 0:
        return 0.0
    matches = sum(
        a == b and a != "-" for a, b in zip(aligned_left, aligned_right, strict=True)
    )
    return matches / alignment_length


def compare_sequences(reference: str, query: str) -> dict[str, object]:
    if (
        len(reference) != len(query)
        and _alignment_cells(reference, query) > MAX_EXACT_ALIGNMENT_CELLS
    ):
        regional = align_reference_to_region(reference, query)
        return {
            "status": regional["status"],
            "sequence_identity": regional["aligned_identity"],
            "sequence_identity_method": regional.get("similarity_estimate_method"),
            "mutation_count": None,
            "mutations": [],
            "aligned_reference": None,
            "aligned_query": None,
            "reason": regional.get("reason"),
        }
    aligned_reference, aligned_query = (
        (reference, query) if len(reference) == len(query) else global_align(reference, query)
    )
    mutations: list[dict[str, object]] = []
    reference_position = 0
    query_position = 0
    for ref_residue, query_residue in zip(aligned_reference, aligned_query, strict=True):
        if ref_residue != "-":
            reference_position += 1
        if query_residue != "-":
            query_position += 1
        if ref_residue == query_residue:
            continue
        if ref_residue == "-":
            label = f"ins{reference_position}_{query_residue}"
            kind = "insertion"
        elif query_residue == "-":
            label = f"{ref_residue}{reference_position}del"
            kind = "deletion"
        else:
            label = f"{ref_residue}{reference_position}{query_residue}"
            kind = "substitution"
        mutations.append(
            {
                "label": label,
                "kind": kind,
                "reference_position": reference_position,
                "query_position": query_position if query_residue != "-" else None,
                "reference_residue": None if ref_residue == "-" else ref_residue,
                "query_residue": None if query_residue == "-" else query_residue,
            }
        )
    return {
        "status": "exact_comparison",
        "sequence_identity": sequence_identity(reference, query),
        "mutation_count": len(mutations),
        "mutations": mutations,
        "aligned_reference": aligned_reference,
        "aligned_query": aligned_query,
    }


def reference_position_map(reference: str, query: str) -> dict[int, int | None]:
    """Map every 1-based reference position onto a query position or deletion."""
    if len(reference) != len(query) and _alignment_cells(reference, query) > MAX_EXACT_ALIGNMENT_CELLS:
        return dict(align_reference_to_region(reference, query)["position_map"])
    aligned_reference, aligned_query = (
        (reference, query) if len(reference) == len(query) else global_align(reference, query)
    )
    mapping: dict[int, int | None] = {}
    reference_position = 0
    query_position = 0
    for ref_residue, query_residue in zip(aligned_reference, aligned_query, strict=True):
        if ref_residue != "-":
            reference_position += 1
        if query_residue != "-":
            query_position += 1
        if ref_residue != "-":
            mapping[reference_position] = query_position if query_residue != "-" else None
    return mapping
