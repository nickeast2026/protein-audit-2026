"""Exact cross-split leakage for every trained head not yet measured.

The 0.24 audit covered ProteinGym, FireProtDB, TAPE, eSOL and the human Meltome.
Five heads were left carrying their published splits because the audit had no
way to check them: NetSolP soluble expression, purification usability, the two
SGC production heads and the cross-species Meltome head. The 0.24 release notes
recorded that as a limit and said the sources were present. They are, so this
runs the same method on them.

The method is the one that replaced sampling: cluster the whole universe at the
same identity and coverage thresholds, then count clusters that span splits. Two
sequences share a cluster precisely when they are above the thresholds, so that
count is exact rather than a bound.

Each universe defines its splits differently, and the difference matters:

``netsolp-solubility``
    PSI-Biology is the training set and NESG is a separate held test set. The
    question is whether NESG proteins have PSI relatives, which is a
    cross-dataset question the published five-partition scheme never asked.
``netsolp-usability``
    One set with five official partitions scored out of fold. A cluster spanning
    partitions leaks into every fold that does not hold it.
``sgc-stockholm`` and ``sgc-toronto``
    Published RP3 TRAIN/VALIDATION/TEST labels, measured per source because the
    two heads are fitted separately.
``meltome-mixed``
    The FLIP ``mixed`` split, which the authors built by keeping 20%-identity
    clusters on one side. Measuring at 30% asks whether that holds at the
    stricter threshold the rest of this audit uses.

Run with::

    PROTEIN_AUDIT_MMSEQS_PATH=/path/to/mmseqs \\
    PYTHONPATH=src;scripts python scripts/cluster_remaining_heads_0_24.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from protein_audit.clustering import (
    CLUSTER_SCHEMA_VERSION,
    cluster_sequences,
    mmseqs_executable,
    split_clusters,
)


ROOT = Path(__file__).parents[1]
LARGE = ROOT / "validation" / "large-evidence-0.20" / "source"
EXPANDED = ROOT / "validation" / "expanded-evidence-0.21" / "source"
MELTOME_MIXED = ROOT / "validation" / "training-expansion" / "source" / "meltome-splits.zip"
OUTPUT = ROOT / "validation" / "split-audit-0.24"
IDENTITY = 0.30
COVERAGE = 0.80
CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")


def log(message: str) -> None:
    print(message, flush=True)


def _key(sequence: str) -> str:
    return hashlib.sha256(sequence.encode("ascii", "ignore")).hexdigest()[:16]


def _add(sequences: dict[str, str], splits: dict[str, str], sequence: str, split: str) -> None:
    """First label wins, so a duplicated sequence cannot be in two splits at once.

    A sequence that genuinely appears under two labels is itself leakage, but of
    a trivial kind that clustering would report as a spanning cluster of size
    one. Counting it there would confuse an exact-duplicate problem with a
    homology problem, so duplicates are collapsed and counted separately.
    """

    key = _key(sequence)
    if key in sequences:
        return
    sequences[key] = sequence
    splits[key] = split


def load_netsolp_solubility() -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    sequences: dict[str, str] = {}
    splits: dict[str, str] = {}
    duplicates = 0
    with (LARGE / "PSI_Biology_solubility_trainset.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            sequence = str(row.get("fasta") or "").strip().upper()
            if not sequence or set(sequence) - CANONICAL:
                continue
            duplicates += _key(sequence) in sequences
            _add(sequences, splits, sequence, "train")
    with (LARGE / "NESG_testset.csv").open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            sequence = str(row.get("fasta") or "").strip().upper()
            if not sequence or set(sequence) - CANONICAL:
                continue
            duplicates += _key(sequence) in sequences
            _add(sequences, splits, sequence, "test")
    return sequences, splits, {"exact_duplicate_rows": duplicates}


def load_netsolp_usability() -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    """Five official partitions, scored out of fold, so each partition is a test."""

    sequences: dict[str, str] = {}
    splits: dict[str, str] = {}
    duplicates = 0
    with (LARGE / "Price_usability_trainset.csv").open(
        encoding="utf-8-sig", newline=""
    ) as handle:
        for row in csv.DictReader(handle):
            sequence = str(row.get("fasta") or "").strip().upper()
            if not sequence or set(sequence) - CANONICAL:
                continue
            try:
                partition = int(float(row.get("Partition") or 0))
            except (TypeError, ValueError):
                continue
            duplicates += _key(sequence) in sequences
            _add(sequences, splits, sequence, f"partition-{partition}")
    return sequences, splits, {"exact_duplicate_rows": duplicates}


def _read_fasta_gzip(path: Path) -> dict[str, str]:
    entries: dict[str, str] = {}
    identifier = None
    chunks: list[str] = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if identifier is not None:
                    entries[identifier] = "".join(chunks).upper()
                identifier = line[1:].split()[0]
                chunks = []
            elif line:
                chunks.append(line)
    if identifier is not None:
        entries[identifier] = "".join(chunks).upper()
    return entries


def _load_rp3(source_name: str) -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    import pandas as pd

    table = pd.read_parquet(EXPANDED / "rp3.pqt")
    fasta = _read_fasta_gzip(EXPANDED / "rp3.fasta.gz")
    labels = {"TRAIN": "train", "VALIDATION": "valid", "TEST": "test"}
    sequences: dict[str, str] = {}
    splits: dict[str, str] = {}
    duplicates = 0
    for row in table.itertuples():
        if str(row.source) != source_name:
            continue
        sequence = fasta.get(str(row.fasta_id), "")
        if not sequence or set(sequence) - CANONICAL:
            continue
        split = labels.get(str(row.ds_type))
        if split is None:
            continue
        duplicates += _key(sequence) in sequences
        _add(sequences, splits, sequence, split)
    return sequences, splits, {"exact_duplicate_rows": duplicates}


def load_sgc_stockholm():
    return _load_rp3("SGC_Stockholm")


def load_sgc_toronto():
    return _load_rp3("SGC_Toronto")


def load_meltome_mixed() -> tuple[dict[str, str], dict[str, str], dict[str, Any]]:
    sequences: dict[str, str] = {}
    splits: dict[str, str] = {}
    duplicates = 0
    with zipfile.ZipFile(MELTOME_MIXED) as archive, archive.open(
        "splits/mixed_split.csv"
    ) as binary:
        handle = io.TextIOWrapper(binary, encoding="utf-8-sig", newline="")
        for row in csv.DictReader(handle):
            sequence = str(row["sequence"]).strip().upper()
            if not sequence or set(sequence) - CANONICAL:
                continue
            split = "valid" if str(row.get("validation")) == "True" else str(row["set"])
            duplicates += _key(sequence) in sequences
            _add(sequences, splits, sequence, split)
    return sequences, splits, {"exact_duplicate_rows": duplicates}


def _leakage(result: Any, splits: dict[str, str], *, held: str) -> dict[str, Any]:
    """Clusters spanning splits, and how many held sequences have a fitted relative.

    ``held`` names the split whose integrity is being judged. For the partitioned
    universe every partition is held in turn, so any spanning cluster counts
    against whichever partition is out of fold.
    """

    spanning: list[dict[str, Any]] = []
    leaked: set[str] = set()
    partitioned = held == "*"
    for representative, members in result.members_by_representative.items():
        present = {splits[m] for m in members if m in splits}
        if len(present) < 2:
            continue
        counts = Counter(splits[m] for m in members if m in splits)
        spanning.append({
            "representative": representative,
            "size": len(members),
            "splits": dict(sorted(counts.items())),
        })
        if partitioned:
            leaked.update(m for m in members if m in splits)
        elif held in present and present - {held}:
            leaked.update(m for m in members if splits.get(m) == held)
    held_ids = [k for k, v in splits.items() if partitioned or v == held]
    spanning.sort(key=lambda item: -item["size"])
    return {
        "mode": "exhaustive_by_clustering",
        "held_split": "every partition, scored out of fold" if partitioned else held,
        "clusters_spanning_splits": len(spanning),
        "held_sequence_count": len(held_ids),
        "leaked_held_sequence_count": len(leaked),
        "leaked_held_fraction": round(len(leaked) / len(held_ids), 4) if held_ids else None,
        "largest_spanning_clusters": spanning[:10],
    }


UNIVERSES = (
    ("netsolp-solubility", ["developability_prescreen_v1::soluble_expression_ecoli_netsolp"],
     load_netsolp_solubility, "netsolp-solubility-cluster-30-v1", "test"),
    ("netsolp-usability", ["developability_prescreen_v1::ecoli_purification_usability_netsolp"],
     load_netsolp_usability, "netsolp-usability-cluster-30-v1", "*"),
    ("sgc-stockholm", ["developability_prescreen_v1::ecoli_small_scale_production_sgc_stockholm"],
     load_sgc_stockholm, "sgc-stockholm-cluster-30-v1", "test"),
    ("sgc-toronto", ["developability_prescreen_v1::ecoli_large_scale_purification_sgc_toronto"],
     load_sgc_toronto, "sgc-toronto-cluster-30-v1", "test"),
    ("meltome-mixed", ["developability_prescreen_v1::thermal_stability_cross_species"],
     load_meltome_mixed, "meltome-mixed-cluster-30-v1", "test"),
)


def main() -> int:
    executable = mmseqs_executable()
    if executable is None:
        raise SystemExit(
            "MMseqs2 not found. Set PROTEIN_AUDIT_MMSEQS_PATH; the pure-Python fallback "
            "cannot cluster these universes in reasonable time."
        )
    log(f"clustering with {executable}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "schema_version": "protein-audit-remaining-heads-splits/1.0",
        "identity_threshold": IDENTITY,
        "coverage_threshold": COVERAGE,
        "universes": {},
    }
    for name, heads, loader, salt, held in UNIVERSES:
        log(f"== {name}")
        sequences, released, notes = loader()
        log(f"   {len(sequences):,} unique sequences, released splits "
            f"{dict(sorted(Counter(released.values()).items()))}"
            + (f", {notes['exact_duplicate_rows']:,} duplicate rows collapsed"
               if notes.get("exact_duplicate_rows") else ""))
        started = time.perf_counter()
        result = cluster_sequences(
            sequences, identity_threshold=IDENTITY, coverage_threshold=COVERAGE
        )
        log(f"   clustered into {result.cluster_count:,} clusters "
            f"in {time.perf_counter() - started:,.0f}s via {result.backend}")
        leakage = _leakage(result, released, held=held)
        log(f"   leakage against the released split: "
            f"{leakage['leaked_held_sequence_count']:,} of "
            f"{leakage['held_sequence_count']:,} held sequences "
            f"({leakage['leaked_held_fraction']:.1%}), "
            f"{leakage['clusters_spanning_splits']:,} clusters span splits")
        assigned = split_clusters(result, salt=salt)
        moved = sum(1 for k, v in assigned.items() if released.get(k) not in (None, v))
        payload = {
            "schema_version": CLUSTER_SCHEMA_VERSION,
            "universe": name,
            "heads": heads,
            "clustering": result.to_dict(),
            "split_counts": dict(sorted(Counter(assigned.values()).items())),
            "previous_split_counts": dict(sorted(Counter(released.values()).items())),
            "sequences_moved_from_previous_split": moved,
            "leakage_against_released_split": leakage,
            "notes": notes,
            "assignments": [
                {
                    "sequence_id": key,
                    "cluster_representative": result.representative_by_id[key],
                    "split": assigned[key],
                    "previous_split": released.get(key),
                }
                for key in sorted(assigned)
            ],
        }
        path = OUTPUT / f"{name}-cluster-split-manifest.json"
        path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        log(f"   wrote {path.name}; {moved:,} sequences change split")
        report["universes"][name] = {
            "heads": heads,
            "sequences": len(sequences),
            "clusters": result.cluster_count,
            "leakage": leakage,
            "split_counts": payload["split_counts"],
            "previous_split_counts": payload["previous_split_counts"],
            "sequences_moved": moved,
            "notes": notes,
        }
    (OUTPUT / "remaining-heads-splits.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    log("")
    log(f"wrote {OUTPUT / 'remaining-heads-splits.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
