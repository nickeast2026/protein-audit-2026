"""Cluster-disjoint manifests for the developability universes, via MMseqs2.

The 0.24 audit could only sample the large universes. Screening 120 test
sequences against 150 training ones gives a documented lower bound and nothing
more, because a pure-Python aligner cannot do 1,331 x 7,437 verified alignments
in reasonable time.

With MMseqs2 working, sampling is the wrong method entirely. Clustering the
whole universe at the same threshold answers the question exactly: two sequences
sit in one cluster precisely when they are above the identity and coverage
thresholds, so cross-split leakage is simply the set of clusters that span more
than one split. That is O(N log N) rather than O(N^2), and it is a count rather
than a bound.

Each universe gets an exact leakage figure against its released split and a
regenerated cluster-disjoint manifest that the trainers can consume.

Run with::

    PROTEIN_AUDIT_MMSEQS_PATH=/path/to/mmseqs \\
    PYTHONPATH=src python scripts/cluster_developability_splits_0_24.py
"""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from protein_audit.clustering import (
    CLUSTER_SCHEMA_VERSION,
    cluster_sequences,
    mmseqs_executable,
    split_clusters,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_split_integrity_0_24 import load_esol, load_meltome_human  # noqa: E402


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "split-audit-0.24"
IDENTITY = 0.30
COVERAGE = 0.80


def log(message: str) -> None:
    print(message, flush=True)


def _exact_leakage(
    result: Any, splits: dict[str, str]
) -> dict[str, Any]:
    """Leakage as clusters that span splits, which is exact rather than sampled."""

    spanning: list[dict[str, Any]] = []
    leaked_test: set[str] = set()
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
        if "test" in present and "train" in present:
            leaked_test.update(m for m in members if splits.get(m) == "test")
    test_ids = [k for k, v in splits.items() if v == "test"]
    spanning.sort(key=lambda item: -item["size"])
    return {
        "mode": "exhaustive_by_clustering",
        "clusters_spanning_splits": len(spanning),
        "test_sequence_count": len(test_ids),
        "leaked_test_sequence_count": len(leaked_test),
        "leaked_test_fraction": round(len(leaked_test) / len(test_ids), 4) if test_ids else None,
        "largest_spanning_clusters": spanning[:15],
    }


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
        "schema_version": "protein-audit-developability-splits/1.0",
        "identity_threshold": IDENTITY,
        "coverage_threshold": COVERAGE,
        "universes": {},
    }
    universes = (
        ("esol", ["developability_prescreen_v1::esol_expression"], load_esol, "esol-cluster-30-v1"),
        ("meltome-human", ["developability_prescreen_v1::human_meltome"],
         load_meltome_human, "meltome-human-cluster-30-v1"),
    )
    for name, heads, loader, salt in universes:
        log(f"== {name}")
        sequences, released = loader()
        log(f"   {len(sequences):,} sequences, released splits {dict(Counter(released.values()))}")
        started = time.perf_counter()
        result = cluster_sequences(
            sequences, identity_threshold=IDENTITY, coverage_threshold=COVERAGE
        )
        log(f"   clustered into {result.cluster_count:,} clusters "
            f"in {time.perf_counter() - started:,.0f}s via {result.backend}")
        leakage = _exact_leakage(result, released)
        log(f"   leakage against the released split: "
            f"{leakage['leaked_test_sequence_count']:,} of "
            f"{leakage['test_sequence_count']:,} test sequences "
            f"({leakage['leaked_test_fraction']:.1%}), "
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
        encoded = json.dumps(payload, indent=2, sort_keys=True)
        payload["assignment_sha256"] = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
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
        }
    (OUTPUT / "developability-splits.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    log("")
    log(f"wrote {OUTPUT / 'developability-splits.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
