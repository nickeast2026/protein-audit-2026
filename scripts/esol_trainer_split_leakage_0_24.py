"""Exact leakage in the eSOL split the trainer actually uses.

The developability audit reproduced the Pfam-connected-component rule over the
whole sequence table. The trainer builds its components over the measured subset
only, so the two partitions are not the same object: with roughly a fifth of the
sequences, far fewer family links exist to join components, the components come
out smaller, and smaller components separate less.

That distinction matters because the cluster-disjoint eSOL head scores 0.23
Spearman below the released one on sequences neither model trained on, which is
the wrong sign for a training-volume story - the two fits use 1,976 and 2,033
rows. The alternative explanation is that the released head's training set holds
30%-identity relatives of those sequences. This measures that directly, reusing
the clusters already computed by the manifest.

Run with::

    PYTHONPATH=src;scripts python scripts/esol_trainer_split_leakage_0_24.py
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).parents[1]
EVIDENCE_DB = ROOT / "validation" / "evidence-database" / "protein-audit-evidence-v3.sqlite3"
MANIFEST = ROOT / "validation" / "split-audit-0.24" / "esol-cluster-split-manifest.json"
OUTPUT = ROOT / "validation" / "cluster-disjoint-retrain-0.24" / "developability"


def log(message: str) -> None:
    print(message, flush=True)


def trainer_splits() -> dict[str, str]:
    """The rule in scripts/train_developability_prescreen.py, reproduced exactly."""

    database = sqlite3.connect(EVIDENCE_DB)
    raw = list(database.execute(
        """SELECT s.sequence_pk FROM measurements m JOIN sequences s USING (sequence_pk)
           WHERE m.source_id='esol_niwa_2009' AND m.property_type='soluble_fraction'
             AND m.value_real IS NOT NULL"""
    ))
    pks = {int(row[0]) for row in raw}
    parent = {pk: pk for pk in pks}

    def find(value: int) -> int:
        while parent[value] != value:
            parent[value] = parent[parent[value]]
            value = parent[value]
        return value

    families: dict[int, list[int]] = defaultdict(list)
    for sequence_pk, family_pk in database.execute(
        "SELECT sequence_pk, family_pk FROM family_memberships"
    ):
        if int(sequence_pk) in pks:
            families[int(family_pk)].append(int(sequence_pk))
    for members in families.values():
        ordered = sorted(set(members))
        for member in ordered[1:]:
            left, right = find(ordered[0]), find(member)
            if left != right:
                parent[right] = left
    database.close()
    component_ids = {pk: f"component:{find(pk)}" for pk in pks}
    splits: dict[str, str] = {}
    for pk in sorted(pks):
        digest = hashlib.sha256(
            ("esol-pfam-component-v1:" + component_ids[pk]).encode()
        ).hexdigest()[:8]
        bucket = int(digest, 16) % 100
        splits[str(pk)] = "train" if bucket < 70 else "valid" if bucket < 85 else "test"
    return splits


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    splits = trainer_splits()
    log(f"trainer split over the measured subset: {dict(sorted(Counter(splits.values()).items()))}")

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    cluster_of = {
        str(item["sequence_id"]): str(item["cluster_representative"])
        for item in manifest["assignments"]
    }
    members: dict[str, list[str]] = defaultdict(list)
    for key, representative in cluster_of.items():
        if key in splits:
            members[representative].append(key)

    leaked: set[str] = set()
    spanning = 0
    for group in members.values():
        present = {splits[m] for m in group}
        if len(present) < 2:
            continue
        spanning += 1
        if {"test", "train"} <= present:
            leaked.update(m for m in group if splits[m] == "test")
    test_count = sum(1 for value in splits.values() if value == "test")
    fraction = len(leaked) / test_count if test_count else 0.0
    log(f"clusters spanning splits: {spanning:,}")
    log(f"test sequences with a 30%-identity relative in training: "
        f"{len(leaked):,} of {test_count:,} ({fraction:.1%})")

    payload = {
        "schema_version": "protein-audit-esol-trainer-split-leakage/1.0",
        "note": (
            "The trainer forms Pfam components over the eSOL-measured subset, not the "
            "whole sequence table, so this figure supersedes the audit's 1.1% for the "
            "purpose of judging the released soluble-expression head."
        ),
        "split_counts": dict(sorted(Counter(splits.values()).items())),
        "clusters_spanning_splits": spanning,
        "test_sequence_count": test_count,
        "leaked_test_sequence_count": len(leaked),
        "leaked_test_fraction": round(fraction, 4),
        "identity_threshold": manifest["clustering"]["identity_threshold"],
        "coverage_threshold": manifest["clustering"]["coverage_threshold"],
    }
    path = OUTPUT / "esol-trainer-split-leakage.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
