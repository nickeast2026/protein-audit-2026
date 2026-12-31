"""Is the 97-construct prospective set the SGC release gates rest on actually held?

Both SGC heads pass their release gate on three conditions, and one of them is an
AUC of at least 0.60 on an untouched prospective set of 97 constructs. That set
is the strongest evidence in the developability stack: it is a genuine forward
test, scored after the fact, against a published RP3Net score on the same rows.

Its strength depends entirely on the constructs being unrelated to what the head
was fitted on. Nothing has ever checked that. The RP3 training corpus is 64,710
sequences and the prospective set came from the same programme, so relatives are
plausible rather than exotic.

This clusters the prospective constructs together with the whole RP3 corpus at
the same 30% identity and 80% coverage used everywhere else in the audit, and
reports how many of the 97 share a cluster with something the heads trained on.
A construct with a training relative is not untouched, and the release gate is
weaker than its wording implies to exactly that extent.

Run with::

    PROTEIN_AUDIT_MMSEQS_PATH=/path/to/mmseqs \\
    PYTHONPATH=src;scripts python scripts/prospective_97_leakage_0_24.py
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

from protein_audit.clustering import cluster_sequences, mmseqs_executable

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cluster_remaining_heads_0_24 import (  # noqa: E402
    CANONICAL,
    EXPANDED,
    IDENTITY,
    COVERAGE,
    _read_fasta_gzip,
)


ROOT = Path(__file__).parents[1]
OUTPUT = ROOT / "validation" / "cluster-disjoint-retrain-0.24" / "developability"


def log(message: str) -> None:
    print(message, flush=True)


def main() -> int:
    if mmseqs_executable() is None:
        raise SystemExit("MMseqs2 not found. Set PROTEIN_AUDIT_MMSEQS_PATH.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    import pandas as pd

    table = pd.read_parquet(EXPANDED / "rp3.pqt")
    corpus_fasta = _read_fasta_gzip(EXPANDED / "rp3.fasta.gz")
    prospective_fasta = _read_fasta_gzip(EXPANDED / "rp3net_constructs_protein.fasta.gz")
    prospective_table = pd.read_parquet(EXPANDED / "rp3net_construct_expression.pqt")

    sequences: dict[str, str] = {}
    origin: dict[str, str] = {}
    for row in table.itertuples():
        sequence = corpus_fasta.get(str(row.fasta_id), "")
        if not sequence or set(sequence) - CANONICAL:
            continue
        key = f"rp3:{row.source}:{row.ds_type}:{row.fasta_id}"
        sequences[key] = sequence
        origin[key] = f"rp3-{str(row.ds_type).lower()}"
    scored = 0
    for row in prospective_table.itertuples():
        sequence = prospective_fasta.get(str(row.id), "")
        if not sequence or set(sequence) - CANONICAL:
            continue
        key = f"prospective:{row.id}"
        sequences[key] = sequence
        origin[key] = "prospective"
        scored += 1
    log(f"{len(sequences):,} sequences: {scored} prospective constructs against "
        f"{len(sequences) - scored:,} RP3 corpus entries")

    started = time.perf_counter()
    result = cluster_sequences(
        sequences, identity_threshold=IDENTITY, coverage_threshold=COVERAGE
    )
    log(f"clustered into {result.cluster_count:,} clusters in "
        f"{time.perf_counter() - started:,.0f}s via {result.backend}")

    fitted = {"rp3-train", "rp3-validation"}
    related: dict[str, dict[str, Any]] = {}
    for representative, members in result.members_by_representative.items():
        kinds = {origin[m] for m in members}
        if "prospective" not in kinds or not (kinds & fitted):
            continue
        for member in members:
            if origin[member] != "prospective":
                continue
            neighbours = Counter(
                origin[other] for other in members if origin[other] in fitted
            )
            related[member.split(":", 1)[1]] = {
                "cluster_representative": representative,
                "cluster_size": len(members),
                "fitted_neighbours": dict(sorted(neighbours.items())),
            }
    fraction = len(related) / scored if scored else 0.0
    log("")
    log(f"prospective constructs with a fitted relative at {IDENTITY:.0%} identity, "
        f"{COVERAGE:.0%} coverage: {len(related)} of {scored} ({fraction:.1%})")

    payload = {
        "schema_version": "protein-audit-prospective-97-leakage/1.0",
        "identity_threshold": IDENTITY,
        "coverage_threshold": COVERAGE,
        "gate_this_affects": (
            "ecoli_small_scale_production_sgc_stockholm and "
            "ecoli_large_scale_purification_sgc_toronto both require "
            "untouched_prospective_97 ROC AUC >= 0.60"
        ),
        "corpus_sequences": len(sequences) - scored,
        "prospective_constructs": scored,
        "prospective_with_fitted_relative": len(related),
        "prospective_with_fitted_relative_fraction": round(fraction, 4),
        "clusters": result.cluster_count,
        "backend": result.backend,
        "related_constructs": dict(sorted(related.items())),
    }
    path = OUTPUT / "prospective-97-leakage.json"
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
