"""Check this package's instability index against an independent implementation.

The index rests on four hundred reference weights. They were generated into
`protein_audit.constants` from Biopython rather than transcribed, because four
hundred numbers are exactly the kind of data that must not be retyped from
memory - but generating them correctly and *using* them correctly are different
claims, and only the second is interesting.

So the implementation is compared against Biopython's own `ProteinAnalysis`
across every distinct sequence in the campaign corpora and a large set of
synthetic ones, including the short and repetitive cases where an off-by-one in
the dipeptide window would show. The run fails if any sequence disagrees beyond
floating-point noise.

Biopython is a development dependency here only. Nothing in `protein_audit`
imports it, and this script is the only thing that needs it.

Run with::

    PYTHONPATH=src python scripts/verify_instability_index.py
"""

from __future__ import annotations

import csv
import gzip
import json
import random
import sys
from pathlib import Path

from protein_audit.constants import DIPEPTIDE_INSTABILITY
from protein_audit.metrics import instability_index


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "validation" / "instability-index-0.28"
FIREPROTDB = (
    ROOT / "validation" / "training-expansion" / "fireprotdb-protherm-prepared.csv.gz"
)
S669 = ROOT / "validation" / "s669-replication-0.28" / "s669-scores.json"
TOLERANCE = 1e-9
SEED = 20260905
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def log(message: str) -> None:
    print(message, flush=True)


def _corpus_sequences() -> list[str]:
    sequences: set[str] = set()
    if FIREPROTDB.is_file():
        with gzip.open(FIREPROTDB, "rt", encoding="utf-8", newline="") as handle:
            for row in csv.DictReader(handle):
                sequences.add(row["parent_sequence"])
                sequences.add(row["candidate_sequence"])
    if S669.is_file():
        payload = json.loads(S669.read_text(encoding="utf-8"))
        for entry in payload["scores"].values():
            sequences.add(entry["mutation"])  # short, exercises the guard below
    return sorted(s for s in sequences if set(s) <= set(AMINO_ACIDS) and len(s) >= 2)


def _synthetic() -> list[str]:
    """The cases a real corpus does not contain."""
    generator = random.Random(SEED)
    cases = ["AA", "AC", "WW", "PP", "MK"]
    cases += [residue * 2 for residue in AMINO_ACIDS]
    cases += [residue * 5 for residue in AMINO_ACIDS]
    for length in (2, 3, 4, 7, 13, 50, 200, 1000):
        for _ in range(40):
            cases.append(
                "".join(generator.choice(AMINO_ACIDS) for _ in range(length))
            )
    return cases


def main() -> int:
    try:
        from Bio.SeqUtils.ProtParam import ProteinAnalysis
    except ImportError:
        raise SystemExit(
            "biopython is required to verify against an independent "
            "implementation: pip install biopython. The runtime does not use it."
        )

    if len(DIPEPTIDE_INSTABILITY) != 400:
        raise SystemExit(
            f"expected 400 dipeptide weights, found {len(DIPEPTIDE_INSTABILITY)}"
        )

    corpus = _corpus_sequences()
    synthetic = _synthetic()
    log(f"  {len(corpus)} corpus sequences, {len(synthetic)} synthetic")

    worst, worst_case, checked = 0.0, None, 0
    for sequence in corpus + synthetic:
        ours = instability_index(sequence)
        reference = ProteinAnalysis(sequence).instability_index()
        if ours is None:
            raise SystemExit(f"no index returned for {sequence[:30]}")
        difference = abs(ours - reference)
        checked += 1
        if difference > worst:
            worst, worst_case = difference, sequence
    log(f"  checked {checked} sequences; worst absolute difference {worst:.3e}")
    if worst > TOLERANCE:
        raise SystemExit(
            f"disagrees with the reference by {worst} on {worst_case[:60]}"
        )

    # A single residue has no dipeptide. Biopython returns 0.0 for that, which
    # is a value where there is none; this package returns nothing and says so.
    single = instability_index("M")
    if single is not None:
        raise SystemExit("a one-residue sequence must have no index")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": "protein-audit-instability-verification/1.0",
        "weights": {
            "count": len(DIPEPTIDE_INSTABILITY),
            "source": (
                "generated into protein_audit.constants from Biopython, which "
                "ships the table and cites Guruprasad, Reddy and Pandit 1990; "
                "not transcribed"
            ),
            "citation": "doi:10.1093/protein/4.2.155",
        },
        "verification": {
            "reference": "Bio.SeqUtils.ProtParam.ProteinAnalysis.instability_index",
            "corpus_sequences": len(corpus),
            "synthetic_sequences": len(synthetic),
            "sequences_checked": checked,
            "worst_absolute_difference": worst,
            "tolerance": TOLERANCE,
        },
        "deliberate_difference": (
            "a sequence of one residue has no dipeptide. Biopython returns 0.0, "
            "which is a value where there is none; this package returns nothing "
            "and states why"
        ),
    }
    path = OUTPUT / "instability-verification.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
