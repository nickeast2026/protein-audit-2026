"""Throughput and memory floors for the streaming prefilter.

The prefilter is the only stage that sees a whole raw library, so its cost sets
the ceiling on how large a library the tool can accept.  The declared target is
ten million sequences in well under an hour on one core, which needs roughly
3,000 sequences per second sustained with memory that does not grow with the
library beyond its bounded working set.

The floors here are deliberately loose -- roughly half of what the development
machine measures -- because absolute timings vary across hardware.  They are set
to catch a structural regression, such as reintroducing a per-sequence model
call on a path that does not use its output, which cost more than half of
prefilter wall time before 0.24.
"""

import random
import tempfile
import time
import tracemalloc
import unittest
from pathlib import Path

from protein_audit.prefilter import prefilter_fasta


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
SEQUENCE_COUNT = 10_000
SEQUENCE_LENGTH = 200
MINIMUM_SEQUENCES_PER_SECOND = 1_500
MAXIMUM_PEAK_HEAP_BYTES = 48 * 1024 * 1024


def _library(path: Path, count: int, length: int) -> Path:
    rng = random.Random(17)
    parent = "".join(rng.choice(AMINO_ACIDS) for _ in range(length))
    seen: set[str] = set()
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        index = 0
        while index < count:
            residues = list(parent)
            for position in rng.sample(range(length), rng.randint(1, 8)):
                residues[position] = rng.choice(AMINO_ACIDS)
            sequence = "".join(residues)
            if sequence in seen:
                continue
            seen.add(sequence)
            handle.write(f">s{index}\n{sequence}\n")
            index += 1
    return path


class PrefilterThroughputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.workspace = Path(tempfile.mkdtemp(prefix="protein-audit-throughput-"))
        cls.source = _library(
            cls.workspace / "library.fasta", SEQUENCE_COUNT, SEQUENCE_LENGTH
        )
        tracemalloc.start()
        started = time.perf_counter()
        cls.report = prefilter_fasta(
            cls.source, cls.workspace / "shortlist.fasta",
            shortlist_size=1_000, profile="general",
        )
        cls.elapsed = time.perf_counter() - started
        _, cls.peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    def test_sustains_the_declared_sequences_per_second(self):
        rate = SEQUENCE_COUNT / self.elapsed
        self.assertGreater(
            rate, MINIMUM_SEQUENCES_PER_SECOND,
            f"prefilter managed {rate:,.0f} seq/s, below the {MINIMUM_SEQUENCES_PER_SECOND:,} floor",
        )

    def test_working_set_stays_bounded(self):
        self.assertLess(
            self.peak, MAXIMUM_PEAK_HEAP_BYTES,
            f"peak heap {self.peak / 1e6:.1f} MB exceeds the bounded working-set budget",
        )

    def test_the_general_profile_does_not_pay_for_an_unused_solubility_score(self):
        # protein_sol ranks nothing on this path and the prefilter database is
        # discarded, so computing it would be pure cost.
        self.assertEqual(
            self.report["exploitation_score"]["score"], "consensus_conservation_blosum62"
        )

    def test_the_shortlist_is_complete_and_bounded(self):
        self.assertEqual(self.report["rich_shortlist_candidates"], 1_000)
        self.assertEqual(self.report["unique_sequences"], SEQUENCE_COUNT)


if __name__ == "__main__":
    unittest.main()
