"""The cheap prefilter gate must not rank a library by an off-endpoint score.

Measured on five public mutation landscapes, ranking the exploitation slots of a
general campaign by the Protein-Sol prescreen retained fewer of the eventual best
candidates than hash ordering did -- 4.6% against 9.4% of the true top 96, and
zero on two of the five.  A gate that is worse than an unbiased sample is worse
than no gate, so the general profile now either finds an on-endpoint conservation
score or declines to exploit.
"""

import random
import tempfile
import unittest
from pathlib import Path

from protein_audit.prefilter import (
    FIXED_CONSTRUCT_LENGTH_FRACTION,
    _conservation_score,
    prefilter_fasta,
)


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def _write(path: Path, sequences: list[str]) -> Path:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for index, sequence in enumerate(sequences):
            handle.write(f">seq{index:05d}\n{sequence}\n")
    return path


def _fixed_construct(rng: random.Random, count: int, length: int = 120) -> list[str]:
    parent = "".join(rng.choice(AMINO_ACIDS) for _ in range(length))
    sequences = [parent]
    while len(sequences) < count:
        residues = list(parent)
        for position in rng.sample(range(length), rng.randint(1, 6)):
            residues[position] = rng.choice(AMINO_ACIDS)
        candidate = "".join(residues)
        if candidate not in sequences:
            sequences.append(candidate)
    return sequences


def _diverse(rng: random.Random, count: int) -> list[str]:
    return [
        "".join(rng.choice(AMINO_ACIDS) for _ in range(rng.randint(60, 400)))
        for _ in range(count)
    ]


class ConservationScoreTests(unittest.TestCase):
    def test_consensus_scores_zero_and_mutants_score_below_it(self):
        consensus = "ACDEFGHIKLMNPQRSTVWY"
        self.assertEqual(_conservation_score(consensus, consensus), 0.0)
        self.assertLess(_conservation_score("AWDEFGHIKLMNPQRSTVWY", consensus), 0.0)

    def test_a_conservative_substitution_scores_above_a_radical_one(self):
        consensus = "IIIIIIIIII"
        conservative = _conservation_score("ILIIIIIIII", consensus)  # I->L, similar
        radical = _conservation_score("IPIIIIIIII", consensus)       # I->P, dissimilar
        self.assertGreater(conservative, radical)

    def test_more_mutations_score_lower(self):
        consensus = "ACDEFGHIKL"
        self.assertGreater(
            _conservation_score("APDEFGHIKL", consensus),
            _conservation_score("APPEFGHIKL", consensus),
        )


class ExploitationScoreSelectionTests(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(tempfile.mkdtemp(prefix="protein-audit-prefilter-"))

    def _run(self, sequences, *, profile="general", shortlist_size=100):
        source = _write(self.workspace / "input.fasta", sequences)
        return prefilter_fasta(
            source, self.workspace / "short.fasta",
            shortlist_size=shortlist_size, profile=profile,
        )

    def test_fixed_construct_library_uses_consensus_conservation(self):
        report = self._run(_fixed_construct(random.Random(1), 400))
        self.assertEqual(
            report["exploitation_score"]["score"], "consensus_conservation_blosum62"
        )
        self.assertGreaterEqual(
            report["exploitation_score"]["dominant_length_fraction"],
            FIXED_CONSTRUCT_LENGTH_FRACTION,
        )
        self.assertIn("cheap-exploitation", report["role_counts"])

    def test_diverse_library_declines_to_exploit_rather_than_using_solubility(self):
        report = self._run(_diverse(random.Random(2), 400))
        self.assertIsNone(report["exploitation_score"]["score"])
        self.assertNotIn("cheap-exploitation", report["role_counts"])
        self.assertIn("not one fixed construct", report["exploitation_score"]["reason"])

    def test_soluble_production_profile_still_uses_the_solubility_prescreen(self):
        report = self._run(_diverse(random.Random(3), 400), profile="soluble-production")
        self.assertEqual(report["exploitation_score"]["score"], "protein_sol")
        self.assertIn("cheap-exploitation", report["role_counts"])

    def test_the_shortlist_is_still_filled_when_exploitation_is_declined(self):
        sequences = _diverse(random.Random(4), 400)
        report = self._run(sequences, shortlist_size=100)
        self.assertEqual(report["rich_shortlist_candidates"], 100)
        self.assertEqual(sum(report["role_counts"].values()), 100)

    def test_conservation_gate_retains_the_conserved_candidates(self):
        rng = random.Random(5)
        sequences = _fixed_construct(rng, 400)
        report = self._run(sequences, shortlist_size=100)
        self.assertEqual(
            report["exploitation_score"]["score"], "consensus_conservation_blosum62"
        )
        kept = {
            line[1:].split()[0]
            for line in (self.workspace / "short.fasta").read_text(encoding="utf-8").splitlines()
            if line.startswith(">")
        }
        # The unmutated parent is the most conserved sequence in the library and
        # must survive a gate that claims to rank on conservation.
        self.assertIn("seq00000", kept)

    def test_results_are_deterministic(self):
        sequences = _fixed_construct(random.Random(6), 300)
        first = self._run(sequences)
        first_output = (self.workspace / "short.fasta").read_text(encoding="utf-8")
        second = self._run(sequences)
        self.assertEqual(first["role_counts"], second["role_counts"])
        self.assertEqual(
            first_output, (self.workspace / "short.fasta").read_text(encoding="utf-8")
        )


if __name__ == "__main__":
    unittest.main()
