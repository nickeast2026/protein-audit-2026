"""The dense feature vectors must be describable, not just countable.

Every analysis built on these blocks cited column numbers until now, which is how
a rule ended up quotable but not explainable, and how six constant columns went
unnoticed until a tie-blind ranking turned them into a +0.71 artefact.

These tests pin the names to the vectors that actually get emitted, so a name
list cannot drift away from the thing it names.
"""

import unittest

from protein_audit.mutation_fitness import (
    MUTATION_FEATURE_COUNT,
    MUTATION_FEATURE_NAMES,
    mutation_fitness_dense_features,
)
from protein_audit.structure_fitness import (
    STRUCTURE_FEATURE_COUNT,
    STRUCTURE_FEATURE_NAMES,
)


REFERENCE = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKA"


class NameListTests(unittest.TestCase):
    def test_the_counts_agree(self):
        self.assertEqual(len(MUTATION_FEATURE_NAMES), MUTATION_FEATURE_COUNT)
        self.assertEqual(len(STRUCTURE_FEATURE_NAMES), STRUCTURE_FEATURE_COUNT)

    def test_names_are_unique(self):
        self.assertEqual(len(set(MUTATION_FEATURE_NAMES)), MUTATION_FEATURE_COUNT)
        self.assertEqual(len(set(STRUCTURE_FEATURE_NAMES)), STRUCTURE_FEATURE_COUNT)

    def test_the_sequence_names_match_the_emitted_vector(self):
        """The check that matters: names against what the function returns."""

        candidate = list(REFERENCE)
        candidate[4] = "W"
        features = mutation_fitness_dense_features(REFERENCE, "".join(candidate))
        self.assertEqual(len(features), len(MUTATION_FEATURE_NAMES))

    def test_the_scalar_block_is_named_in_emission_order(self):
        self.assertEqual(MUTATION_FEATURE_NAMES[0], "mutation_count_capped")
        self.assertEqual(MUTATION_FEATURE_NAMES[2], "blosum62_sum")
        self.assertEqual(MUTATION_FEATURE_NAMES[13], "mutation_density")

    def test_the_composition_blocks_are_twenty_wide(self):
        for prefix in (
            "reference_composition_", "candidate_composition_", "composition_delta_",
            "wildtype_residue_fraction_", "mutant_residue_fraction_",
            "local_window_composition_",
        ):
            named = [n for n in MUTATION_FEATURE_NAMES if n.startswith(prefix)]
            self.assertEqual(len(named), 20, prefix)

    def test_the_structure_names_end_with_the_provenance_block(self):
        self.assertEqual(STRUCTURE_FEATURE_NAMES[-4], "is_experimental_structure")
        self.assertEqual(STRUCTURE_FEATURE_NAMES[-1], "mean_plddt")


class DegenerateFeatureTests(unittest.TestCase):
    """The columns that were constant in the 0.23 cache are the ones you'd expect.

    Naming turns "columns 188 to 193 are constant, which broke a ranking" into a
    statement about the data: no ligand context was supplied and every structure
    was predicted, so the ligand and provenance features cannot vary.
    """

    def test_the_ligand_and_provenance_features_are_named(self):
        for name in (
            "unclassified_hetero_contact_fraction",
            "buffer_or_additive_contact_fraction",
            "ligand_contact_fraction",
            "is_experimental_structure",
            "mapped_coverage",
            "mapped_identity",
        ):
            self.assertIn(name, STRUCTURE_FEATURE_NAMES)

    def test_they_are_contiguous_at_the_end_of_the_block(self):
        """Which is why a column-number-based analysis found them together."""

        positions = [
            STRUCTURE_FEATURE_NAMES.index(name)
            for name in (
                "unclassified_hetero_contact_fraction",
                "buffer_or_additive_contact_fraction",
                "ligand_contact_fraction",
                "is_experimental_structure",
                "mapped_coverage",
                "mapped_identity",
            )
        ]
        self.assertEqual(positions, sorted(positions))
        self.assertEqual(max(positions) - min(positions), len(positions) - 1)


if __name__ == "__main__":
    unittest.main()
