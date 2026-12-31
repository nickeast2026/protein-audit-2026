import io
import unittest

from protein_audit.evolution import (
    EVOLUTION_FEATURE_COUNT,
    build_weighted_profile,
    evolution_features,
    explain_evolution,
    iter_a2m_sequences,
)
from protein_audit.evolution_fitness import _load_model


class EvolutionTests(unittest.TestCase):
    def test_a2m_insertions_are_removed_and_weights_are_retained(self):
        text = io.StringIO(">target\nACdDE\n>close\nACeDE\n>far\nAT-E\n")
        profile = build_weighted_profile(
            iter_a2m_sequences(text), weights=[1.0, 0.5, 0.25], full_sequence_start=10
        )
        self.assertEqual(profile["full_sequence_start"], 10)
        self.assertEqual(profile["full_sequence_end"], 14)
        self.assertEqual(profile["sequence_count"], 3)
        self.assertAlmostEqual(profile["effective_sequence_count"], 1.75)
        self.assertEqual(profile["positions"]["10"]["reference"], "A")

    def test_features_preserve_coverage_and_direction(self):
        profile = build_weighted_profile(
            ["ACDE", "ACDE", "ACEE", "ACDE"], full_sequence_start=1
        )
        conservative = evolution_features(profile, "D3E")
        unlikely = evolution_features(profile, "C2W")
        self.assertEqual(len(conservative), EVOLUTION_FEATURE_COUNT)
        self.assertEqual(conservative[2], 1.0)
        self.assertGreater(conservative[3], unlikely[3])
        evidence = explain_evolution(profile, "D3E")
        self.assertTrue(evidence["applicable"])
        self.assertIn(evidence["support"], {"moderate_support", "well_supported"})

    def test_outside_profile_is_unavailable_not_bad(self):
        profile = build_weighted_profile(["ACDE", "ACDE"], full_sequence_start=20)
        evidence = explain_evolution(profile, "A1V")
        self.assertFalse(evidence["applicable"])
        self.assertEqual(evidence["support"], "unavailable")

    def test_bundled_combined_model_is_release_gated(self):
        model = _load_model(None)
        self.assertTrue(model["release_gate_passed"])
        self.assertTrue(model["heads"]["global"]["release_gate_passed"])
        self.assertFalse(model["evolution_signal_gate_passed"])


if __name__ == "__main__":
    unittest.main()
