import unittest

from protein_audit.mutation_fitness import (
    FEATURE_DIMENSION,
    mutation_fitness_features,
    parse_proteingym_mutations,
    predict_mutation_fitness,
    reconstruct_reference,
)


PARENT = "MKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPQAA"


class MutationFitnessTests(unittest.TestCase):
    def test_proteingym_notation_and_reference_reconstruction_are_strict(self):
        mutations = parse_proteingym_mutations("K2V:Y5F")
        self.assertEqual(mutations, [(2, "K", "V"), (5, "Y", "F")])
        candidate = "MVTARIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPQ"
        self.assertIsNone(reconstruct_reference(candidate, mutations))

    def test_bundled_model_scores_only_parent_relative_substitutions(self):
        candidate = PARENT[:10] + "A" + PARENT[11:]
        features = mutation_fitness_features(PARENT, candidate)
        self.assertTrue(features)
        self.assertTrue(all(0 <= index < FEATURE_DIMENSION for index in features))
        result = predict_mutation_fitness(PARENT, candidate)
        self.assertEqual(result["status"], "rankable_prediction")
        self.assertTrue(result["ranking_eligible"])
        self.assertGreaterEqual(result["fitness_probability_0_to_1"], 0.0)
        self.assertLessEqual(result["fitness_probability_0_to_1"], 1.0)
        self.assertGreaterEqual(result["fitness_rank_score_0_to_1"], 0.0)
        self.assertLessEqual(result["fitness_rank_score_0_to_1"], 1.0)
        self.assertEqual(
            set(result["endpoint_heads"]),
            {"global", "activity", "binding", "expression", "stability", "organismal_fitness"},
        )

    def test_indels_and_reference_free_cases_do_not_receive_mutation_confidence(self):
        result = predict_mutation_fitness(PARENT, PARENT + "A")
        self.assertEqual(result["status"], "out_of_domain")
        self.assertFalse(result["ranking_eligible"])
        self.assertIsNone(result["fitness_probability_0_to_1"])


if __name__ == "__main__":
    unittest.main()
