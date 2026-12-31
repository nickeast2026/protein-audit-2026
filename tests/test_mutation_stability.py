import unittest

from protein_audit.mutation_stability import (
    FEATURE_COUNT,
    mutation_stability_features,
    predict_mutation_stability,
)


PARENT = (
    "MVKVYAPASSANMSVGFDVLGAAVTPVDGALLGDVVTVEAAETFSLNNLGRFADKLPSEPRENIVYQCWERFCQELG"
    "KQIPVAMTLEKNMPIGSGLGSSACSVVAALMAMNEHCGKPLNDTRLLALMGELEGRISGSIHYDNVAPCFLGGMQLM"
    "IEENDIISQQVPGFDEWLWVLAYPGIKVSTAEARAILPAQYRRQDCIAHGRHLAGFIHACYSRQPELAAKLMKDVIAE"
    "PYRERLLPGFRQARQAVAEIGAVASGISGSGPTLFALCDKPETAQRVADWLGKNYLQNQEGFVHICRLDTAGARVLEN"
)


class MutationStabilityTests(unittest.TestCase):
    def test_single_substitution_returns_separate_release_gated_heads(self):
        candidate = PARENT[:100] + "A" + PARENT[101:]
        features = mutation_stability_features(PARENT, candidate, position=101, ph=7.0)
        self.assertEqual(len(features), FEATURE_COUNT)
        result = predict_mutation_stability(PARENT, candidate)
        self.assertEqual(result["status"], "rankable_prediction")
        self.assertEqual(set(result["heads"]), {"delta_tm", "delta_delta_g"})
        self.assertIsNotNone(result["stabilizing_score_0_to_1"])
        self.assertEqual(result["heads"]["delta_tm"]["unit"], "degrees C")
        self.assertEqual(result["heads"]["delta_delta_g"]["unit"], "kcal/mol")

    def test_multi_mutant_and_de_novo_without_parent_are_not_invented(self):
        candidate = "A" + PARENT[1:100] + "A" + PARENT[101:]
        result = predict_mutation_stability(PARENT, candidate)
        self.assertEqual(result["status"], "out_of_domain")
        self.assertFalse(result["ranking_eligible"])
        self.assertIsNone(result["stabilizing_score_0_to_1"])


if __name__ == "__main__":
    unittest.main()
