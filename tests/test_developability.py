import unittest

from protein_audit.developability import predict_developability


ECOLI_HOMOSERINE_KINASE = (
    "MVKVYAPASSANMSVGFDVLGAAVTPVDGALLGDVVTVEAAETFSLNNLGRFADKLPSEPRENIVYQCWERFCQELG"
    "KQIPVAMTLEKNMPIGSGLGSSACSVVAALMAMNEHCGKPLNDTRLLALMGELEGRISGSIHYDNVAPCFLGGMQLM"
    "IEENDIISQQVPGFDEWLWVLAYPGIKVSTAEARAILPAQYRRQDCIAHGRHLAGFIHACYSRQPELAAKLMKDVIAE"
    "PYRERLLPGFRQARQAVAEIGAVASGISGSGPTLFALCDKPETAQRVADWLGKNYLQNQEGFVHICRLDTAGARVLEN"
)


class DevelopabilityPrescreenTests(unittest.TestCase):
    def test_bundled_model_returns_separate_endpoint_heads(self):
        result = predict_developability(ECOLI_HOMOSERINE_KINASE)
        self.assertIn(result["status"], {"rankable_prediction", "low_support_prediction"})
        self.assertEqual(
            set(result["heads"]), {
                "soluble_expression", "soluble_expression_ecoli_netsolp",
                "ecoli_purification_usability_netsolp",
                "ecoli_small_scale_production_sgc_stockholm",
                "ecoli_large_scale_purification_sgc_toronto",
                "thermal_stability", "thermal_stability_cross_species"
            }
        )
        self.assertEqual(result["primary_ranking_head"], "soluble_expression_ecoli_netsolp")
        self.assertTrue(result["production_rank_eligible"])
        self.assertGreaterEqual(result["production_rank_score_0_to_1"], 0.0)
        self.assertLessEqual(result["production_rank_score_0_to_1"], 1.0)
        self.assertIn("not probability", result["production_rank_definition"])
        self.assertEqual(
            result["heads"]["soluble_expression_ecoli_netsolp"]["unit"], "probability"
        )
        self.assertEqual(
            result["heads"]["ecoli_small_scale_production_sgc_stockholm"]["unit"],
            "probability",
        )
        self.assertEqual(
            result["heads"]["ecoli_large_scale_purification_sgc_toronto"]["unit"],
            "probability",
        )
        self.assertEqual(result["heads"]["soluble_expression"]["unit"], "%")
        self.assertEqual(result["heads"]["thermal_stability"]["unit"], "degrees C")
        self.assertEqual(
            result["heads"]["thermal_stability_cross_species"]["unit"], "degrees C"
        )
        self.assertNotIn("activity", result["score_definition"].lower())

    def test_noncanonical_sequence_abstains(self):
        result = predict_developability("MPEPTIDEX")
        self.assertEqual(result["status"], "out_of_domain")
        self.assertFalse(result["ranking_eligible"])
        self.assertIsNone(result["prescreen_score_0_to_1"])

    def test_very_short_sequence_is_reported_but_not_ranked(self):
        result = predict_developability("ACDEFGHIK")
        self.assertEqual(result["status"], "low_support_prediction")
        self.assertFalse(result["ranking_eligible"])
        self.assertIsNone(result["prescreen_score_0_to_1"])
        self.assertFalse(result["production_rank_eligible"])
        self.assertIsNone(result["production_rank_score_0_to_1"])


if __name__ == "__main__":
    unittest.main()
