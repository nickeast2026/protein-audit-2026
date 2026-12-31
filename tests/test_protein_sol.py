import unittest

from protein_audit.protein_sol import predict_protein_sol, protein_sol_metrics


P00547 = (
    "MVKVYAPASSANMSVGFDVLGAAVTPVDGALLGDVVTVEAAETFSLNNLGRFADKLPSEPRENIVYQCWERFCQELG"
    "KQIPVAMTLEKNMPIGSGLGSSACSVVAALMAMNEHCGKPLNDTRLLALMGELEGRISGSIHYDNVAPCFLGGMQLM"
    "IEENDIISQQVPGFDEWLWVLAYPGIKVSTAEARAILPAQYRRQDCIAHGRHLAGFIHACYSRQPELAAKLMKDVIAE"
    "PYRERLLPGFRQARQAVAEIGAVASGISGSGPTLFALCDKPETAQRVADWLGKNYLQNQEGFVHICRLDTAGARVLEN"
)
LYSOZYME = (
    "MKALIVLGLVLLSVTVQGKVFERCELARTLKRLGMDGYRGISLANWMCLAKWESGYNTRATNYNAGDRSTDYGIFQI"
    "NSRYWCNDGKTPGAVNACHLSCSALLQDNIADAVACAKRVVRDPQGIRAWVAWRNRCQNRDVRQYVQGCGV"
)


class ProteinSolTests(unittest.TestCase):
    def test_reproduces_bundled_p00547_reference(self):
        result = predict_protein_sol(P00547)
        self.assertAlmostEqual(result["fitted_percent_solubility"], 41.535, places=3)
        self.assertAlmostEqual(result["scaled_score_0_to_1"], 0.336, places=3)

    def test_reproduces_bundled_lysozyme_reference(self):
        result = predict_protein_sol(LYSOZYME)
        self.assertAlmostEqual(result["fitted_percent_solubility"], 64.448, places=3)
        self.assertAlmostEqual(result["scaled_score_0_to_1"], 0.548, places=3)

    def test_ambiguous_sequence_is_explicitly_not_calculated(self):
        metric = protein_sol_metrics("ACDEX")[0]
        self.assertIsNone(metric.value)
        self.assertEqual(metric.evidence_level, "not calculated")


if __name__ == "__main__":
    unittest.main()
