import unittest

from protein_audit.signal import signal_peptide_evidence


class SignalTests(unittest.TestCase):
    def test_lysozyme_n_terminus_has_signal_peptide_like_evidence(self):
        sequence = "MKALIVLGLVLLSVTVQGKVFERCELARTLKRLGMDGY"
        metric, annotations = signal_peptide_evidence(sequence)
        self.assertTrue(metric.value["detected"])
        self.assertIn(18, metric.value["candidate_cleavage_after_positions"])
        self.assertEqual(annotations[0].annotation_id, "localization.signal_peptide_like")

    def test_acidic_non_hydrophobic_n_terminus_is_not_detected(self):
        metric, annotations = signal_peptide_evidence("MDEDEDEDEGSKTANQSTAA")
        self.assertFalse(metric.value["detected"])
        self.assertEqual(annotations, [])

    def test_tetracysteine_construct_is_not_misclassified_as_signal_peptide(self):
        metric, annotations = signal_peptide_evidence("MACDEFGHIKCCPGCCLMNPQRSTVWY")
        self.assertFalse(metric.value["detected"])
        self.assertEqual(annotations, [])

    def test_selenocysteine_window_is_skipped_without_crashing(self):
        metric, annotations = signal_peptide_evidence("MKRILUAVLLSAGASAAPVQA")
        self.assertIsInstance(metric.value["detected"], bool)
        self.assertEqual(metric.value["ambiguous_n_terminal_residue_count"], 1)
        self.assertGreater(metric.value["skipped_ambiguous_hydropathy_windows"], 0)
        self.assertIsInstance(annotations, list)


if __name__ == "__main__":
    unittest.main()
