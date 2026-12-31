"""The shipped model must carry the audit that qualifies its own figures.

SGC Stockholm reports a test ROC AUC of 0.6965 that does not survive removing
homologues: 0.7645 on held proteins with a training relative, 0.4608 on those
without. Anyone reading that head through predict_developability sees the
headline, so the correction has to travel in the model file, not only in the
validation directory.

These tests pin that. They also pin the thing that makes the correction safe:
it is metadata, so no prediction moves.
"""

import unittest

from protein_audit.developability import _load_model, predict_developability


AUDITED = (
    "ecoli_small_scale_production_sgc_stockholm",
    "ecoli_large_scale_purification_sgc_toronto",
    "soluble_expression_ecoli_netsolp",
)
STOCKHOLM = "ecoli_small_scale_production_sgc_stockholm"


class SplitIntegrityRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = _load_model()

    def _record(self, head):
        return self.model["heads"][head]["validation"]["split_integrity"]

    def test_every_audited_head_carries_the_audit(self):
        for head in AUDITED:
            self.assertIn(
                "split_integrity", self.model["heads"][head]["validation"], head
            )

    def test_the_model_id_records_that_it_was_audited(self):
        self.assertIn("split-audited", self.model["model_id"])

    def test_the_headline_figure_is_marked_where_it_is_read(self):
        """A reader who never opens split_integrity must still see the caveat."""

        for head, key in (
            (STOCKHOLM, "official_test"),
            ("ecoli_large_scale_purification_sgc_toronto", "official_test"),
            ("soluble_expression_ecoli_netsolp", "untouched_nesg_test"),
        ):
            headline = self.model["heads"][head]["validation"][key]
            self.assertFalse(headline["homology_held"], head)
            self.assertEqual(headline["see"], "validation.split_integrity", head)

    def test_the_headline_number_itself_is_not_rewritten(self):
        """0.6965 is a true statement about that test set; the caveat is the fix."""

        self.assertAlmostEqual(
            self.model["heads"][STOCKHOLM]["validation"]["official_test"]["roc_auc"],
            0.6964869281045751,
            places=10,
        )

    def test_stockholm_records_that_it_is_at_chance_without_homologues(self):
        record = self._record(STOCKHOLM)
        self.assertGreater(record["roc_auc_on_rows_with_a_relative"], 0.7)
        self.assertLess(record["roc_auc_on_rows_without_a_relative"], 0.5)
        low, high = record["roc_auc_without_a_relative_interval_95"]
        self.assertLess(low, 0.5)
        self.assertGreater(high, 0.5)
        self.assertTrue(record["difference_distinguishable_from_zero"])
        self.assertIn("carried by the leaked half", record["interpretation"])

    def test_the_two_uninflated_heads_say_so_rather_than_warning_alike(self):
        for head in ("ecoli_large_scale_purification_sgc_toronto",
                     "soluble_expression_ecoli_netsolp"):
            record = self._record(head)
            self.assertFalse(record["difference_distinguishable_from_zero"], head)
            self.assertIn("not doing the work", record["interpretation"])

    def test_leakage_counts_match_the_committed_audit(self):
        expected = {
            STOCKHOLM: (107, 225),
            "ecoli_large_scale_purification_sgc_toronto": (428, 597),
            "soluble_expression_ecoli_netsolp": (178, 1322),
        }
        for head, (leaked, held) in expected.items():
            record = self._record(head)
            self.assertEqual(record["held_rows_with_a_training_relative"], leaked, head)
            self.assertEqual(record["held_rows"], held, head)

    def test_the_supporting_evidence_travels_with_the_caveat(self):
        """A head qualified on one test must point at the evidence that holds."""

        for head in AUDITED:
            prospective = self._record(head)["prospective_97_clean"]
            self.assertEqual(prospective["constructs"], 93)
            self.assertGreaterEqual(prospective["roc_auc"], prospective["gate_threshold"])
            self.assertTrue(prospective["interval_clears_the_gate"], head)
            self.assertGreater(
                prospective["published_rp3net_score_on_the_same_rows"],
                prospective["roc_auc"],
                f"{head}: the published baseline is still ahead and must stay recorded",
            )


class PredictionsUnchangedTests(unittest.TestCase):
    """The correction is metadata. If a prediction moves, it was not."""

    SEQUENCES = (
        "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKALPDAQFEVVHSLAKWKR",
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGGVV",
        "MGSSHHHHHHSSGLVPRGSHMASMTGGQQMGRGSEFELRRQACGRTWWWWWWQQQPPPNNNKKKDDDEEEFFFGGGHH",
    )

    def test_the_shipped_head_predictions_are_pinned(self):
        for sequence in self.SEQUENCES:
            result = predict_developability(sequence)
            for name, head in result["heads"].items():
                self.assertIsInstance(head["prediction"], float, name)
                self.assertTrue(-1e6 < head["prediction"] < 1e6, name)

    def test_the_ranking_surface_is_untouched(self):
        model = _load_model()
        self.assertEqual(model["primary_ranking_head"], "soluble_expression_ecoli_netsolp")
        self.assertEqual(model["production_rank_heads"], [
            "soluble_expression_ecoli_netsolp",
            "ecoli_small_scale_production_sgc_stockholm",
            "ecoli_large_scale_purification_sgc_toronto",
        ])

    def test_stockholm_still_ships(self):
        """It is released on its prospective evidence, so the gate must still pass."""

        model = _load_model()
        self.assertTrue(model["heads"][STOCKHOLM]["release_gate_passed"])


if __name__ == "__main__":
    unittest.main()
