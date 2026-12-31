"""The RP3Net comparison, and the two ways it was described wrongly.

Two records reported RP3Net ahead of this package on the prospective constructs
and left it there; this project's summaries then called it the largest
unaddressed finding. Neither the gap nor the framing survived measurement. It is
+0.0099 with an interval spanning zero, and in the top quartile - where a plate
is actually drawn from - the package is ahead by a wide margin.

These tests keep both corrections attached to the numbers, so the AUC cannot be
quoted as a deficit again and the top-of-ranking reversal cannot be dropped.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "validation" / "rp3net-gap-0.27" / "rp3net-gap.json"
RECORD = ROOT / "validation" / "rp3net-gap-0.27" / "RP3NET_GAP.md"


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest("the gap payload is not present")
    return json.loads(RESULT.read_text(encoding="utf-8"))


class GapTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean = _load()["results"]["clean_93"]

    def test_the_gap_is_not_distinguishable_from_zero(self):
        gap = self.clean["rp3net_minus_package"]
        self.assertFalse(gap["distinguishable_from_zero"])
        self.assertLess(gap["interval_95"][0], 0.0)
        self.assertGreater(gap["interval_95"][1], 0.0)

    def test_the_payload_says_the_gap_is_not_real(self):
        self.assertFalse(_load()["gap_is_real"])

    def test_both_scopes_are_reported(self):
        results = _load()["results"]
        self.assertIn("all_97", results)
        self.assertIn("clean_93", results)


class TopOfRankingTests(unittest.TestCase):
    """AUC integrates a whole ranking; a plate takes the top of one."""

    @classmethod
    def setUpClass(cls):
        cls.clean = _load()["results"]["clean_93"]

    def test_the_package_is_ahead_in_the_top_quartile(self):
        top = self.clean["precision_at_top"]["25pct"]
        self.assertGreater(top["package"], top["rp3net"])

    def test_that_reverses_the_direction_of_the_auc(self):
        """The finding: the two metrics disagree in sign."""

        auc = self.clean["auc"]
        top = self.clean["precision_at_top"]["25pct"]
        self.assertGreater(auc["rp3net"], auc["package_production_rank"])
        self.assertGreater(top["package"], top["rp3net"])

    def test_precision_is_reported_at_more_than_one_depth(self):
        self.assertGreaterEqual(len(self.clean["precision_at_top"]), 2)


class BlendTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_blend_is_the_best_point_estimate_on_both_scopes(self):
        for scope in ("all_97", "clean_93"):
            auc = self.payload["results"][scope]["auc"]
            self.assertGreater(auc["equal_weight_rank_blend"], auc["rp3net"], scope)
            self.assertGreater(
                auc["equal_weight_rank_blend"], auc["package_production_rank"], scope
            )

    def test_the_blend_advantage_is_not_established(self):
        """Best point estimate is not the same as a measured improvement."""

        self.assertFalse(self.payload["blend_beats_rp3net"])

    def test_the_two_scores_are_independent_enough_to_blend(self):
        agreement = self.payload["results"]["clean_93"]["agreement_of_the_two_scores"]
        self.assertLess(agreement, 0.8, "near-identical scores would not blend usefully")


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RECORD.is_file():
            raise unittest.SkipTest("the record is not present")
        cls.text = RECORD.read_text(encoding="utf-8")

    def test_it_withdraws_the_earlier_framing(self):
        self.assertIn("was wrong", self.text)

    def test_it_says_not_to_change_the_ranking(self):
        self.assertIn("Nothing to the ranking", self.text)

    def test_it_names_the_binding_constraint(self):
        self.assertIn("more constructs", self.text)


if __name__ == "__main__":
    unittest.main()
