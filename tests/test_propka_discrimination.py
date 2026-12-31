"""A negative result about an optional extra, and the control that produced it.

PROPKA was proposed, built, and measured. It orders fitness no better than the
CA-neighbour-count proxy already shipped, and the one claim it uniquely supports
- introducing a charge at a buried position - collapses from -0.31 to -0.04 once
both arms are restricted to equally buried positions.

That collapse is the finding. Without the burial-matched control the flag looks
like a strong new signal, which is the same confound that made an earlier
supervision figure in this project wrong by a factor of three. These tests keep
the control attached to the headline so the -0.31 cannot be quoted alone.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = (
    ROOT / "validation" / "propka-discrimination-0.26" / "propka-discrimination.json"
)
RECORD = (
    ROOT / "validation" / "propka-discrimination-0.26" / "PROPKA_DISCRIMINATION.md"
)


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest("the discrimination payload is not present")
    return json.loads(RESULT.read_text(encoding="utf-8"))


class ScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_it_scored_most_of_the_held_assays(self):
        self.assertGreaterEqual(self.payload["assays_scored"], 25)
        self.assertEqual(self.payload["assays_available"], 38)

    def test_coverage_is_reported_because_pka_does_not_apply_everywhere(self):
        coverage = self.payload["mean_coverage_of_assay_variants"]
        self.assertGreater(coverage, 0.0)
        self.assertLess(coverage, 1.0, "pKa exists only at titratable positions")
        self.assertIn("titratable", self.payload["coverage_limit"])


class ComparisonTests(unittest.TestCase):
    """The extra is measured against what the package already computes."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_proxy_is_the_comparator(self):
        means = self.payload["mean_spearman"]
        self.assertIn("neighbour_count_proxy", means)
        self.assertIsNotNone(means["neighbour_count_proxy"])

    def test_propka_does_not_beat_the_proxy(self):
        self.assertFalse(self.payload["propka_beats_the_proxy"])
        comparison = self.payload["propka_minus_proxy"]
        self.assertFalse(comparison["distinguishable_from_zero"])

    def test_the_features_are_related_but_not_identical(self):
        """Equal performance is not the same as being the same feature."""

        agreement = self.payload["why_the_three_agree"]
        for key in ("mean_burial_vs_proxy", "mean_burial_vs_shift"):
            value = agreement[key]
            self.assertIsNotNone(value)
            self.assertLess(abs(value), 0.95, f"{key} would mean pure redundancy")


class ControlTests(unittest.TestCase):
    """The headline effect and the control that removes it, held together."""

    @classmethod
    def setUpClass(cls):
        cls.effect = _load()["buried_charge_effect"]

    def test_the_uncontrolled_effect_looks_substantial(self):
        self.assertLess(self.effect["mean_rank_biserial"], -0.1)

    def test_the_burial_matched_control_exists(self):
        self.assertIn("within_buried_positions", self.effect)
        self.assertGreater(
            self.effect["within_buried_positions"]["assays_measured"], 5
        )

    def test_the_effect_largely_disappears_under_the_control(self):
        """The finding: the flag was measuring burial, not charge."""

        uncontrolled = abs(self.effect["mean_rank_biserial"])
        controlled = abs(self.effect["within_buried_positions"]["mean_rank_biserial"])
        self.assertLess(controlled, uncontrolled / 3)

    def test_the_control_explains_what_it_separates(self):
        note = self.effect["within_buried_positions"]["note"]
        self.assertIn("burial restated", note)


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RECORD.is_file():
            raise unittest.SkipTest("the record is not present")
        cls.text = RECORD.read_text(encoding="utf-8")

    def test_it_states_the_negative_result_plainly(self):
        self.assertIn("It does not", self.text)

    def test_it_says_not_to_retrain_on_it(self):
        self.assertIn("do not retrain on it", self.text)

    def test_it_records_what_would_change_the_answer(self):
        self.assertIn("What would change this", self.text)


if __name__ == "__main__":
    unittest.main()
