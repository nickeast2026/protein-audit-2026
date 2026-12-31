"""The within-plate claim boundary must keep resting on a base that supports it.

`plate_ordering_limit` tells users the plate is a set rather than a ranking. It
was established on five landscapes and is re-tested here on 38 assays. These
tests hold the two things that would quietly invalidate it: an ordering that
actually wins, and an aggregation that reports a win from too few assays.

The second is not hypothetical. The first run of this analysis intersected assay
sets across orderings, collapsed from 38 assays to 3, and reported the opposite
conclusion on 8% of the data.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "validation" / "within-plate-0.26" / "within-plate-ordering.json"
BASELINE = "model_score"
CONTROL = "random_control"


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest(f"{RESULT.name} is not present in this checkout")
    return json.loads(RESULT.read_text(encoding="utf-8"))


def _by_name(payload):
    return {entry["ordering"]: entry for entry in payload["orderings"]}


class BaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_every_held_assay_holds_a_full_plate(self):
        self.assertEqual(self.payload["assays_with_a_full_plate"], 38)
        self.assertEqual(self.payload["plate_size"], 96)

    def test_the_baseline_is_scored_on_every_assay(self):
        self.assertEqual(_by_name(self.payload)[BASELINE]["assays"], 38)

    def test_orderings_are_not_intersected_into_a_pathological_subset(self):
        """The bug that produced the opposite conclusion on three assays."""

        scored = [e["assays"] for e in self.payload["orderings"]]
        self.assertGreaterEqual(max(scored), 38)
        full = [e for e in self.payload["orderings"] if e["assays"] == 38]
        self.assertGreaterEqual(len(full), 6)


class ConclusionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_no_ordering_beats_the_baseline(self):
        self.assertEqual(self.payload["orderings_beating_the_baseline"], [])

    def test_no_interval_clears_zero_on_the_positive_side_with_enough_assays(self):
        floor = self.payload["minimum_paired_assays"]
        for entry in self.payload["orderings"]:
            versus = entry.get("versus_baseline")
            if not versus or versus["paired_on"] < floor:
                continue
            self.assertLessEqual(
                versus["interval_95"][0], 0.0,
                f"{entry['ordering']} now beats the baseline; plate_ordering_limit "
                f"and the README both need revisiting",
            )

    def test_a_win_needs_a_meaningful_number_of_assays(self):
        self.assertGreaterEqual(self.payload["minimum_paired_assays"], 20)

    def test_the_single_substitution_ordering_is_flagged_as_underpowered(self):
        """mutation_count is constant where every variant carries one mutation."""

        entry = _by_name(self.payload)["mutation_count_fewest_first"]
        self.assertLess(entry["assays"], 10)
        self.assertIn("mutation_count_fewest_first", self.payload["underpowered_orderings"])


class ControlTests(unittest.TestCase):
    """A harness that cannot return zero on noise cannot be trusted elsewhere."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_random_control_is_near_zero(self):
        self.assertTrue(self.payload["control_is_near_zero"])
        self.assertLess(abs(_by_name(self.payload)[CONTROL]["mean_spearman"]), 0.05)

    def test_the_baseline_beats_the_random_control(self):
        control = _by_name(self.payload)[CONTROL]["versus_baseline"]
        self.assertLess(control["mean_difference"], 0.0)
        self.assertTrue(control["distinguishable_from_zero"])

    def test_the_margin_over_noise_is_recorded_as_narrow(self):
        """It clears zero by four ten-thousandths, and the write-up says so."""

        control = _by_name(self.payload)[CONTROL]["versus_baseline"]
        self.assertLess(control["interval_95"][1], 0.0)
        self.assertGreater(control["interval_95"][1], -0.01)


if __name__ == "__main__":
    unittest.main()
