"""The additivity claim behind mutation_interaction.py, with its control.

An unrecorded 0.88-0.94 was used to justify withholding the multi-site rank. The
figure is reachable - four of seven libraries land inside it - but the same
statistic computed on the measured outcomes lands in the same place, so the
model carries no excess additivity that resampling separates from zero.

These tests hold the control in place. A future run that reports the model's
additivity without the biology's would be back to a number with no scale, which
is how the suppression came to be written in the first place.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "validation" / "additivity-0.26" / "additivity.json"


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest(f"{RESULT.name} is not present in this checkout")
    return json.loads(RESULT.read_text(encoding="utf-8"))


class BaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_base_is_larger_than_the_claim_it_checks(self):
        summary = self.payload["summary"]
        self.assertGreater(summary["variants"], 3600)
        self.assertGreaterEqual(summary["libraries"], 5)

    def test_it_does_not_pretend_to_be_the_original_sample(self):
        self.assertIn("cannot", self.payload["not_the_original_sample"])
        self.assertFalse(
            self.payload["reproduction"].get("is_the_original_sample", False)
        )

    def test_every_library_reports_both_statistics(self):
        for entry in self.payload["per_assay"]:
            self.assertIsNotNone(entry["global_rank_score"], entry["assay"])
            self.assertIsNotNone(entry["measured"], entry["assay"])


class ClaimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_claimed_range_is_reachable(self):
        """It was not invented; some libraries really do sit at 0.88-0.94."""

        reproduction = self.payload["reproduction"]
        self.assertGreater(reproduction["libraries_inside_the_claimed_range"], 0)
        self.assertEqual(reproduction["claimed_range"], [0.88, 0.94])

    def test_the_claimed_range_is_not_representative(self):
        summary = self.payload["summary"]
        self.assertLess(summary["model_mean"], 0.88)
        self.assertLess(summary["model_range"][0], 0.7)


class ControlTests(unittest.TestCase):
    """Without the biology's additivity the model's additivity means nothing."""

    @classmethod
    def setUpClass(cls):
        cls.summary = _load()["summary"]

    def test_the_outcomes_are_measured_the_same_way(self):
        self.assertIn("measured_mean", self.summary)
        self.assertIn("measured_range", self.summary)

    def test_the_biology_is_about_as_additive_as_the_model(self):
        self.assertLess(
            abs(self.summary["model_mean"] - self.summary["measured_mean"]), 0.1
        )

    def test_the_excess_additivity_does_not_clear_zero(self):
        """The finding that does not support withholding the rank."""

        self.assertFalse(self.summary["excess_distinguishable_from_zero"])
        low, high = self.summary["excess_additivity_interval_95"]
        self.assertLess(low, 0.0)
        self.assertGreater(high, 0.0)

    def test_some_libraries_run_the_other_way(self):
        """On two the model is less additive than the biology, not more."""

        payload = _load()
        negative = [
            e for e in payload["per_assay"]
            if e["global_rank_score"] - e["measured"] < 0
        ]
        self.assertGreaterEqual(len(negative), 1)


if __name__ == "__main__":
    unittest.main()
