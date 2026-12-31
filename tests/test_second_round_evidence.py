"""The committed second-round evidence base must keep saying what the docs say.

The 0.24 record rested on five orderings across thirty cases. Two statements made
on that base did not survive a larger one, and both were corrections rather than
refinements: "assaying the best-ranked wells first was never supportable" and
"abstention on shuffled outcomes: 100%". These tests pin the replacement figures
so the same thing cannot happen quietly again.
"""

import json
import unittest
from pathlib import Path

from protein_audit.second_round import MINIMUM_SUPPORTED_LOWER_BOUND, order_next_round


ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "validation" / "second-round-0.25" / "second-round-evidence.json"


def _load():
    if not EVIDENCE.is_file():
        raise unittest.SkipTest("the evidence base is not present in this checkout")
    return json.loads(EVIDENCE.read_text(encoding="utf-8"))


class EvidenceBaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence = _load()

    def test_the_base_is_the_larger_one(self):
        self.assertEqual(self.evidence["assays"], 38)
        self.assertGreaterEqual(self.evidence["cases"], 400)
        self.assertIn("second-round-0.24", self.evidence["supersedes"])

    def test_every_ordering_it_offered_was_positive(self):
        self.assertEqual(
            self.evidence["positive_orderings"], self.evidence["orderings_offered"]
        )
        self.assertGreater(self.evidence["orderings_offered"], 30)

    def test_it_declines_far_more_often_than_it_answers(self):
        """Willingness to abstain is the feature, not a shortfall."""

        self.assertLess(
            self.evidence["orderings_offered"], self.evidence["cases"] * 0.2
        )

    def test_both_bands_are_represented(self):
        self.assertGreater(self.evidence["certified"], 0)
        self.assertGreater(self.evidence["unvalidated"], 0)
        self.assertEqual(
            self.evidence["certified"] + self.evidence["unvalidated"],
            self.evidence["orderings_offered"],
        )

    def test_the_gate_recorded_is_the_gate_that_ships(self):
        self.assertEqual(
            self.evidence["gate_lower_bound"], MINIMUM_SUPPORTED_LOWER_BOUND
        )


class CorrectedClaimTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence = _load()

    def test_the_prefix_design_is_not_never_supportable(self):
        """0 of 15 on five landscapes; 12 orderings, all positive, on 38."""

        prefix = self.evidence["by_design"]["prefix"]
        self.assertGreater(prefix["cases"], 0)
        self.assertEqual(prefix["positive"], prefix["cases"])

    def test_the_random_design_still_qualifies_more_often_and_calibrates_better(self):
        prefix = self.evidence["by_design"]["prefix"]
        random_design = self.evidence["by_design"]["random"]
        self.assertGreater(random_design["cases"], prefix["cases"])
        self.assertGreater(
            random_design["median_calibration_gap"], prefix["median_calibration_gap"]
        )

    def test_shuffled_abstention_is_a_rate_and_not_a_hundred_percent(self):
        """The earlier 100% was true of 30 controls and was not the rate."""

        self.assertGreater(self.evidence["shuffled_controls"], 400)
        self.assertGreater(self.evidence["shuffled_abstention_rate"], 0.99)
        self.assertLess(self.evidence["shuffled_abstention_rate"], 1.0)

    def test_the_module_no_longer_claims_the_prefix_design_never_works(self):
        source = (ROOT / "src" / "protein_audit" / "second_round.py").read_text("utf-8")
        self.assertNotIn("never was supportable", source)
        self.assertNotIn("was never supportable at any budget", source)


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.evidence = _load()

    def test_calibration_improves_with_more_assayed_wells(self):
        """The most actionable finding in the base: assay most of the plate."""

        small = self.evidence["by_budget"]["24"]["median_calibration_gap"]
        large = self.evidence["by_budget"]["72"]["median_calibration_gap"]
        self.assertLess(small, large)
        self.assertGreater(large, -0.1)

    def test_the_advice_to_assay_most_of_the_plate_reaches_the_payload(self):
        import random as _random

        generator = _random.Random(5)
        measured = []
        for index in range(64):
            first = generator.uniform(-1.0, 1.0)
            measured.append({
                "sequence_id": f"s{index}",
                "a": f"{first:.6f}",
                "b": f"{generator.uniform(-1.0, 1.0):.6f}",
                "outcome": 2.0 * first + generator.gauss(0.0, 0.25),
            })
        result = order_next_round(
            measured, measured[:10],
            outcomes={row["sequence_id"]: row["outcome"] for row in measured},
            endpoint_column="outcome",
        )
        self.assertIn("72", result["assay_design_note"])
        # The budget advice lives in the design note; the calibration note now
        # points at the empirical prior rather than repeating budget figures that
        # described a claim which turned out not to predict anything.
        self.assertIn("24 wells", result["assay_design_note"])


if __name__ == "__main__":
    unittest.main()
