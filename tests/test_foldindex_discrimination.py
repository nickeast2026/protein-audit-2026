"""FoldIndex measured against the features it would have joined.

The disorder module was implemented because metapredict cannot be installed on
Windows. Availability is not usefulness, and FoldIndex is a linear combination
of mean hydrophobicity and absolute net charge - both of which this package
already computes per variant. The measurement says it adds nothing.

These tests hold that verdict and the two comparisons behind it, so the module
cannot quietly acquire a claim it did not earn.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = (
    ROOT / "validation" / "foldindex-discrimination-0.26"
    / "foldindex-discrimination.json"
)
RECORD = (
    ROOT / "validation" / "foldindex-discrimination-0.26"
    / "FOLDINDEX_DISCRIMINATION.md"
)


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest("the discrimination payload is not present")
    return json.loads(RESULT.read_text(encoding="utf-8"))


class ScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_every_held_assay_was_scored(self):
        self.assertEqual(self.payload["assays_scored"], 38)
        self.assertEqual(self.payload["assays_available"], 38)

    def test_no_variant_disagreed_with_its_parent_sequence(self):
        """A mismatch would mean the window was built on the wrong residue."""

        mismatched = sum(
            e.get("mismatched_against_parent", 0)
            for e in self.payload["per_assay"] if "skipped" not in e
        )
        self.assertEqual(mismatched, 0)


class ComparisonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_it_is_compared_against_features_already_shipped(self):
        means = self.payload["mean_spearman"]
        self.assertIsNotNone(means["mean_hydrophobicity_delta"])
        self.assertIsNotNone(means["burial_proxy"])

    def test_the_variant_level_feature_adds_nothing(self):
        comparison = self.payload["delta_minus_hydrophobicity"]
        self.assertFalse(comparison["distinguishable_from_zero"])
        self.assertFalse(self.payload["foldindex_adds_signal"])

    def test_the_position_level_feature_is_clearly_worse(self):
        """Disorder in a window is a poor guide to which position tolerates change."""

        comparison = self.payload["local_minus_burial_proxy"]
        self.assertTrue(comparison["distinguishable_from_zero"])
        self.assertLess(comparison["interval_95"][1], 0.0)

    def test_the_overlap_is_physical_rather_than_arithmetic(self):
        """Equal performance without being the same number."""

        correlation = self.payload["delta_vs_hydrophobicity_correlation"]
        self.assertGreater(correlation, 0.3)
        self.assertLess(correlation, 0.95)


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RECORD.is_file():
            raise unittest.SkipTest("the record is not present")
        cls.text = RECORD.read_text(encoding="utf-8")

    def test_it_keeps_the_module_as_evidence_only(self):
        self.assertIn("do not put it in the ranking", self.text)

    def test_it_records_the_pattern_across_both_extras(self):
        self.assertIn("PROPKA", self.text)

    def test_it_states_what_would_change_the_answer(self):
        self.assertIn("What would change this", self.text)


if __name__ == "__main__":
    unittest.main()
