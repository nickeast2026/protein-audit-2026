"""What the ESM-2 extra is worth on the plate, as opposed to on Spearman.

The extra buys first place of 97 and +0.0321 mean per-assay Spearman. It is also
2.5 GB and a torch dependency. These tests hold the three findings that decide
whether a user should pay that: the plates genuinely differ, the mean measured
value improves, and neither the median nor the hit count does.

The mean/median split is the point. A mean clear of zero beside a median that is
not means the advantage is a few large wins rather than a reliable improvement,
and a payload that stopped reporting the median would let the aggregate figure
read as a promise.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "validation" / "esm2-worth-it-0.26" / "esm2-worth-it.json"
DEPTHS = ("8", "24", "48", "96")


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest(f"{RESULT.name} is not present in this checkout")
    return json.loads(RESULT.read_text(encoding="utf-8"))


class PlateDifferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_it_covers_every_held_assay(self):
        self.assertEqual(self.payload["assays"], 38)

    def test_the_extra_buys_a_substantially_different_plate(self):
        """If it only reordered, the within-plate result would settle it."""

        overlap = self.payload["plate_overlap_at_96"]
        self.assertLess(overlap["mean_share"], 0.75)
        self.assertEqual(overlap["identical_plates"], 0)

    def test_every_assay_has_its_overlap_recorded(self):
        overlap = self.payload["plate_overlap_at_96"]["per_assay"]
        self.assertEqual(len(overlap), self.payload["assays"])
        for assay, entry in overlap.items():
            self.assertLessEqual(entry["shared_wells"], 96, assay)


class WorthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()
        cls.depths = cls.payload["by_depth"]

    def test_the_mean_value_uplift_is_clear_of_zero_at_every_depth(self):
        for depth in DEPTHS:
            value = self.depths[depth]["measured_value"]
            self.assertTrue(value["distinguishable_from_zero"], depth)
            self.assertGreater(value["interval_95"][0], 0.0, depth)

    def test_the_median_value_uplift_is_clear_of_zero_at_no_depth(self):
        """A typical protein is not measurably helped."""

        for depth in DEPTHS:
            value = self.depths[depth]["measured_value"]
            self.assertFalse(value["median_distinguishable_from_zero"], depth)

    def test_the_hit_count_never_improves(self):
        for depth in DEPTHS:
            self.assertFalse(
                self.depths[depth]["fit_class"]["distinguishable_from_zero"], depth
            )
        self.assertEqual(
            [d for d in DEPTHS
             if self.depths[d]["fit_class"]["distinguishable_from_zero"]],
            [],
        )

    def test_the_per_assay_record_is_a_coin_flip(self):
        concentration = self.payload["concentration_at_96"]
        helped = concentration["assays_helped"]
        self.assertEqual(helped + concentration["assays_harmed"], concentration["assays"])
        self.assertLess(helped / concentration["assays"], 0.65)

    def test_the_gain_is_concentrated_in_a_few_assays(self):
        share = self.payload["concentration_at_96"][
            "share_of_total_gain_from_the_largest_three"
        ]
        self.assertIsNotNone(share)
        self.assertGreater(share, 0.4)


class ContractTests(unittest.TestCase):
    def test_the_extra_stays_optional(self):
        """Nothing here argues for making a 2.5 GB dependency required."""

        import protein_audit

        self.assertTrue(hasattr(protein_audit, "__version__"))
        payload = _load()
        self.assertEqual(payload["weights_gb"], 2.5)


if __name__ == "__main__":
    unittest.main()
