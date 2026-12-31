"""The SGC Toronto flag was carried through three releases; it should stay resolved.

0.24 recorded a refit beating the shipped head by +0.4815 on 48 rows and said
plainly that the interval could not distinguish a real effect from a small-sample
one. Across 17 cluster-disjoint splits and 688 held rows the median delta is
-0.027 and the shipped head is ahead.

These tests pin the resolution, and pin the structural fact that made it hard:
0.3% of that corpus has no relative in its own training set.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPREAD = (
    ROOT / "validation" / "cluster-disjoint-retrain-0.24" / "developability"
    / "sgc-toronto-refit-spread.json"
)


def _load():
    if not SPREAD.is_file():
        raise unittest.SkipTest("the spread result is not present in this checkout")
    return json.loads(SPREAD.read_text(encoding="utf-8"))


class FlagResolutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spread = _load()

    def test_it_rests_on_more_than_the_original_48_rows(self):
        self.assertGreater(self.spread["held_rows_scored_in_total"], 48 * 5)
        self.assertGreater(self.spread["splits_scored"], 10)

    def test_the_refit_is_not_systematically_better(self):
        """The whole point of the flag: was the +0.48 real?"""

        self.assertLess(self.spread["delta"]["median"], 0.1)
        self.assertLess(
            self.spread["delta"]["favours_refit_on"],
            self.spread["delta"]["of_splits"] / 2,
        )

    def test_the_original_gap_sits_outside_the_distribution(self):
        original = self.spread["original_single_split_delta"]
        self.assertGreater(original, self.spread["delta"]["maximum"])
        self.assertIn("small-sample artefact", self.spread["verdict"])

    def test_the_shipped_head_is_ahead_on_median(self):
        self.assertGreater(
            self.spread["shipped_auc"]["median"], self.spread["refit_auc"]["median"]
        )

    def test_fit_to_fit_variability_is_what_was_measured(self):
        """Not row resampling, which is what the 0.24 interval did."""

        span = self.spread["delta"]["maximum"] - self.spread["delta"]["minimum"]
        self.assertGreater(span, 0.2, "the split-to-split spread should be visible")


class CorpusConstraintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spread = _load()

    def test_almost_none_of_the_corpus_is_unseen(self):
        """0.3% is the same fact as '71.7% of the test set leaks', from the other side."""

        clean = self.spread["rows_with_no_released_training_relative"]
        total = self.spread["corpus_rows"]
        self.assertLess(clean / total, 0.01)
        self.assertGreater(total, 50_000)

    def test_most_splits_could_not_supply_enough_held_rows(self):
        """Recorded so the thin resolution is not mistaken for a thorough one."""

        self.assertLess(self.spread["splits_scored"], self.spread["splits_attempted"] / 2)


class HeadCountTests(unittest.TestCase):
    """The published inventory said fifteen heads. It is twenty-eight.

    It was twenty-nine until 0.26 dropped a superseded model that nothing
    loaded, so this count tracks the shipped set rather than a fixed number.
    """

    def test_the_inventory_states_the_real_head_count(self):
        import gzip

        directory = ROOT / "src" / "protein_audit" / "model_data"
        total = 0
        for path in sorted(directory.glob("*.json.gz")):
            payload = json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))
            total += len(payload.get("heads", {})) or 1
        self.assertEqual(total, 28)
        inventory = ROOT / "validation" / "MODEL_INVENTORY.md"
        if not inventory.is_file():
            self.skipTest("the inventory is not present in this checkout")
        text = inventory.read_text(encoding="utf-8")
        self.assertIn("Twenty-eight trained heads", text)
        self.assertNotIn("Fifteen trained heads", text)


if __name__ == "__main__":
    unittest.main()
