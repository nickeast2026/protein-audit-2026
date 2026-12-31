"""Size beside score, so neither can be quoted without the other.

The head-to-head ranks scorers and is silent about what they cost to hold. That
silence favours the largest artifact, because a rank is the one number on which
2.43 GB of weights looks unambiguously good.

These tests hold the three facts that survive putting the cost back: the biggest
model is not the best one, the smallest artifact in the table beats it, and the
marginal gain from the weights does not reach the plate.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "validation" / "size-vs-score-0.26" / "size-vs-score.json"
ENSEMBLE = (
    ROOT / "src" / "protein_audit" / "model_data"
    / "evolution_structure_mutation_fitness_v1.json.gz"
)
GB = 1024 ** 3


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest(f"{RESULT.name} is not present in this checkout")
    return json.loads(RESULT.read_text(encoding="utf-8"))


def _row(payload, prefix):
    return next(r for r in payload["rows"] if r["model"].startswith(prefix))


class SizeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_recorded_ensemble_size_is_the_file_on_disk(self):
        """A size quoted from memory is the thing this file exists to prevent."""

        if not ENSEMBLE.is_file():
            self.skipTest("the shipped ensemble is not present")
        recorded = _row(self.payload, "protein-audit ensemble (shipped)")["bytes"]
        self.assertEqual(recorded, ENSEMBLE.stat().st_size)

    def test_the_ensemble_still_fits_the_artifact_budget(self):
        size = _row(self.payload, "protein-audit ensemble (shipped)")["bytes"]
        self.assertLess(size, 150 * 1024 * 1024)

    def test_the_weights_could_never_ship_in_a_wheel(self):
        """Which is why they are an external asset and the extra stays optional."""

        size = _row(self.payload, "ESM-2 650M alone")["bytes"]
        self.assertGreater(size, 150 * 1024 * 1024)
        self.assertGreater(size, GB)

    def test_the_shared_feature_pipeline_is_declared_as_uncounted(self):
        self.assertIn("feature pipeline", self.payload["excluded_from_every_row"])


class OrderingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()
        cls.comparison = cls.payload["comparison"]

    def test_the_biggest_model_is_not_the_best_one(self):
        self.assertTrue(self.comparison["smaller_model_wins_alone"])
        self.assertGreater(self.comparison["gap_when_each_is_used_alone"], 0.0)

    def test_the_size_ratio_is_recorded_in_thousands(self):
        self.assertGreater(self.comparison["size_ratio"], 1000)

    def test_the_rule_outscores_the_language_model(self):
        """362 bytes of component names against 650 million parameters."""

        rule = _row(self.payload, "stdlib rule")
        esm2 = _row(self.payload, "ESM-2 650M alone")
        self.assertLess(rule["bytes"], 1024)
        self.assertGreater(rule["mean_spearman"], esm2["mean_spearman"])

    def test_every_row_is_above_the_blosum_floor(self):
        floor = _row(self.payload, "BLOSUM62")["mean_spearman"]
        for row in self.payload["rows"]:
            if row["model"].startswith("BLOSUM62"):
                continue
            self.assertGreater(row["mean_spearman"], floor, row["model"])


class MarginalGainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.gain = _load()["comparison"]["marginal_gain_from_adding_esm2"]

    def test_the_weights_do_improve_the_ranking(self):
        self.assertGreater(self.gain["mean_spearman"], 0.0)
        self.assertGreater(self.gain["median_spearman"], 0.0)

    def test_the_weights_do_not_improve_the_plate(self):
        self.assertFalse(self.gain["fit_class_distinguishable_from_zero"])

    def test_the_cost_per_unit_of_gain_is_recorded(self):
        cost = _load()["comparison"]["bytes_per_thousandth_of_mean_spearman"]
        self.assertIsNotNone(cost)
        self.assertGreater(cost, 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
