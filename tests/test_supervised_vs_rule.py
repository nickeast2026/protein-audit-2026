"""The decision to keep the supervised ranking path must stay measured.

A +0.0129 gap made deleting the trained ensemble look reasonable. It compared a
stdlib ensemble against a rule whose strongest component needs 2.5 GB of ESM-2
weights, and the comparison that removed that confound moved the answer by more
than three times the original gap.

These tests hold the parts of that result a future change could quietly undo: the
stdlib-to-stdlib margin, its interval, and the fact that the two metrics disagree
in opposite directions, which is the whole reason both are reported.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "validation" / "supervised-vs-rule-0.26" / "supervised-vs-rule.json"
RELEASED = "supervised stdlib (released)"
RULE_STDLIB = "rule stdlib"
RULE_ESM2 = "rule + ESM-2"
SUPERVISED_ESM2 = "supervised + ESM-2"


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest(f"{RESULT.name} is not present in this checkout")
    return json.loads(RESULT.read_text(encoding="utf-8"))


class ScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_it_uses_the_whole_held_set(self):
        self.assertEqual(self.payload["held_assays"], 38)
        self.assertEqual(self.payload["held_variants"], 119212)

    def test_the_plate_metric_covers_every_assay(self):
        """A 96-well uplift is only defined where the assay holds 96 variants."""

        self.assertEqual(
            self.payload["assays_with_a_full_plate"], self.payload["held_assays"]
        )

    def test_the_stdlib_rule_used_no_esm2_component(self):
        components = [c["name"] for c in self.payload["rules"]["stdlib"]["components"]]
        self.assertTrue(components)
        for name in components:
            self.assertFalse(name.startswith("esm2:"), name)

    def test_the_esm2_rule_reproduces_the_published_figure_exactly(self):
        """Nothing else in the file is trustworthy if this drifts."""

        check = self.payload["published_rule_check"]
        self.assertEqual(check["absolute_difference"], 0.0)
        self.assertAlmostEqual(
            check["reproduced_under_the_published_convention"], check["recorded"], places=12
        )


class MarginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()
        cls.paired = cls.payload["paired_against_released"]

    def test_supervision_beats_the_stdlib_rule_on_every_metric(self):
        for metric in ("spearman", "measured_uplift_at_96", "fit_class_uplift_at_96"):
            result = self.paired[RULE_STDLIB][metric]
            self.assertTrue(result["distinguishable_from_zero"], metric)
            self.assertLess(result["interval_95"][1], 0.0, metric)

    def test_the_stdlib_margin_is_larger_than_the_cross_boundary_gap(self):
        """+0.0129 was the confounded number; the honest one is several times it."""

        stdlib = -self.paired[RULE_STDLIB]["spearman"]["mean_difference"]
        with_esm2 = -self.paired[RULE_ESM2]["spearman"]["mean_difference"]
        self.assertGreater(stdlib, 0.03)
        self.assertGreater(stdlib, with_esm2 * 3)

    def test_the_released_path_wins_most_assays_against_the_stdlib_rule(self):
        result = self.paired[RULE_STDLIB]["spearman"]
        self.assertLessEqual(result["wins"], 10)
        self.assertEqual(result["of"], 38)

    def test_the_plate_cost_is_a_meaningful_share_of_the_enrichment(self):
        enrichment = self.payload["mean_fit_class_uplift_at_96"][RELEASED]
        cost = -self.paired[RULE_STDLIB]["fit_class_uplift_at_96"]["mean_difference"]
        self.assertGreater(cost / enrichment, 0.15)


class MetricDisagreementTests(unittest.TestCase):
    """Both metrics are reported because each one alone gives a wrong answer."""

    @classmethod
    def setUpClass(cls):
        cls.paired = _load()["paired_against_released"]

    def test_spearman_alone_would_clear_the_esm2_rule(self):
        spearman = self.paired[RULE_ESM2]["spearman"]
        plate = self.paired[RULE_ESM2]["fit_class_uplift_at_96"]
        self.assertFalse(spearman["distinguishable_from_zero"])
        self.assertTrue(plate["distinguishable_from_zero"])
        self.assertLess(plate["interval_95"][1], 0.0)

    def test_spearman_alone_would_oversell_adding_esm2_to_the_ensemble(self):
        spearman = self.paired[SUPERVISED_ESM2]["spearman"]
        plate = self.paired[SUPERVISED_ESM2]["fit_class_uplift_at_96"]
        self.assertTrue(spearman["distinguishable_from_zero"])
        self.assertGreater(spearman["interval_95"][0], 0.0)
        self.assertFalse(plate["distinguishable_from_zero"])


class OrderingTests(unittest.TestCase):
    def test_the_four_rankers_order_as_recorded(self):
        payload = _load()
        means = payload["mean_spearman"]
        self.assertGreater(means[SUPERVISED_ESM2], means[RELEASED])
        self.assertGreater(means[RELEASED], means[RULE_ESM2])
        self.assertGreater(means[RULE_ESM2], means[RULE_STDLIB])
        plate = payload["mean_fit_class_uplift_at_96"]
        self.assertGreater(plate[RELEASED], plate[RULE_ESM2])
        self.assertGreater(plate[RULE_ESM2], plate[RULE_STDLIB])

    def test_the_held_set_reuse_is_disclosed(self):
        self.assertIn("four times", _load()["held_set_disclosure"])


if __name__ == "__main__":
    unittest.main()
