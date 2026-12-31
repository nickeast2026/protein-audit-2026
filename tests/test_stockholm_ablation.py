"""What the SGC Stockholm ablation may and may not be quoted as showing.

The head is at chance on held protein with no training relative, and its
contribution to the three-head production rank is not distinguishable from zero.
Those two facts together read like "drop it", and that reading is wrong: the
design resolves an AUC contribution of about 0.02 and the observed one is
several times smaller, so the test has bounded the head's usefulness rather than
measured its absence.

Dropping a shipped head on an underpowered null would be the same error the
split audit caught, pointing the other way. These tests keep the resolution
statement attached to the null so the null cannot travel alone.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "validation" / "stockholm-ablation-0.26" / "stockholm-ablation.json"
RECORD = ROOT / "validation" / "stockholm-ablation-0.26" / "STOCKHOLM_ABLATION.md"
STOCKHOLM = "ecoli_small_scale_production_sgc_stockholm"


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest("the ablation payload is not present")
    return json.loads(RESULT.read_text(encoding="utf-8"))


class ScopeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_it_reports_both_the_full_and_the_clean_set(self):
        self.assertIn("all_97", self.payload["results"])
        self.assertIn("clean_93", self.payload["results"])

    def test_the_clean_set_excludes_the_related_constructs(self):
        results = self.payload["results"]
        self.assertLess(
            results["clean_93"]["constructs"], results["all_97"]["constructs"]
        )

    def test_the_head_is_one_of_three_equal_components(self):
        self.assertEqual(len(self.payload["production_rank_components"]), 3)
        self.assertIn(STOCKHOLM, self.payload["production_rank_components"])


class NullTests(unittest.TestCase):
    """A null is only meaningful beside what the design could have seen."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_contribution_is_not_distinguishable_from_zero(self):
        contribution = self.payload["results"]["clean_93"]["stockholm_contribution"]
        self.assertFalse(contribution["distinguishable_from_zero"])

    def test_the_resolution_of_the_test_is_recorded(self):
        """Without this the null reads as a measured absence."""

        resolution = self.payload["resolution"]
        self.assertGreater(resolution["smallest_detectable_contribution"], 0.0)
        self.assertLess(
            abs(resolution["observed_contribution"]),
            resolution["smallest_detectable_contribution"],
        )

    def test_the_conclusion_says_the_result_bounds_rather_than_disproves(self):
        self.assertIn("bounds the head", self.payload["conclusion"])

    def test_it_does_not_claim_the_head_earns_its_place(self):
        self.assertFalse(self.payload["stockholm_earns_its_place"])


class EnsembleTests(unittest.TestCase):
    """The case for averaging survives even where the case for this head does not."""

    @classmethod
    def setUpClass(cls):
        cls.clean = _load()["results"]["clean_93"]

    def test_the_ensemble_beats_every_individual_head(self):
        best_single = max(self.clean["heads"].values())
        self.assertGreater(self.clean["production_rank_three_heads"], best_single)

    def test_the_published_comparator_still_leads(self):
        self.assertGreater(
            self.clean["published_rp3net"], self.clean["production_rank_three_heads"]
        )

    def test_removing_the_head_does_not_improve_the_ensemble(self):
        """It is not shown to help; it is also not shown to hurt."""

        self.assertGreaterEqual(
            self.clean["production_rank_three_heads"],
            self.clean["production_rank_without_stockholm"],
        )


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RECORD.is_file():
            raise unittest.SkipTest("the record is not present")
        cls.text = RECORD.read_text(encoding="utf-8")

    def test_it_recommends_keeping_the_head(self):
        self.assertIn("Keep it", self.text)

    def test_it_warns_against_acting_on_an_underpowered_null(self):
        self.assertIn("underpowered", self.text)

    def test_it_names_what_should_change_instead(self):
        self.assertIn("production_rank_definition", self.text)


if __name__ == "__main__":
    unittest.main()


class DefinitionTests(unittest.TestCase):
    """The runtime description must not outrun what was measured.

    `production_rank_definition` named three heads as equal contributors. Equal
    weight is how the mean is built; it is not a finding that each pulls equal
    weight, and on this evidence the third pulls none that 93 constructs can
    resolve. A user reading the old wording would have inferred otherwise, which
    is the sort of overclaim that survives precisely because nobody measured it.
    """

    @classmethod
    def setUpClass(cls):
        from protein_audit.developability import predict_developability

        cls.prediction = predict_developability("MKTAYIAKQRQISFVKSHFSRQ" * 4)
        cls.definition = cls.prediction["production_rank_definition"]

    def test_it_still_describes_the_construction(self):
        self.assertIn("equal-weight mean", self.definition)
        self.assertIn("rank only", self.definition)

    def test_it_separates_construction_from_measured_contribution(self):
        self.assertIn("not a finding that the three", self.definition)

    def test_it_carries_the_chance_level_figure(self):
        payload = _load()
        self.assertIn(f"{payload['homology_held_auc']:.3f}", self.definition)

    def test_it_credits_the_ensemble_rather_than_only_criticising_a_head(self):
        self.assertIn("beats every one of its heads alone", self.definition)

    def test_it_points_at_the_evidence(self):
        self.assertIn("validation/stockholm-ablation-0.26", self.definition)

    def test_the_quoted_figures_match_the_payload(self):
        clean = _load()["results"]["clean_93"]
        self.assertIn(f"{clean['production_rank_three_heads']:.3f}", self.definition)
        self.assertIn(f"{clean['production_rank_without_stockholm']:.3f}", self.definition)
