"""The head-to-head must keep reporting a rank it can actually support.

The 0.24 ranking rested on 16 assays chosen by a download failing partway
through, and moving to the complete 217-file archive changed the local heads from
4th and 11th to 1st and 6th. A correction that flatters the thing being corrected
needs its uncertainty pinned harder than one that does not, so these tests hold
the stability figures alongside the ranks.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RANKING = ROOT / "validation" / "head-to-head-0.25" / "head-to-head.json"
STABILITY = ROOT / "validation" / "head-to-head-0.25" / "rank-stability.json"
LOCAL = "protein-audit"


def _load(path):
    if not path.is_file():
        raise unittest.SkipTest(f"{path.name} is not present in this checkout")
    return json.loads(path.read_text(encoding="utf-8"))


class CoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ranking = _load(RANKING)

    def test_it_uses_every_held_assay_not_a_download_prefix(self):
        self.assertEqual(self.ranking["assays_scored"], self.ranking["held_assays"])
        self.assertEqual(self.ranking["assays_scored"], 38)
        self.assertEqual(self.ranking["variants_scored"], 119212)

    def test_the_archive_is_recorded_as_complete(self):
        self.assertTrue(self.ranking["archive"]["complete"])
        self.assertEqual(self.ranking["archive"]["assay_files"], 217)

    def test_no_scorer_was_dropped_for_thin_coverage(self):
        """With the complete archive every scorer covers every held assay."""

        self.assertEqual(self.ranking["scorers_too_thin_to_rank"], 0)
        self.assertEqual(self.ranking["scorers_ranked"], 97)

    def test_every_ranked_scorer_covers_every_scored_assay(self):
        for entry in self.ranking["ranking"]:
            self.assertEqual(
                entry["assays"], self.ranking["assays_scored"], entry["scorer"]
            )

    def test_it_records_what_it_supersedes(self):
        self.assertIn("head-to-head-0.24", self.ranking["supersedes"])


class SupervisionCaveatTests(unittest.TestCase):
    """The asymmetry favours us and matters more now the point estimate is first."""

    def test_the_ranking_carries_the_caveat(self):
        caveat = _load(RANKING)["supervision_caveat"]
        self.assertIn("zero-shot", caveat)
        self.assertIn("favours the local heads", caveat)

    def test_the_stability_analysis_carries_it_too(self):
        caveat = _load(STABILITY)["supervision_caveat"]
        self.assertIn("does not address", caveat)


class RankStabilityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stability = _load(STABILITY)

    def _entry(self, prefix):
        return next(
            item for item in self.stability["rank_stability"]
            if item["scorer"].startswith(prefix)
        )

    def test_the_top_margin_is_not_distinguishable_from_zero(self):
        """First place is a point estimate, not a separation."""

        margin = self.stability["top_of_table_margin"]
        self.assertFalse(margin["distinguishable_from_zero"])
        self.assertLess(margin["interval_95"][0], 0.0)

    def test_the_top_scorer_does_not_hold_first_place_in_most_resamples(self):
        top = self._entry(LOCAL)
        self.assertLess(top["share_of_resamples_at_rank_1"], 0.9)
        self.assertGreater(top["share_of_resamples_at_rank_1"], 0.5)

    def test_the_rank_range_is_reported_rather_than_the_point_alone(self):
        for entry in self.stability["rank_stability"]:
            low, high = entry["rank_central_90pct"]
            self.assertLessEqual(low, entry["point_rank"])
            self.assertGreaterEqual(high, entry["point_rank"])

    def test_the_released_head_range_is_wide_and_recorded(self):
        released = next(
            item for item in self.stability["rank_stability"]
            if "released" in item["scorer"]
        )
        low, high = released["rank_central_90pct"]
        self.assertGreater(high - low, 5, "a narrow range here would be overclaiming")

    def test_winning_on_barely_half_the_assays_is_recorded(self):
        margin = self.stability["top_of_table_margin"]
        share = margin["assays_where_top_wins"] / margin["of_assays"]
        self.assertLess(share, 0.65)
        self.assertGreater(share, 0.35)


class SummaryChoiceTests(unittest.TestCase):
    """A mean of 38 per-assay Spearmans is a choice, not the only summary.

    83 of 97 scorers rank differently under the median, including the released
    head, which is 6th by mean and 10th by median. Reporting one number and
    calling it the rank would be picking the flattering summary; both are ranked
    and the disagreement is recorded.
    """

    @classmethod
    def setUpClass(cls):
        cls.ranking = _load(RANKING)
        cls.stability = _load(STABILITY)

    def test_every_entry_carries_both_ranks(self):
        for entry in self.ranking["ranking"]:
            self.assertIn("rank", entry)
            self.assertIn("median_rank", entry)
            self.assertIn("median_spearman", entry)

    def test_the_two_orderings_are_each_a_permutation(self):
        entries = self.ranking["ranking"]
        for key in ("rank", "median_rank"):
            self.assertEqual(
                sorted(e[key] for e in entries), list(range(1, len(entries) + 1)), key
            )

    def test_the_disagreement_is_recorded_not_left_to_the_reader(self):
        disagreement = self.ranking["mean_median_disagreement"]
        self.assertGreater(disagreement["scorers_whose_rank_changes"], 50)
        self.assertEqual(disagreement["of"], len(self.ranking["ranking"]))
        self.assertTrue(disagreement["largest_moves"])

    def test_the_released_head_is_ranked_by_the_worse_summary_too(self):
        released = next(
            e for e in self.ranking["ranking"]
            if e["is_local"] and "0.23" in e["scorer"]
        )
        self.assertEqual(released["rank"], 6)
        self.assertEqual(released["median_rank"], 10)
        self.assertGreater(released["median_rank"], released["rank"])

    def test_the_median_margin_also_fails_to_clear_zero(self):
        margin = self.stability["top_of_table_margin_by_median"]
        self.assertFalse(margin["distinguishable_from_zero"])
        self.assertLess(margin["interval_95"][0], 0.0)

    def test_the_median_stability_is_weaker_than_the_mean(self):
        """First place is held in fewer resamples and over a wider range."""

        top = "protein-audit v11"
        by_mean = next(
            e for e in self.stability["rank_stability"] if e["scorer"].startswith(top)
        )
        by_median = next(
            e for e in self.stability["rank_stability_by_median"]
            if e["scorer"].startswith(top)
        )
        self.assertLess(
            by_median["share_of_resamples_at_rank_1"],
            by_mean["share_of_resamples_at_rank_1"],
        )
        self.assertGreater(
            by_median["rank_central_90pct"][1], by_mean["rank_central_90pct"][1]
        )


if __name__ == "__main__":
    unittest.main()
