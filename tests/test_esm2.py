"""Tests for the optional ESM-2 variant-feature adapter.

The forward pass needs 2.5 GB of weights and the optional extra, so it is not
exercised here. Everything else is: the arithmetic that turns a distribution
into six features, the window schedule that decides which forward pass a
position is read from, and the abstentions. A synthetic distribution table
stands in for the model, which is exactly why the model sits behind a one-
function seam.
"""

import math
import unittest

from protein_audit.esm2 import (
    FEATURE_NAMES,
    RESIDUES,
    load_local_esm2,
    most_central_window,
    parse_mutations,
    score_variants,
    variant_features,
    window_starts,
)


def _uniform_row():
    return [math.log(1.0 / len(RESIDUES))] * len(RESIDUES)


def _row(**logprobs):
    """A row that is uniform except where a residue is named explicitly."""

    row = _uniform_row()
    for residue, value in logprobs.items():
        row[RESIDUES.index(residue)] = value
    return row


class ParseMutationTests(unittest.TestCase):
    def test_a_single_substitution(self):
        self.assertEqual(parse_mutations("A12G"), [(12, "A", "G")])

    def test_multiple_substitutions_are_colon_separated(self):
        self.assertEqual(
            parse_mutations("A12G:C45D"), [(12, "A", "G"), (45, "C", "D")]
        )

    def test_tokens_that_are_not_substitutions_are_skipped(self):
        self.assertEqual(parse_mutations("WT"), [])
        self.assertEqual(parse_mutations("A12G:junk"), [(12, "A", "G")])

    def test_an_empty_label_parses_to_nothing_rather_than_raising(self):
        self.assertEqual(parse_mutations(""), [])


class WindowScheduleTests(unittest.TestCase):
    def test_a_short_sequence_needs_one_window(self):
        self.assertEqual(window_starts(300, window=1022), [0])
        self.assertEqual(window_starts(1022, window=1022), [0])

    def test_windows_half_overlap(self):
        starts = window_starts(2500, window=1000)
        self.assertEqual(starts[:3], [0, 500, 1000])

    def test_the_last_window_is_pinned_to_the_end(self):
        starts = window_starts(2500, window=1000)
        self.assertEqual(starts[-1], 1500)

    def test_every_residue_falls_in_some_window(self):
        length, window = 3333, 1000
        covered = set()
        for start in window_starts(length, window):
            covered.update(range(start + 1, start + min(window, length - start) + 1))
        self.assertEqual(covered, set(range(1, length + 1)))

    def test_a_position_is_read_from_the_window_it_is_most_central_in(self):
        # Position 1000 sits at the edge of window 0 and the centre of window 500.
        self.assertEqual(most_central_window(1000, 2500, window=1000), 500)

    def test_a_single_window_sequence_reads_everything_from_it(self):
        for position in (1, 150, 300):
            self.assertEqual(most_central_window(position, 300, window=1022), 0)

    def test_every_position_resolves_to_a_window_that_contains_it(self):
        length, window = 3333, 1000
        for position in range(1, length + 1, 37):
            start = most_central_window(position, length, window)
            self.assertLess(start, position)
            self.assertLessEqual(position, start + min(window, length - start))


class FeatureArithmeticTests(unittest.TestCase):
    PARENT = "A" * 30

    def test_a_favoured_mutant_scores_positive_and_a_disfavoured_one_negative(self):
        table = {5: _row(A=math.log(0.10), G=math.log(0.50), W=math.log(0.001))}
        favoured = variant_features(self.PARENT, "A5G", table)
        disfavoured = variant_features(self.PARENT, "A5W", table)
        self.assertGreater(favoured["score"], 0.0)
        self.assertLess(disfavoured["score"], 0.0)

    def test_the_score_is_the_log_ratio_of_mutant_to_wild_type(self):
        table = {5: _row(A=math.log(0.10), G=math.log(0.50))}
        features = variant_features(self.PARENT, "A5G", table)
        self.assertAlmostEqual(features["score"], math.log(0.50) - math.log(0.10), places=10)

    def test_a_double_mutant_sums_and_means_over_its_substitutions(self):
        table = {
            5: _row(A=math.log(0.10), G=math.log(0.50)),
            9: _row(A=math.log(0.20), D=math.log(0.05)),
        }
        features = variant_features(self.PARENT, "A5G:A9D", table)
        first = math.log(0.50) - math.log(0.10)
        second = math.log(0.05) - math.log(0.20)
        self.assertAlmostEqual(features["score"], first + second, places=10)
        self.assertAlmostEqual(features["mean_score"], (first + second) / 2, places=10)
        self.assertAlmostEqual(features["min_score"], min(first, second), places=10)

    def test_wt_logprob_reports_the_models_confidence_in_the_native_residue(self):
        table = {5: _row(A=math.log(0.30))}
        features = variant_features(self.PARENT, "A5G", table)
        self.assertAlmostEqual(features["wt_logprob"], math.log(0.30), places=10)

    def test_a_uniform_position_has_entropy_one_and_a_certain_one_near_zero(self):
        uniform = variant_features(self.PARENT, "A5G", {5: _uniform_row()})
        self.assertAlmostEqual(uniform["entropy"], 1.0, places=9)
        certain = _row(A=50.0)
        peaked = variant_features(self.PARENT, "A5G", {5: certain})
        self.assertLess(peaked["entropy"], 0.05)

    def test_the_models_top_choice_ranks_one_and_its_worst_ranks_zero(self):
        row = [float(-index) for index in range(len(RESIDUES))]
        row[RESIDUES.index("A")] = -0.5
        table = {5: row}
        best = variant_features(self.PARENT, "A5" + RESIDUES[0], table)
        worst = variant_features(self.PARENT, "A5" + RESIDUES[-1], table)
        self.assertAlmostEqual(best["mutant_rank"], 1.0, places=10)
        self.assertAlmostEqual(worst["mutant_rank"], 0.0, places=10)

    def test_every_documented_feature_is_present_and_finite(self):
        table = {5: _row(A=math.log(0.10), G=math.log(0.50))}
        features = variant_features(self.PARENT, "A5G", table)
        self.assertEqual(sorted(features), sorted(FEATURE_NAMES))
        for name, value in features.items():
            self.assertTrue(math.isfinite(value), name)


class AbstentionTests(unittest.TestCase):
    """A variant that cannot be scored must say so, not score zero.

    The trial wrote zeros into its feature matrix for unscorable rows, which
    makes an abstention indistinguishable from a neutral prediction. This
    returns None instead, and the count is reported.
    """

    PARENT = "A" * 30

    def test_a_wild_type_residue_that_does_not_match_the_parent_abstains(self):
        table = {5: _uniform_row()}
        self.assertIsNone(variant_features(self.PARENT, "C5G", table))

    def test_a_position_beyond_the_parent_abstains(self):
        self.assertIsNone(variant_features(self.PARENT, "A99G", {99: _uniform_row()}))

    def test_a_position_the_table_does_not_cover_abstains(self):
        self.assertIsNone(variant_features(self.PARENT, "A5G", {}))

    def test_a_non_canonical_mutant_residue_abstains(self):
        self.assertIsNone(variant_features(self.PARENT, "A5X", {5: _uniform_row()}))

    def test_an_unparseable_label_abstains(self):
        self.assertIsNone(variant_features(self.PARENT, "WT", {5: _uniform_row()}))

    def test_a_malformed_distribution_row_raises_rather_than_abstaining(self):
        with self.assertRaises(ValueError):
            variant_features(self.PARENT, "A5G", {5: [0.0, 0.0]})


class ScoreVariantsTests(unittest.TestCase):
    PARENT = "A" * 30

    def _scorer(self, calls):
        def scorer(parent):
            calls.append(parent)
            return {position: _uniform_row() for position in range(1, len(parent) + 1)}
        return scorer

    def test_one_forward_pass_serves_every_variant(self):
        calls = []
        results = score_variants(
            self.PARENT, ["A5G", "A6D", "A7W"], self._scorer(calls)
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(results), 3)

    def test_results_line_up_with_the_labels_including_abstentions(self):
        calls = []
        results = score_variants(self.PARENT, ["A5G", "C6D", "A7W"], self._scorer(calls))
        self.assertIsNotNone(results[0])
        self.assertIsNone(results[1])
        self.assertIsNotNone(results[2])

    def test_a_non_canonical_parent_is_rejected(self):
        with self.assertRaises(ValueError):
            score_variants("AAXAA", ["A1G"], self._scorer([]))

    def test_an_empty_parent_is_rejected(self):
        with self.assertRaises(ValueError):
            score_variants("", ["A1G"], self._scorer([]))


class OfflineContractTests(unittest.TestCase):
    def test_a_missing_model_directory_is_refused_before_any_import(self):
        with self.assertRaises(ValueError) as caught:
            load_local_esm2("does-not-exist-anywhere")
        self.assertIn("does not exist", str(caught.exception))

    def test_a_missing_extra_names_the_extra_rather_than_the_import(self):
        """The one branch of the torch seam this environment can actually run."""

        import importlib.util
        import tempfile

        if importlib.util.find_spec("torch") is not None:
            self.skipTest("torch is installed, so the ImportError branch cannot run")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError) as caught:
                load_local_esm2(directory)
        self.assertIn("protein-audit[esm2]", str(caught.exception))

    def test_the_loader_asks_for_local_files_only(self):
        """No downloader, checked in the source rather than by running it."""

        from pathlib import Path

        source = (
            Path(__file__).resolve().parents[1] / "src" / "protein_audit" / "esm2.py"
        ).read_text(encoding="utf-8")
        self.assertEqual(source.count("local_files_only=True"), 2)
        for banned in ("requests", "urllib", "hf_hub_download", "HF_HOME"):
            self.assertNotIn(banned, source)


if __name__ == "__main__":
    unittest.main()
