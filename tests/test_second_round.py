"""Tests for second-round ordering learned from a campaign's own measured wells.

The behaviour worth pinning is not that the module produces an ordering. It is
that it produces one only when the measured wells support one, and says so
otherwise. A module that always returns a confident list is the failure mode.
"""

import random
import unittest

from protein_audit.second_round import (
    MINIMUM_MEASURED_WELLS,
    MINIMUM_SUPPORTED_LOWER_BOUND,
    apply_ridge,
    feature_vector,
    fit_ridge,
    nested_cross_validated_scores,
    order_next_round,
    spearman,
    usable_feature_columns,
)


def _rows(count, *, signal, seed=7, start=0):
    """Rows whose outcome depends on the features only when signal is True."""

    generator = random.Random(seed)
    rows = []
    for index in range(count):
        first = generator.uniform(-1.0, 1.0)
        second = generator.uniform(-1.0, 1.0)
        noise = generator.gauss(0.0, 0.25)
        outcome = (2.0 * first - second + noise) if signal else generator.gauss(0.0, 1.0)
        rows.append({
            "sequence_id": f"seq{start + index:04d}",
            "feature_one": f"{first:.6f}",
            "feature_two": f"{second:.6f}",
            "constant_column": "1.0",
            "description": "free text that must not become a feature",
            "outcome": outcome,
        })
    return rows


def _split(rows):
    return {row["sequence_id"]: row["outcome"] for row in rows}


class FeatureSelectionTests(unittest.TestCase):
    def test_identifier_and_text_columns_are_not_features(self):
        columns = usable_feature_columns(_rows(40, signal=True))
        self.assertNotIn("sequence_id", columns)
        self.assertNotIn("description", columns)

    def test_constant_columns_are_dropped(self):
        self.assertNotIn("constant_column", usable_feature_columns(_rows(40, signal=True)))

    def test_varying_numeric_columns_are_kept(self):
        columns = usable_feature_columns(_rows(40, signal=True))
        self.assertIn("feature_one", columns)
        self.assertIn("feature_two", columns)

    def test_outcome_derived_columns_are_excluded_by_prefix(self):
        rows = _rows(40, signal=True)
        for index, row in enumerate(rows):
            row["measured_activity_log2_fold_change"] = str(index)
            row["exact_soluble_fraction_percent"] = str(index)
        columns = usable_feature_columns(rows)
        self.assertNotIn("measured_activity_log2_fold_change", columns)
        self.assertNotIn("exact_soluble_fraction_percent", columns)

    def test_a_missing_value_is_distinguishable_from_a_zero(self):
        columns = ["a"]
        absent = feature_vector({"a": ""}, columns)
        zero = feature_vector({"a": "0.0"}, columns)
        self.assertEqual(absent, [0.0, 0.0])
        self.assertEqual(zero, [0.0, 1.0])
        self.assertNotEqual(absent, zero)


class RidgeTests(unittest.TestCase):
    def test_it_recovers_a_linear_relationship(self):
        matrix = [[float(index), float(index % 3)] for index in range(40)]
        targets = [3.0 * row[0] - 2.0 * row[1] for row in matrix]
        model = fit_ridge(matrix, targets, 0.01)
        predictions = [apply_ridge(model, row) for row in matrix]
        self.assertGreater(spearman(predictions, targets), 0.99)

    def test_a_stronger_penalty_shrinks_the_weights(self):
        matrix = [[float(index), float(index % 3)] for index in range(40)]
        targets = [3.0 * row[0] - 2.0 * row[1] for row in matrix]
        light = fit_ridge(matrix, targets, 0.01)
        heavy = fit_ridge(matrix, targets, 500.0)
        self.assertLess(
            sum(abs(value) for value in heavy["weights"]),
            sum(abs(value) for value in light["weights"]),
        )

    def test_a_constant_column_does_not_divide_by_zero(self):
        matrix = [[float(index), 1.0] for index in range(30)]
        targets = [float(index) for index in range(30)]
        model = fit_ridge(matrix, targets, 1.0)
        self.assertTrue(all(value == value for value in model["weights"]))

    def test_the_fit_is_deterministic(self):
        matrix = [[float(index), float(index % 5)] for index in range(40)]
        targets = [float(index % 7) for index in range(40)]
        self.assertEqual(
            fit_ridge(matrix, targets, 10.0), fit_ridge(matrix, targets, 10.0)
        )


class CrossValidationTests(unittest.TestCase):
    def test_out_of_fold_scores_find_real_signal(self):
        rows = _rows(64, signal=True)
        columns = usable_feature_columns(rows, exclude=["outcome"])
        matrix = [feature_vector(row, columns) for row in rows]
        targets = [row["outcome"] for row in rows]
        scores, _ = nested_cross_validated_scores(matrix, targets)
        self.assertGreater(spearman(scores, targets), 0.5)

    def test_out_of_fold_scores_stay_near_zero_on_noise(self):
        """The check that matters: no signal must not become a good-looking score."""

        rows = _rows(64, signal=False, seed=11)
        columns = usable_feature_columns(rows, exclude=["outcome"])
        matrix = [feature_vector(row, columns) for row in rows]
        targets = [row["outcome"] for row in rows]
        scores, _ = nested_cross_validated_scores(matrix, targets)
        self.assertLess(abs(spearman(scores, targets)), 0.45)


class AbstentionTests(unittest.TestCase):
    def test_too_few_measured_wells_abstains(self):
        measured = _rows(MINIMUM_MEASURED_WELLS - 1, signal=True)
        result = order_next_round(
            measured, _rows(10, signal=True, seed=3, start=900),
            outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertEqual(result["status"], "insufficient_measured_wells")
        self.assertIsNone(result["ordering"])

    def test_coarse_outcomes_abstain(self):
        measured = _rows(40, signal=True)
        outcomes = {row["sequence_id"]: float(index % 3) for index, row in enumerate(measured)}
        result = order_next_round(
            measured, _rows(10, signal=True, seed=3, start=900), outcomes=outcomes,
            endpoint_column="outcome",
        )
        self.assertEqual(result["status"], "outcomes_too_coarse")

    def test_nothing_to_order_is_named_rather_than_crashing(self):
        measured = _rows(40, signal=True)
        result = order_next_round(
            measured, [], outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertEqual(result["status"], "nothing_to_order")

    def test_wells_carrying_no_signal_produce_no_ordering(self):
        """The central contract: unlearnable outcomes get an abstention, not a list."""

        measured = _rows(64, signal=False, seed=11)
        result = order_next_round(
            measured, _rows(20, signal=False, seed=5, start=900),
            outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertEqual(result["status"], "unsupported")
        self.assertIsNone(result["ordering"])
        self.assertIn("Both lower bounds must reach", result["reason"])

    def test_an_abstention_still_reports_what_it_measured(self):
        measured = _rows(64, signal=False, seed=11)
        result = order_next_round(
            measured, _rows(20, signal=False, seed=5, start=900),
            outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertIn("validation", result)
        self.assertIn("nested_out_of_fold_spearman", result["validation"])


class UnvalidatedStatusTests(unittest.TestCase):
    """A real fit whose transfer cannot be checked yields a labelled ordering.

    Refusing outright is right when the ordering decides what to discard and
    wrong when it decides what to assay first. Measured in
    validation/second-round-0.24: of five orderings offered across both
    designs, four were positive, and the one that was not is the one this
    status exists to label rather than certify.
    """

    def _extrapolating(self, *, signal, seed=7):
        """Assayed wells are the best-ranked, so the rest sit entirely below."""

        measured = _rows(64, signal=signal, seed=seed)
        remaining = _rows(40, signal=signal, seed=seed + 1, start=900)
        for index, row in enumerate(measured, start=1):
            row["selection_order"] = float(index)
        for index, row in enumerate(remaining, start=len(measured) + 1):
            row["selection_order"] = float(index)
        return measured, remaining

    def test_the_shift_is_detected(self):
        measured, remaining = self._extrapolating(signal=True)
        result = order_next_round(
            measured, remaining, outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertTrue(result["rank_shift"]["extrapolating"])
        self.assertEqual(result["rank_shift"]["share_below"], 1.0)

    def test_an_unvalidated_result_still_carries_the_ordering(self):
        measured, remaining = self._extrapolating(signal=True)
        result = order_next_round(
            measured, remaining, outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertIn(result["status"], {"ordered", "unvalidated"})
        self.assertIsNotNone(result["ordering"])
        self.assertEqual(len(result["ordering"]), len(remaining))

    def test_an_unvalidated_result_says_why_it_is_not_certified(self):
        measured, remaining = self._extrapolating(signal=True)
        result = order_next_round(
            measured, remaining, outcomes=_split(measured), endpoint_column="outcome",
        )
        if result["status"] != "unvalidated":
            self.skipTest("this synthetic case certified honestly")
        self.assertIn("cannot be shown to transfer", result["reason"])
        self.assertIn("never what to discard", result["reason"])

    def test_noise_is_refused_even_in_the_unvalidated_band(self):
        """The safety property must survive the softer status.

        Gating at zero once let a shuffled control through. The unvalidated band
        is gated on the fit being real, not on the transfer estimate, so noise -
        which fails both - still gets nothing.
        """

        measured, remaining = self._extrapolating(signal=False, seed=11)
        result = order_next_round(
            measured, remaining, outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertEqual(result["status"], "unsupported")
        self.assertIsNone(result["ordering"])

    def test_fit_quality_is_reported_separately_from_transfer(self):
        measured, remaining = self._extrapolating(signal=True)
        result = order_next_round(
            measured, remaining, outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertIn("fit_quality", result)
        self.assertIn("interleaved", result["fit_quality"]["note"])
        self.assertIn("transfer", result["fit_quality"]["note"])


class EffectFloorTests(unittest.TestCase):
    """Passing the gate requires a margin, not merely a positive estimate.

    Gating at zero let a shuffled control through once in thirty runs and passed
    a real case whose ordering then achieved +0.04, because conditioning on a
    high estimate from the wells that produced it selects for optimism.
    plate_policy.estimate_ranking_direction hit the same problem in 0.24 and was
    answered the same way.
    """

    def test_the_floor_is_a_real_margin_rather_than_significance(self):
        self.assertGreaterEqual(MINIMUM_SUPPORTED_LOWER_BOUND, 0.2)

    def test_an_estimate_that_only_just_clears_zero_is_refused(self):
        """Weak-but-positive must abstain, which gating at zero did not do."""

        generator = random.Random(23)
        measured = []
        for index in range(64):
            first = generator.uniform(-1.0, 1.0)
            measured.append({
                "sequence_id": f"seq{index:04d}",
                "feature_one": f"{first:.6f}",
                "feature_two": f"{generator.uniform(-1.0, 1.0):.6f}",
                # Mostly noise, with a trace of signal: the regime where a
                # zero-threshold gate is unreliable.
                "outcome": 0.25 * first + generator.gauss(0.0, 1.0),
            })
        result = order_next_round(
            measured, _rows(20, signal=True, seed=5, start=900),
            outcomes=_split(measured), endpoint_column="outcome",
        )
        interval = result["validation"]["interval_95"]
        if interval["p2_5"] >= MINIMUM_SUPPORTED_LOWER_BOUND:
            self.skipTest("this synthetic case cleared the floor honestly")
        self.assertEqual(result["status"], "unsupported")


class EndpointLeakTests(unittest.TestCase):
    """A column holding the outcome must never become a feature.

    The first draft of this module left its exclusion list empty, and the noise
    test above reported a nested out-of-fold Spearman of +0.9999 on rows whose
    outcome was pure noise, because the outcome column was in the feature set.
    Both defences are pinned here.
    """

    def test_the_named_endpoint_is_not_a_feature(self):
        measured = _rows(64, signal=True)
        result = order_next_round(
            measured, _rows(20, signal=True, seed=3, start=900),
            outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertNotIn("outcome", result["feature_columns"])

    def test_an_unnamed_outcome_copy_is_detected_and_dropped(self):
        measured = _rows(64, signal=True)
        for row in measured:
            row["assay_result_copy"] = f"{row['outcome']:.9f}"
        result = order_next_round(
            measured, _rows(20, signal=True, seed=3, start=900),
            outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertIn("assay_result_copy", result["columns_dropped_as_outcome_copies"])
        self.assertNotIn("assay_result_copy", result["feature_columns"])

    def test_noise_with_an_outcome_copy_removed_still_abstains(self):
        """The end-to-end version of the bug: leak removed, abstention restored."""

        measured = _rows(64, signal=False, seed=11)
        for row in measured:
            row["assay_result_copy"] = f"{row['outcome']:.9f}"
        result = order_next_round(
            measured, _rows(20, signal=False, seed=5, start=900),
            outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertEqual(result["status"], "unsupported")


class OrderingTests(unittest.TestCase):
    def _ordered(self, direction="max", seed=7):
        measured = _rows(72, signal=True, seed=seed)
        remaining = _rows(48, signal=True, seed=seed + 1, start=900)
        result = order_next_round(
            measured, remaining, outcomes=_split(measured),
            direction=direction, endpoint_column="outcome",
        )
        return result, remaining

    def test_learnable_wells_produce_an_ordering(self):
        result, remaining = self._ordered()
        self.assertEqual(result["status"], "ordered")
        self.assertEqual(len(result["ordering"]), len(remaining))

    def test_the_ordering_actually_ranks_the_unmeasured_candidates(self):
        result, remaining = self._ordered()
        truth = {row["sequence_id"]: row["outcome"] for row in remaining}
        scores = [item["score"] for item in result["ordering"]]
        actual = [truth[item["identifier"]] for item in result["ordering"]]
        self.assertGreater(spearman(scores, actual), 0.5)

    def test_ranks_are_dense_and_start_at_one(self):
        result, _ = self._ordered()
        ranks = [item["rank"] for item in result["ordering"]]
        self.assertEqual(ranks, list(range(1, len(ranks) + 1)))

    def test_minimising_an_endpoint_reverses_the_order(self):
        """Same outcomes, opposite direction: the list must invert."""

        high, _ = self._ordered("max")
        low, _ = self._ordered("min")
        maximising = [item["identifier"] for item in high["ordering"]]
        minimising = [item["identifier"] for item in low["ordering"]]
        self.assertEqual(maximising, list(reversed(minimising)))

    def test_the_result_is_reproducible(self):
        first, _ = self._ordered()
        second, _ = self._ordered()
        self.assertEqual(first["ordering"], second["ordering"])

    def test_the_claim_limit_says_it_does_not_transfer(self):
        result, _ = self._ordered()
        self.assertIn("does not transfer", result["claim_limit"])

    def test_the_cross_validated_figures_are_labelled_as_a_gate_not_a_forecast(self):
        """They do not predict the outcome, so they must not look like they do.

        Leave-one-assay-out over 38 assays, a constant fitted on other assays
        predicts what an ordering achieves better than the campaign's own
        cross-validated number. Recorded in
        validation/second-round-0.25/calibration-analysis.json.
        """

        ordered, _ = self._ordered()
        validation = ordered["validation"]
        self.assertFalse(validation["predicts_the_outcome"])
        self.assertIn("gate", validation["role"])
        self.assertIn("nested_out_of_fold_spearman", validation)
        self.assertNotIn("expected_spearman_at_least", validation)

    def test_the_result_reports_what_such_orderings_actually_achieved(self):
        """The prior is a rate, not a guarantee: 3 of 478 were negative.

        The 38-assay base reported 40 of 40 positive, which was 100% estimated
        from too few samples - the same error as the earlier "100% shuffled
        abstention" claim.
        """

        ordered, _ = self._ordered()
        outcome = ordered["expected_outcome"]
        self.assertLess(outcome["positive"], outcome["orderings"])
        self.assertGreater(outcome["positive"] / outcome["orderings"], 0.98)
        self.assertLess(outcome["minimum_observed"], 0.0)
        self.assertGreater(outcome["median_spearman"], 0.0)
        low, high = outcome["central_80pct"]
        self.assertLess(low, outcome["median_spearman"])
        self.assertLess(outcome["median_spearman"], high)
        self.assertIn("prior about the method", outcome["note"])
        self.assertIn("rate rather than a guarantee", outcome["note"])

    def test_the_recalibrated_estimate_is_reported_with_its_spread(self):
        """At 478 orderings the estimate beats a constant; at 40 it did not."""

        ordered, _ = self._ordered()
        expected = ordered["expected_spearman"]
        low, high = expected["central_80pct"]
        self.assertLess(low, expected["estimate"])
        self.assertLess(expected["estimate"], high)
        how = expected["how"]
        self.assertGreater(how["advantage_interval_95"][0], 0.0)
        self.assertLess(
            how["mean_absolute_error"], how["mean_absolute_error_of_a_constant"]
        )
        self.assertGreater(how["fitted_on_orderings"], 400)

    def test_the_recalibration_shrinks_rather_than_passing_the_claim_through(self):
        from protein_audit.second_round import RECALIBRATION, recalibrated

        self.assertLess(RECALIBRATION["slope"], 0.75)
        self.assertGreater(RECALIBRATION["slope"], 0.25)
        self.assertLess(recalibrated(0.9), 0.9)
        self.assertGreater(recalibrated(0.1), 0.1)

    def test_the_calibration_note_points_at_the_recalibrated_estimate(self):
        ordered, _ = self._ordered()
        note = ordered["calibration_note"]
        self.assertIn("read expected_spearman", note)
        self.assertIn("Read its interval", note)
        self.assertIn("rate and not a guarantee", note)

    def test_the_result_says_which_assay_design_makes_this_work(self):
        """Random wells qualify more often; the best-ranked wells first qualify rarely.

        The wording is deliberately not "never": that claim was made on five
        landscapes and refuted on 38, where the prefix design produced 12
        orderings, all positive. See validation/second-round-0.25.
        """

        ordered, _ = self._ordered()
        note = ordered["assay_design_note"]
        self.assertIn("at random", note)
        self.assertIn("extrapolation", note)
        self.assertNotIn("never supportable", note)
        measured = _rows(64, signal=False, seed=11)
        abstained = order_next_round(
            measured, _rows(20, signal=False, seed=5, start=900),
            outcomes=_split(measured), endpoint_column="outcome",
        )
        self.assertIn("calibration_note", abstained)

    def test_an_unknown_direction_is_rejected(self):
        measured = _rows(40, signal=True)
        with self.assertRaises(ValueError):
            order_next_round(
                measured, _rows(10, signal=True, start=900),
                outcomes=_split(measured), direction="sideways",
                endpoint_column="outcome",
            )


if __name__ == "__main__":
    unittest.main()
