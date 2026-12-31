import random
import statistics
import unittest

from protein_audit.campaign import RANK_PROFILES
from protein_audit.plate_policy import (
    empirical_p_value,
    evaluate_plate,
    matched_random_null,
    quantile_threshold,
    rank_profile_order,
    spearman,
)


class SpearmanTests(unittest.TestCase):
    def test_perfect_agreement_and_perfect_inversion(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertAlmostEqual(spearman(values, values), 1.0)
        self.assertAlmostEqual(spearman(values, list(reversed(values))), -1.0)

    def test_monotone_transform_is_rank_invariant(self):
        values = [1.0, 2.0, 3.0, 4.0, 9.0]
        squared = [value ** 3 for value in values]
        self.assertAlmostEqual(spearman(values, squared), 1.0)

    def test_ties_use_average_ranks(self):
        self.assertAlmostEqual(spearman([1.0, 1.0, 2.0, 2.0], [1.0, 1.0, 2.0, 2.0]), 1.0)

    def test_undefined_cases_return_none(self):
        self.assertIsNone(spearman([1.0, 2.0], [2.0, 1.0]))
        self.assertIsNone(spearman([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))

    def test_length_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            spearman([1.0, 2.0, 3.0], [1.0, 2.0])


class EvaluatePlateTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(19)
        self.population = [rng.gauss(0.0, 1.0) for _ in range(1000)]
        self.top = sorted(
            range(len(self.population)), key=lambda index: -self.population[index]
        )[:96]

    def test_a_perfect_plate_beats_the_population_on_every_metric(self):
        metrics = evaluate_plate(
            self.population, self.top, policy="oracle", seed=1, rounds=200
        )
        self.assertGreater(metrics.plate_mean.point, metrics.population_mean)
        self.assertGreater(metrics.mean_uplift.point, 0.0)
        self.assertGreater(metrics.hit_rate.point, 0.5)
        self.assertEqual(metrics.plate_max.point, max(self.population))

    def test_bootstrap_interval_brackets_the_point_estimate(self):
        metrics = evaluate_plate(
            self.population, self.top, policy="oracle", seed=2, rounds=400
        )
        self.assertLessEqual(metrics.plate_mean.low, metrics.plate_mean.point)
        self.assertGreaterEqual(metrics.plate_mean.high, metrics.plate_mean.point)
        self.assertLessEqual(metrics.hit_rate.low, metrics.hit_rate.point)
        self.assertGreaterEqual(metrics.hit_rate.high, metrics.hit_rate.point)

    def test_extremum_interval_is_flagged_as_unreliable(self):
        metrics = evaluate_plate(
            self.population, self.top, policy="oracle", seed=3, rounds=200
        )
        self.assertFalse(metrics.plate_max.reliable)
        self.assertIsNotNone(metrics.plate_max.note)
        # Resampling with replacement can never exceed the observed maximum.
        self.assertLessEqual(metrics.plate_max.high, metrics.plate_max.point)

    def test_results_are_reproducible_from_the_seed(self):
        first = evaluate_plate(self.population, self.top, policy="p", seed=7, rounds=200)
        second = evaluate_plate(self.population, self.top, policy="p", seed=7, rounds=200)
        third = evaluate_plate(self.population, self.top, policy="p", seed=8, rounds=200)
        self.assertEqual(first.to_dict(), second.to_dict())
        self.assertNotEqual(first.plate_mean.low, third.plate_mean.low)

    def test_spearman_is_reported_only_when_scores_are_supplied(self):
        without = evaluate_plate(self.population, self.top, policy="p", seed=1, rounds=100)
        self.assertIsNone(without.spearman)
        scores = list(self.population)
        with_scores = evaluate_plate(
            self.population, self.top, policy="p", scores=scores, seed=1, rounds=100
        )
        self.assertIsNotNone(with_scores.spearman)
        self.assertAlmostEqual(with_scores.spearman.point, 1.0)

    def test_enrichment_ratio_abstains_unless_the_scale_is_a_ratio_scale(self):
        metrics = evaluate_plate(
            self.population, self.top, policy="p", seed=1, rounds=100
        )
        # This population crosses zero. Its mean is positive but tiny, so a ratio
        # would report a meaningless several-hundred-fold "enrichment".
        self.assertLess(min(self.population), 0.0)
        self.assertIsNone(metrics.enrichment_ratio)
        self.assertGreater(metrics.mean_uplift.point, 0.0)
        shifted = [value - min(self.population) for value in self.population]
        ratio = evaluate_plate(shifted, self.top, policy="p", seed=1, rounds=100)
        self.assertIsNotNone(ratio.enrichment_ratio)
        self.assertGreater(ratio.enrichment_ratio.point, 1.0)
        self.assertLess(ratio.enrichment_ratio.point, 10.0)

    def test_hit_threshold_can_be_supplied_or_derived(self):
        derived = evaluate_plate(
            self.population, self.top, policy="p", hit_quantile=0.75, seed=1, rounds=100
        )
        self.assertEqual(derived.hit_threshold, quantile_threshold(self.population, 0.75))
        self.assertIn("75%", derived.hit_threshold_source)
        absolute = evaluate_plate(
            self.population, self.top, policy="p", hit_threshold=1.5, seed=1, rounds=100
        )
        self.assertEqual(absolute.hit_threshold, 1.5)
        self.assertIn("caller-supplied", absolute.hit_threshold_source)

    def test_invalid_selections_are_rejected(self):
        with self.assertRaises(ValueError):
            evaluate_plate([], [0], policy="p")
        with self.assertRaises(ValueError):
            evaluate_plate(self.population, [], policy="p")
        with self.assertRaises(ValueError):
            evaluate_plate(self.population, [1, 1], policy="p")
        with self.assertRaises(ValueError):
            evaluate_plate(self.population, [99999], policy="p")
        with self.assertRaises(ValueError):
            evaluate_plate(self.population, [1, 2, 3], policy="p", scores=[0.0])


class RandomNullTests(unittest.TestCase):
    def setUp(self):
        rng = random.Random(23)
        self.population = [rng.gauss(0.0, 1.0) for _ in range(500)]

    def test_random_plates_centre_on_the_population_mean(self):
        threshold = quantile_threshold(self.population, 0.90)
        null = matched_random_null(
            self.population, plate_size=96, hit_threshold=threshold, seed=5, rounds=500
        )
        self.assertAlmostEqual(
            null["mean"]["point"], statistics.fmean(self.population), delta=0.05
        )
        self.assertAlmostEqual(null["hit_rate"]["point"], 0.10, delta=0.03)

    def test_null_is_reproducible_from_the_seed(self):
        threshold = quantile_threshold(self.population, 0.90)
        first = matched_random_null(
            self.population, plate_size=96, hit_threshold=threshold, seed=5, rounds=200
        )
        second = matched_random_null(
            self.population, plate_size=96, hit_threshold=threshold, seed=5, rounds=200
        )
        self.assertEqual(first, second)

    def test_plate_size_must_be_positive(self):
        with self.assertRaises(ValueError):
            matched_random_null(self.population, plate_size=0, hit_threshold=0.0)

    def test_empirical_p_value_bounds(self):
        null = [float(value) for value in range(100)]
        self.assertLess(empirical_p_value(1000.0, null), 0.02)
        self.assertGreater(empirical_p_value(-1.0, null), 0.98)


class RankProfileOrderTests(unittest.TestCase):
    def _candidates(self):
        return [
            {"sequence_id": "low", "sequence": "AAAAAAAA", "protein_sol_score": 0.20},
            {"sequence_id": "high", "sequence": "CCCCCCCC", "protein_sol_score": 0.90},
            {"sequence_id": "risky", "sequence": "DDDDDDDD", "protein_sol_score": 0.95,
             "high_findings": 3},
        ]

    def test_every_shipped_profile_executes_against_the_real_schema(self):
        for profile in RANK_PROFILES:
            order = rank_profile_order(self._candidates(), profile=profile)
            self.assertEqual(sorted(order), [0, 1, 2])

    def test_every_first_plate_goal_and_production_context_executes(self):
        goals = (
            "balanced", "activity", "expression", "folding-stability",
            "function-preservation", "binding",
        )
        for goal in goals:
            order = rank_profile_order(
                self._candidates(), profile="first-plate", first_plate_goal=goal
            )
            self.assertEqual(sorted(order), [0, 1, 2])
        for context in ("unspecified", "ecoli-cytosolic", "ecoli-periplasmic", "secreted"):
            order = rank_profile_order(
                self._candidates(), profile="balanced", production_context=context
            )
            self.assertEqual(sorted(order), [0, 1, 2])

    def test_high_severity_findings_are_ranked_last(self):
        order = rank_profile_order(self._candidates(), profile="balanced")
        self.assertEqual(order[-1], 2)

    def test_ordering_is_deterministic(self):
        candidates = self._candidates()
        self.assertEqual(
            rank_profile_order(candidates, profile="first-plate"),
            rank_profile_order(candidates, profile="first-plate"),
        )

    def test_unknown_columns_and_empty_input_are_rejected(self):
        with self.assertRaises(ValueError):
            rank_profile_order([{"not_a_column": 1}])
        with self.assertRaises(ValueError):
            rank_profile_order([])

    def test_columns_the_campaign_never_produced_stay_null(self):
        # A campaign with no NetSolP extra installed must still rank.
        order = rank_profile_order(
            [
                {"sequence_id": "a", "sequence": "AAAA", "netsolp_score": None},
                {"sequence_id": "b", "sequence": "CCCC", "protein_sol_score": 0.8},
            ],
            profile="first-plate",
        )
        self.assertEqual(order[0], 1)


if __name__ == "__main__":
    unittest.main()
