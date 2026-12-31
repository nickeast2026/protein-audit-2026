"""Direction estimation from measured wells, and the clause that can express it.

A library whose measured winners moved away from the parent inverts every
conservation-derived signal.  Across 214 ProteinGym assays that is rare -- 7
assays, 3.3% -- so this is a diagnostic for an uncommon case rather than a
default behaviour, and it abstains unless a measured plate clearly resolves the
direction.  Ranking backwards on a misread is worse than keeping the default.
"""

import random
import unittest

from protein_audit.campaign import RANK_PROFILES, _order_clause
from protein_audit.plate_policy import (
    MINIMUM_DIRECTION_CORRELATION,
    MINIMUM_DIRECTION_OBSERVATIONS,
    estimate_ranking_direction,
    rank_profile_order,
)


def _correlated(rng, count, slope, noise=0.35):
    conservation = [rng.random() for _ in range(count)]
    outcomes = [slope * value + rng.gauss(0.0, noise) for value in conservation]
    return conservation, outcomes


class DirectionEstimateTests(unittest.TestCase):
    def test_conservative_libraries_resolve_to_conserve(self):
        conservation, outcomes = _correlated(random.Random(1), 96, 1.0)
        result = estimate_ranking_direction(conservation, outcomes, rounds=400)
        self.assertEqual(result.status, "conserve")
        self.assertEqual(result.sign, 1)
        self.assertTrue(result.resolved)
        self.assertGreater(result.low, 0.0)

    def test_improvement_libraries_resolve_to_diversify(self):
        conservation, outcomes = _correlated(random.Random(2), 96, -1.0)
        result = estimate_ranking_direction(conservation, outcomes, rounds=400)
        self.assertEqual(result.status, "diversify")
        self.assertEqual(result.sign, -1)
        self.assertLess(result.high, 0.0)

    def test_noise_abstains_across_many_seeds(self):
        # A 95% interval excludes zero by chance often enough that, against a
        # 3.3% base rate of real inversion, most calls would be false. Pure noise
        # must abstain essentially always, not merely usually.
        called = 0
        for seed in range(40):
            rng = random.Random(seed)
            conservation = [rng.random() for _ in range(96)]
            outcomes = [rng.gauss(0.0, 1.0) for _ in range(96)]
            result = estimate_ranking_direction(
                conservation, outcomes, seed=seed, rounds=400
            )
            called += result.resolved
        self.assertEqual(called, 0, f"{called}/40 noise runs claimed a direction")

    def test_a_real_but_small_correlation_abstains(self):
        rng = random.Random(11)
        conservation = [rng.random() for _ in range(96)]
        outcomes = [0.05 * value + rng.gauss(0.0, 1.0) for value in conservation]
        result = estimate_ranking_direction(conservation, outcomes, rounds=400)
        self.assertEqual(result.status, "abstained")
        self.assertLess(result.low, MINIMUM_DIRECTION_CORRELATION)

    def test_too_few_wells_abstains_before_correlating(self):
        conservation, outcomes = _correlated(random.Random(4), MINIMUM_DIRECTION_OBSERVATIONS - 1, 1.0)
        result = estimate_ranking_direction(conservation, outcomes, rounds=200)
        self.assertEqual(result.status, "abstained")
        self.assertIsNone(result.correlation)
        self.assertIn("floor", result.reason)

    def test_a_flat_signal_abstains(self):
        result = estimate_ranking_direction([1.0] * 96, [float(i) for i in range(96)], rounds=200)
        self.assertEqual(result.status, "abstained")
        self.assertIn("spread", result.reason)

    def test_estimates_are_reproducible_and_length_checked(self):
        conservation, outcomes = _correlated(random.Random(5), 96, 1.0)
        first = estimate_ranking_direction(conservation, outcomes, seed=9, rounds=200)
        second = estimate_ranking_direction(conservation, outcomes, seed=9, rounds=200)
        self.assertEqual(first.to_dict(), second.to_dict())
        with self.assertRaises(ValueError):
            estimate_ranking_direction([1.0, 2.0], [1.0])


class DirectionOrderingTests(unittest.TestCase):
    def _pair(self):
        return [
            {"sequence_id": "tolerant", "sequence": "ACDE",
             "mutation_fitness_rank_score": 0.9},
            {"sequence_id": "divergent", "sequence": "ACDE",
             "mutation_fitness_rank_score": 0.1},
        ]

    def test_default_direction_is_unchanged(self):
        for profile in RANK_PROFILES:
            with self.subTest(profile=profile):
                self.assertEqual(_order_clause(profile), _order_clause(profile, "unspecified", "balanced", "conserve"))

    def test_conserve_prefers_the_tolerated_candidate(self):
        self.assertEqual(
            rank_profile_order(self._pair(), profile="balanced", mutation_direction="conserve")[0], 0
        )

    def test_diversify_inverts_the_mutation_evidence_block(self):
        self.assertEqual(
            rank_profile_order(self._pair(), profile="balanced", mutation_direction="diversify")[0], 1
        )

    def test_diversify_also_applies_to_the_default_first_plate_profile(self):
        self.assertEqual(
            rank_profile_order(self._pair(), profile="first-plate", mutation_direction="diversify")[0], 1
        )

    def test_direction_does_not_override_safety_or_measured_evidence(self):
        candidates = self._pair()
        candidates[1]["high_findings"] = 3
        self.assertEqual(
            rank_profile_order(candidates, profile="balanced", mutation_direction="diversify")[0], 0
        )
        candidates = self._pair()
        candidates[1]["measured_deleterious_effect_count"] = 5
        self.assertEqual(
            rank_profile_order(candidates, profile="balanced", mutation_direction="diversify")[0], 0
        )

    def test_an_unknown_direction_is_rejected(self):
        with self.assertRaises(ValueError):
            _order_clause("balanced", "unspecified", "balanced", "sideways")


if __name__ == "__main__":
    unittest.main()
