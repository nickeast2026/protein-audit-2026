import unittest

from protein_audit.plate_evaluation import mutation_jaccard, select_ranked_portfolio


class PlateEvaluationTests(unittest.TestCase):
    def test_family_and_coverage_reservations_are_distinct(self):
        families = ["A", "A", "B", "B", "C", "C", "D", "D"]
        strata = ["x", "x", "x", "y", "x", "z", "w", "w"]
        selected = select_ranked_portfolio(
            range(8), plate_size=6, exploitation_slots=2, family_slots=2,
            coverage_slots=1, family_ids=families, coverage_strata=strata,
            similarity=lambda left, right: 0.0, diversity_threshold=0.9,
        )
        self.assertEqual([item.role for item in selected], [
            "exploitation", "exploitation", "family-coverage", "family-coverage",
            "coverage-learning", "ranked-backfill",
        ])
        self.assertEqual([item.index for item in selected], [0, 1, 2, 4, 3, 5])

    def test_family_cap_can_create_an_explicit_shortfall(self):
        selected = select_ranked_portfolio(
            range(6), plate_size=6, exploitation_slots=6, family_slots=0,
            coverage_slots=0, family_ids=["A", "A", "A", "B", "B", "B"],
            coverage_strata=[str(index) for index in range(6)],
            similarity=lambda left, right: 0.0, diversity_threshold=None,
            family_cap=2,
        )
        self.assertEqual(len(selected), 4)
        self.assertEqual([item.index for item in selected], [0, 1, 3, 4])

    def test_diversity_filter_is_strict_and_outcome_free(self):
        similarities = {(1, 0): 0.9, (2, 0): 0.2, (2, 1): 0.2}

        def similarity(left, right):
            return similarities.get((max(left, right), min(left, right)), 0.0)

        selected = select_ranked_portfolio(
            range(3), plate_size=2, exploitation_slots=2, family_slots=0,
            coverage_slots=0, family_ids=["A"] * 3, coverage_strata=["x"] * 3,
            similarity=similarity, diversity_threshold=0.9,
        )
        self.assertEqual([item.index for item in selected], [0, 2])

    def test_mutation_jaccard_handles_reference_and_variants(self):
        self.assertEqual(mutation_jaccard(frozenset(), frozenset()), 1.0)
        self.assertEqual(
            mutation_jaccard(frozenset({"A1V", "G2D"}), frozenset({"A1V", "L3P"})),
            1 / 3,
        )

    def test_coverage_can_use_a_separate_uncertainty_order(self):
        selected = select_ranked_portfolio(
            range(5), plate_size=3, exploitation_slots=1, family_slots=0,
            coverage_slots=2, family_ids=["A"] * 5,
            coverage_strata=["x", "x", "y", "z", "w"],
            similarity=lambda left, right: 0.0, diversity_threshold=None,
            coverage_ranked_indices=[4, 3, 2, 1, 0],
        )
        self.assertEqual([item.index for item in selected], [0, 4, 3])


if __name__ == "__main__":
    unittest.main()
