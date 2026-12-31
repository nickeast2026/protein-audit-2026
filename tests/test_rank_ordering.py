"""The ranking clause must apply one stated principle consistently.

campaign.py states it directly: applicable assay-specific mutation plausibility
outranks generic cross-protein solubility priors.  Until 0.24 that held only for
the first-plate profile; eight other profiles fell through to a solubility-first
chain whenever their own evidence was absent, which is the normal cold-start
case.  These tests pin the principle so it cannot silently regress again.
"""

import unittest

from protein_audit.campaign import RANK_PROFILES, _order_clause
from protein_audit.plate_policy import rank_profile_order


# Profiles whose declared endpoint IS soluble production. For these, ranking on
# solubility priors first is correct and must be preserved.
SOLUBLE_PRODUCTION_PROFILES = frozenset({
    "developability", "cytosolic-expression", "secreted-expression",
})
MUTATION_TERM = "mutation_fitness_rank_score IS NULL ASC"
PRESCREEN_TERM = "trained_production_rank_score IS NULL ASC"
MEASURED_TERM = "measured_deleterious_effect_count ASC"


class OrderClauseStructureTests(unittest.TestCase):
    def test_measured_outcomes_outrank_every_prediction(self):
        for profile in RANK_PROFILES:
            clause = _order_clause(profile)
            with self.subTest(profile=profile):
                self.assertIn(MEASURED_TERM, clause)
                if MUTATION_TERM in clause:
                    self.assertLess(clause.index(MEASURED_TERM), clause.index(MUTATION_TERM))
                if PRESCREEN_TERM in clause:
                    self.assertLess(clause.index(MEASURED_TERM), clause.index(PRESCREEN_TERM))

    def test_non_solubility_profiles_rank_mutation_evidence_first(self):
        for profile in RANK_PROFILES:
            if profile in SOLUBLE_PRODUCTION_PROFILES:
                continue
            clause = _order_clause(profile)
            with self.subTest(profile=profile):
                self.assertIn(MUTATION_TERM, clause)
                self.assertIn(PRESCREEN_TERM, clause)
                self.assertLess(clause.index(MUTATION_TERM), clause.index(PRESCREEN_TERM))

    def test_soluble_production_profiles_still_rank_prescreens_first(self):
        for profile in sorted(SOLUBLE_PRODUCTION_PROFILES):
            clause = _order_clause(profile)
            with self.subTest(profile=profile):
                self.assertLess(clause.index(PRESCREEN_TERM), clause.index(MUTATION_TERM))

    def test_production_context_prefix_is_unchanged(self):
        self.assertTrue(
            _order_clause("balanced", "ecoli-cytosolic").startswith(
                "COALESCE(signal_peptide_like, 0) ASC"
            )
        )
        self.assertTrue(
            _order_clause("balanced", "secreted").startswith(
                "COALESCE(signal_peptide_like, 0) DESC"
            )
        )


class OrderBehaviourTests(unittest.TestCase):
    """The clause is only worth testing through the ordering it actually produces."""

    def _pair(self):
        return [
            {
                "sequence_id": "soluble-but-implausible",
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "protein_sol_score": 0.99,
                "trained_production_rank_score": 0.99,
                "trained_prescreen_score": 0.99,
                "mutation_fitness_rank_score": 0.01,
            },
            {
                "sequence_id": "plausible-but-less-soluble",
                "sequence": "ACDEFGHIKLMNPQRSTVWY",
                "protein_sol_score": 0.01,
                "trained_production_rank_score": 0.01,
                "trained_prescreen_score": 0.01,
                "mutation_fitness_rank_score": 0.99,
            },
        ]

    def test_activity_profiles_prefer_the_plausible_mutant(self):
        for profile in RANK_PROFILES:
            if profile in SOLUBLE_PRODUCTION_PROFILES:
                continue
            with self.subTest(profile=profile):
                self.assertEqual(rank_profile_order(self._pair(), profile=profile)[0], 1)

    def test_soluble_production_profiles_prefer_the_soluble_candidate(self):
        for profile in sorted(SOLUBLE_PRODUCTION_PROFILES):
            with self.subTest(profile=profile):
                self.assertEqual(rank_profile_order(self._pair(), profile=profile)[0], 0)

    def test_a_measured_deleterious_result_still_beats_any_prediction(self):
        candidates = self._pair()
        candidates[1]["measured_deleterious_effect_count"] = 4
        for profile in RANK_PROFILES:
            if profile in SOLUBLE_PRODUCTION_PROFILES:
                continue
            with self.subTest(profile=profile):
                self.assertEqual(rank_profile_order(candidates, profile=profile)[0], 0)

    def test_high_severity_findings_still_outrank_the_change(self):
        candidates = self._pair()
        candidates[1]["high_findings"] = 2
        for profile in ("balanced", "enzyme-preservation", "folding-stability"):
            with self.subTest(profile=profile):
                self.assertEqual(rank_profile_order(candidates, profile=profile)[0], 0)


if __name__ == "__main__":
    unittest.main()
