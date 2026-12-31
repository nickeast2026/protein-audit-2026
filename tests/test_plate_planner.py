import unittest

from protein_audit.plate_planner import build_first_plate_plan


def _families(count: int, singletons: int, largest: int = 1):
    return {
        "family_count": count,
        "singleton_family_count": singletons,
        "largest_family_size": largest,
    }


def _method(*, fixed: bool = False, mutation_families: int = 0):
    return {
        "fixed_construct_detected": fixed,
        "detected_mutation_family_count": mutation_families,
        "dominant_length_fraction": 1.0,
        "sample_mean_identity_to_consensus": 0.95 if fixed else None,
    }


class FirstPlatePlannerTests(unittest.TestCase):
    def _plan(self, **updates):
        values = {
            "candidate_count": 10_000,
            "total_capacity": 96,
            "control_count": 0,
            "goal": "balanced",
            "planning_mode": "adaptive",
            "family_clustering": _families(1, 0, 10_000),
            "first_plate_method": _method(fixed=True),
            "requested_family_slots": 0,
            "requested_coverage_slots": 0,
            "family_slots_overridden": False,
            "coverage_slots_overridden": False,
            "requested_family_cap": None,
            "family_cap_overridden": False,
            "reference_supplied": False,
        }
        values.update(updates)
        return build_first_plate_plan(**values)

    def test_fixed_construct_uses_mutation_coverage_not_family_reservations(self):
        plan = self._plan(goal="activity")
        self.assertEqual(plan["library_class"], "fixed-construct-mutation-library")
        self.assertEqual(plan["allocation"]["family_diversity_slots"], 0)
        self.assertEqual(plan["allocation"]["coverage_learning_slots"], 19)
        self.assertEqual(plan["allocation"]["exploitation_slots"], 77)
        self.assertIsNone(plan["family_cap"]["maximum_per_sequence_family"])

    def test_reference_free_library_buys_broad_family_coverage(self):
        plan = self._plan(
            family_clustering=_families(120, 100, 15),
            first_plate_method=_method(),
        )
        self.assertEqual(plan["library_class"], "heterogeneous-or-reference-free-library")
        self.assertEqual(plan["allocation"]["family_diversity_slots"], 34)
        self.assertEqual(plan["allocation"]["coverage_learning_slots"], 19)
        self.assertEqual(plan["allocation"]["exploitation_slots"], 43)
        self.assertEqual(plan["family_cap"]["maximum_per_sequence_family"], 1)

    def test_mixed_mutation_families_reproduce_principled_cap_six(self):
        plan = self._plan(
            candidate_count=12_851,
            family_clustering=_families(17, 0, 829),
            first_plate_method=_method(mutation_families=17),
        )
        self.assertEqual(plan["library_class"], "mixed-related-mutation-families")
        self.assertEqual(plan["family_cap"]["maximum_per_sequence_family"], 6)
        self.assertEqual(plan["allocation"]["family_diversity_slots"], 17)
        self.assertEqual(plan["allocation"]["coverage_learning_slots"], 24)
        self.assertEqual(plan["allocation"]["exploitation_slots"], 55)

    def test_complete_library_does_not_manufacture_exploration_roles(self):
        plan = self._plan(
            candidate_count=40,
            family_clustering=_families(20, 10, 5),
            first_plate_method=_method(),
        )
        self.assertEqual(plan["library_class"], "complete-library")
        self.assertEqual(plan["allocation"]["family_diversity_slots"], 0)
        self.assertEqual(plan["allocation"]["coverage_learning_slots"], 0)

    def test_user_overrides_are_retained_and_controls_are_never_invented(self):
        plan = self._plan(
            control_count=2,
            requested_family_slots=10,
            requested_coverage_slots=5,
            family_slots_overridden=True,
            coverage_slots_overridden=True,
            requested_family_cap=None,
            family_cap_overridden=True,
        )
        self.assertEqual(plan["allocation"]["family_diversity_slots"], 10)
        self.assertEqual(plan["allocation"]["coverage_learning_slots"], 5)
        self.assertEqual(plan["allocation"]["exploitation_slots"], 79)
        self.assertIsNone(plan["family_cap"]["maximum_per_sequence_family"])
        self.assertEqual(plan["controls"]["automatically_invented_control_count"], 0)

    def test_fixed_mode_preserves_configured_allocation(self):
        plan = self._plan(
            planning_mode="fixed",
            requested_family_slots=24,
            requested_coverage_slots=24,
            requested_family_cap=6,
        )
        self.assertEqual(plan["allocation"]["exploitation_slots"], 48)
        self.assertEqual(plan["allocation"]["family_diversity_slots"], 24)
        self.assertEqual(plan["allocation"]["coverage_learning_slots"], 24)
        self.assertEqual(plan["family_cap"]["maximum_per_sequence_family"], 6)


if __name__ == "__main__":
    unittest.main()
