import unittest

from protein_audit.mutation_interaction import (
    CONTACTING,
    NO_CONTACT,
    NOT_APPLICABLE,
    SINGLE,
    UNMAPPED,
    mutation_interaction_context,
    unmapped_interaction_context,
)


def _context(mutation, position, xyz, exposure="likely_buried"):
    return {
        "mutation": mutation,
        "reference_position": position,
        "ca_xyz": xyz,
        "exposure_proxy": exposure,
    }


class MutationInteractionTests(unittest.TestCase):
    def test_single_substitution_is_not_an_additive_estimate(self):
        value = mutation_interaction_context([_context("W168F", 168, (0.0, 0.0, 0.0))])
        self.assertEqual(value["interaction_status"], SINGLE)
        self.assertFalse(value["additivity_assumption_violated"])
        self.assertEqual(value["contacting_pair_count"], 0)

    def test_distant_positions_leave_additivity_intact(self):
        value = mutation_interaction_context([
            _context("W168F", 168, (0.0, 0.0, 0.0)),
            _context("N320H", 320, (30.0, 0.0, 0.0)),
        ])
        self.assertEqual(value["interaction_status"], NO_CONTACT)
        self.assertFalse(value["additivity_assumption_violated"])
        self.assertEqual(value["contacting_pair_count"], 0)
        self.assertEqual(value["min_pair_distance_angstrom"], 30.0)

    def test_shared_contact_shell_marks_additivity_violated(self):
        value = mutation_interaction_context([
            _context("T297N", 297, (0.0, 0.0, 0.0)),
            _context("W339Y", 339, (4.0, 0.0, 0.0)),
        ])
        self.assertEqual(value["interaction_status"], CONTACTING)
        self.assertTrue(value["additivity_assumption_violated"])
        self.assertEqual(value["contacting_pair_count"], 1)
        self.assertEqual(value["buried_contacting_pair_count"], 1)

    def test_contacting_charge_and_volume_are_summed_over_contacting_pairs_only(self):
        # E->K is +2 and Y->K is +1; volume rises 30.2 then falls 25.0, net +5.2.
        value = mutation_interaction_context([
            _context("E420K", 420, (0.0, 0.0, 0.0)),
            _context("Y423K", 423, (5.0, 0.0, 0.0)),
        ])
        self.assertEqual(value["contacting_charge_change"], 3)
        self.assertAlmostEqual(value["contacting_volume_increase_angstrom3"], 5.2, places=1)

    def test_distant_pair_contributes_no_charge_or_volume(self):
        value = mutation_interaction_context([
            _context("E420K", 420, (0.0, 0.0, 0.0)),
            _context("Y423K", 423, (40.0, 0.0, 0.0)),
        ])
        self.assertEqual(value["contacting_charge_change"], 0)
        self.assertEqual(value["contacting_volume_increase_angstrom3"], 0.0)

    def test_only_buried_pairs_count_as_buried(self):
        value = mutation_interaction_context([
            _context("T297N", 297, (0.0, 0.0, 0.0), exposure="likely_exposed"),
            _context("W339Y", 339, (4.0, 0.0, 0.0)),
        ])
        self.assertEqual(value["contacting_pair_count"], 1)
        self.assertEqual(value["buried_contacting_pair_count"], 0)

    def test_absent_coordinates_are_reported_not_assumed_independent(self):
        value = unmapped_interaction_context(3)
        self.assertEqual(value["interaction_status"], UNMAPPED)
        self.assertFalse(value["additivity_assumption_violated"])
        self.assertEqual(unmapped_interaction_context(1)["interaction_status"], SINGLE)
        self.assertEqual(unmapped_interaction_context(0)["interaction_status"], NOT_APPLICABLE)

    def test_unparseable_or_uncoordinated_entries_are_skipped(self):
        value = mutation_interaction_context([
            _context("W168F", 168, (0.0, 0.0, 0.0)),
            {"mutation": "insertion", "reference_position": 200, "ca_xyz": None},
        ])
        self.assertEqual(value["mapped_mutation_count"], 1)
        self.assertEqual(value["interaction_status"], SINGLE)

    def test_three_mutations_report_every_pair(self):
        value = mutation_interaction_context([
            _context("A176V", 176, (0.0, 0.0, 0.0)),
            _context("L177I", 177, (4.0, 0.0, 0.0)),
            _context("N320H", 320, (40.0, 0.0, 0.0)),
        ])
        self.assertEqual(value["mapped_pair_count"], 3)
        self.assertEqual(value["contacting_pair_count"], 1)
        self.assertTrue(value["additivity_assumption_violated"])


if __name__ == "__main__":
    unittest.main()
