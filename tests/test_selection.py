import unittest

from protein_audit.analysis import analyze_records
from protein_audit.models import AuditConfig, PanelConfig, SequenceRecord
from protein_audit.selection import pareto_front, select_panel


class SelectionTests(unittest.TestCase):
    def test_exact_duplicate_removed_and_selection_is_deterministic(self):
        records = [
            SequenceRecord("a", "ACDEFGHIK"),
            SequenceRecord("b", "ACDEFGHIK"),
            SequenceRecord("c", "ACDEYGHIK"),
            SequenceRecord("d", "WYVVVVVIL"),
        ]
        results = analyze_records(records, config=AuditConfig())
        config = PanelConfig(size=2, cluster_identity=0.80)
        first = select_panel(results, config)
        second = select_panel(results, config)
        self.assertEqual(first.selected_ids, second.selected_ids)
        self.assertEqual(len(first.selected_ids), 2)
        self.assertTrue("a" in first.excluded or "b" in first.excluded)
        self.assertIn("d", first.selected_ids)

    def test_fixed_reference_position_handles_substitution(self):
        reference = SequenceRecord("parent", "ACDE")
        records = [SequenceRecord("good", "ACDE"), SequenceRecord("bad", "ACDQ")]
        results = analyze_records(records, reference=reference)
        selection = select_panel(results, PanelConfig(size=2, fixed_positions={4: "E"}))
        self.assertEqual(selection.selected_ids, ["good"])
        self.assertIn("fixed reference position 4", selection.excluded["bad"][0])

    def test_pareto_front(self):
        points = [("a", (1.0, 2.0)), ("b", (2.0, 1.0)), ("c", (3.0, 3.0))]
        self.assertEqual(pareto_front(points), {"a", "b"})


if __name__ == "__main__":
    unittest.main()

