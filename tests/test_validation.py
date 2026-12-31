import unittest

from protein_audit.analysis import analyze_records
from protein_audit.models import PanelConfig, SequenceRecord
from protein_audit.selection import select_panel
from protein_audit.validation import (
    OutcomeValidationError,
    parse_objective,
    parse_outcomes_csv,
    validate_selection,
)


class ValidationTests(unittest.TestCase):
    def setUp(self):
        records = [
            SequenceRecord("a", "ACDEFGHIK"),
            SequenceRecord("b", "ACDEYGHIK"),
            SequenceRecord("c", "VVVVVVVVV"),
            SequenceRecord("d", "ACDEFGHIL"),
        ]
        self.results = analyze_records(records)
        self.selection = select_panel(self.results, PanelConfig(size=2, cluster_identity=0.8))

    def test_parse_requires_unique_sequence_ids(self):
        with self.assertRaisesRegex(OutcomeValidationError, "duplicate"):
            parse_outcomes_csv("sequence_id,yield\na,1\na,2\n")

    def test_parse_objective(self):
        self.assertEqual(parse_objective("yield_mg_l:max"), ("yield_mg_l", "max"))
        with self.assertRaises(OutcomeValidationError):
            parse_objective("yield_mg_l")

    def test_validation_reports_coverage_and_both_directions(self):
        rows = parse_outcomes_csv(
            "sequence_id,yield,aggregation\n"
            "a,10,0.4\n"
            "b,2,0.8\n"
            "c,9,0.1\n"
            "d,,0.5\n"
            "not_a_design,100,0.0\n"
        )
        report = validate_selection(
            self.results,
            self.selection,
            rows,
            {"yield": "max", "aggregation": "min"},
        )
        self.assertEqual(report["matched_sequence_count"], 4)
        self.assertEqual(report["unknown_outcome_ids"], ["not_a_design"])
        self.assertEqual(report["objectives"]["yield"]["missing_value_ids"], ["d"])
        self.assertIsNotNone(report["objectives"]["aggregation"]["difference_in_desired_direction"])

    def test_non_numeric_outcome_is_rejected(self):
        rows = parse_outcomes_csv("sequence_id,yield\na,high\n")
        with self.assertRaisesRegex(OutcomeValidationError, "non-numeric"):
            validate_selection(self.results, self.selection, rows, {"yield": "max"})

    def test_empirical_best_set_preserves_cutoff_ties(self):
        rows = parse_outcomes_csv(
            "sequence_id,yield\n"
            "a,10\n"
            "b,8\n"
            "c,8\n"
            "d,1\n"
        )
        report = validate_selection(self.results, self.selection, rows, {"yield": "max"})
        details = report["objectives"]["yield"]
        self.assertEqual(details["empirical_best_panel_size"], 2)
        self.assertEqual(details["empirical_best_tie_set_size"], 3)
        self.assertEqual(details["empirical_best_ids"], ["a", "b", "c"])


if __name__ == "__main__":
    unittest.main()
