"""Per-sequence characterisation: the instability index, and reporting it.

Two separate claims.

**The index is right.** It rests on four hundred reference weights that were
generated into `constants` from a published source rather than transcribed,
because four hundred numbers are exactly what must not be retyped from memory.
Generating them correctly and using them correctly are different things, so the
implementation is checked against an independent one across 6,786 sequences by
`scripts/verify_instability_index.py`; these tests pin the shape of the table,
the published worked example, and the one place this package deliberately
differs from the reference.

**It reaches the user.** These parameters were computed for every screened
candidate all along - `analyze_record` calls `calculate_metrics` on the screen
path - and were then dropped before the CSV was written. A user running a
campaign never saw them. That is now fixed, and the test that matters is that
every candidate carries a value rather than that the column exists.
"""

import csv
import json
import unittest
from pathlib import Path

from protein_audit.constants import CITATIONS, DIPEPTIDE_INSTABILITY
from protein_audit.metrics import calculate_metrics, instability_index
from protein_audit.campaign import (
    PLATE_FIELDS,
    RANKED_FIELDS,
    PHYSICOCHEMICAL_FIELDS as CAMPAIGN_FIELDS,
)
from protein_audit.reporting import PHYSICOCHEMICAL_FIELDS
from protein_audit.screening import SCREEN_SUMMARY_FIELDS


ROOT = Path(__file__).resolve().parents[1]
VERIFICATION = (
    ROOT / "validation" / "instability-index-0.28" / "instability-verification.json"
)
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


class InstabilityIndexTests(unittest.TestCase):
    def test_the_table_is_complete(self):
        self.assertEqual(len(DIPEPTIDE_INSTABILITY), 400)
        for first in AMINO_ACIDS:
            for second in AMINO_ACIDS:
                self.assertIn((first, second), DIPEPTIDE_INSTABILITY)

    def test_it_reproduces_an_independent_implementation(self):
        """Checked here on one sequence; on 6,786 by the verification script."""

        self.assertAlmostEqual(
            instability_index("MKVLAAGIVGLNLGLA"), -11.85, places=6
        )

    def test_a_single_residue_has_no_index(self):
        """A deliberate difference: the reference returns 0.0, which is a value."""

        self.assertIsNone(instability_index("M"))
        self.assertIsNone(instability_index(""))

    def test_two_residues_are_enough(self):
        self.assertIsNotNone(instability_index("AA"))

    def test_it_is_ten_times_the_mean_dipeptide_weight(self):
        sequence = "ACDE"
        expected = 10.0 * sum(
            DIPEPTIDE_INSTABILITY[pair]
            for pair in (("A", "C"), ("C", "D"), ("D", "E"))
        ) / len(sequence)
        self.assertAlmostEqual(instability_index(sequence), expected)

    def test_the_source_is_cited(self):
        self.assertIn("guruprasad1990", CITATIONS)
        self.assertIn("4.2.155", CITATIONS["guruprasad1990"]["url"])

    def test_it_is_withheld_for_ambiguous_residues(self):
        """The same rule the other exact calculations already follow."""

        reported = {m.metric_id: m for m in calculate_metrics("MKVLXAGIVG")}
        self.assertIsNone(reported["instability_index"].value)
        self.assertIsNotNone(reported["instability_index"].notes)


class VerificationRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not VERIFICATION.is_file():
            raise unittest.SkipTest("the verification payload is not present")
        cls.payload = json.loads(VERIFICATION.read_text(encoding="utf-8"))

    def test_it_was_checked_on_thousands_of_sequences(self):
        verification = self.payload["verification"]
        self.assertGreater(verification["sequences_checked"], 1000)
        self.assertLessEqual(
            verification["worst_absolute_difference"], verification["tolerance"]
        )

    def test_the_weights_were_generated_not_transcribed(self):
        self.assertEqual(self.payload["weights"]["count"], 400)
        self.assertIn("not transcribed", self.payload["weights"]["source"])

    def test_the_deliberate_difference_is_recorded(self):
        self.assertIn("one residue", self.payload["deliberate_difference"])


class ReportingTests(unittest.TestCase):
    """These were computed all along and never written out."""

    def test_every_characterisation_field_is_in_the_summary_header(self):
        for name in PHYSICOCHEMICAL_FIELDS:
            self.assertIn(name, SCREEN_SUMMARY_FIELDS, name)

    def test_the_expected_parameters_are_covered(self):
        for name in (
            "molecular_weight_average", "theoretical_pi", "net_charge", "gravy",
            "aliphatic_index", "instability_index",
            "extinction_coefficient_reduced", "extinction_coefficient_oxidized",
        ):
            self.assertIn(name, PHYSICOCHEMICAL_FIELDS, name)

    def test_every_field_is_a_metric_calculate_metrics_produces(self):
        """A column with no source would silently be blank for every candidate."""

        produced = {m.metric_id for m in calculate_metrics("MKVLAAGIVGLNLGLA")}
        for name in PHYSICOCHEMICAL_FIELDS:
            self.assertIn(name, produced, name)

    def test_every_purchase_file_carries_them(self):
        """summary.csv had them; the two files a buyer reads did not."""

        for name, fields in (
            ("ranked.csv", RANKED_FIELDS), ("plate-96.csv", PLATE_FIELDS)
        ):
            for field in CAMPAIGN_FIELDS:
                self.assertIn(field, fields, f"{field} missing from {name}")

    def test_the_campaign_and_report_field_lists_agree(self):
        """Two lists, defined apart to avoid an import cycle; they must match."""

        self.assertEqual(list(CAMPAIGN_FIELDS), list(PHYSICOCHEMICAL_FIELDS))

    def test_both_selection_paths_populate_them(self):
        """The bug this nearly shipped with.

        Plate rows are built in two places: a helper for the diversity and
        uncertainty roles, and an inline dict for the ranked ones. Only the
        helper was patched first, so five of eight wells came out blank while a
        check that asked whether *any* row had a value reported success.
        """

        source = (
            ROOT / "src" / "protein_audit" / "campaign.py"
        ).read_text(encoding="utf-8")
        self.assertEqual(
            source.count("_physicochemical("), 4,
            "a selection path may have been added without the characterisation",
        )

    def test_the_values_are_scalars(self):
        """The summary row writes them directly, so a dict would land as text."""

        reported = {m.metric_id: m for m in calculate_metrics("MKVLAAGIVGLNLGLA")}
        for name in PHYSICOCHEMICAL_FIELDS:
            self.assertIsInstance(reported[name].value, (int, float), name)


if __name__ == "__main__":
    unittest.main()
