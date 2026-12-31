"""Restricting a library to a set of positions, before anything is analysed.

A ranker trained on mutational tolerance selects away from a functional site,
because a buried contacting residue is where a substitution is most likely to
break something. Targeting a site is therefore a question about the library
submitted, not about the model.

The filter is deliberately upstream of analysis rather than a campaign gate. A
gate would analyse every candidate and then discard most of them, and analysis
is the expensive part, so filtering first makes the screen cost what the
filtered library costs.
"""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from protein_audit.models import SequenceRecord
from protein_audit.screening import restrict_records_to_positions


PARENT = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKA"


def _single(position: int, replacement: str = "W") -> SequenceRecord:
    index = position - 1
    letter = "Y" if PARENT[index] == replacement else replacement
    return SequenceRecord(
        identifier=f"{PARENT[index]}{position}{letter}",
        sequence=PARENT[:index] + letter + PARENT[index + 1:],
        description="",
    )


def _reference() -> SequenceRecord:
    return SequenceRecord(identifier="parent", sequence=PARENT, description="")


class FilterTests(unittest.TestCase):
    def test_it_keeps_only_the_listed_positions(self):
        records = [_single(p) for p in range(1, 21)]
        kept = list(restrict_records_to_positions(records, _reference(), frozenset({3, 5, 7})))
        self.assertEqual([r.identifier[1:-1] for r in kept], ["3", "5", "7"])

    def test_an_unmutated_candidate_is_dropped(self):
        """It has no substitutions, so none of them are on the listed positions."""

        kept = list(
            restrict_records_to_positions([_reference()], _reference(), frozenset({3}))
        )
        self.assertEqual(kept, [])

    def test_a_multi_site_candidate_needs_every_position_listed(self):
        """'Vary only these residues' is the useful meaning for a targeted campaign."""

        both = SequenceRecord(
            identifier="double",
            sequence="W" + PARENT[1:4] + "W" + PARENT[5:],
            description="",
        )
        self.assertEqual(
            list(restrict_records_to_positions([both], _reference(), frozenset({1}))), []
        )
        self.assertEqual(
            len(list(restrict_records_to_positions([both], _reference(), frozenset({1, 5})))),
            1,
        )

    def test_a_different_length_candidate_is_skipped_not_crashed(self):
        odd = SequenceRecord(identifier="short", sequence=PARENT[:30], description="")
        self.assertEqual(
            list(restrict_records_to_positions([odd], _reference(), frozenset({3}))), []
        )

    def test_it_refuses_without_a_reference(self):
        """Positions are parent-relative; without a parent they mean nothing."""

        with self.assertRaises(ValueError):
            list(restrict_records_to_positions([_single(3)], None, frozenset({3})))


class ResolverTests(unittest.TestCase):
    """The flag takes a list or a ligand-context manifest."""

    @classmethod
    def setUpClass(cls):
        import sys

        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
        from protein_audit.cli import _resolve_restricted_positions

        cls.resolve = staticmethod(_resolve_restricted_positions)

    def test_none_means_no_restriction(self):
        self.assertIsNone(self.resolve(None))
        self.assertIsNone(self.resolve(""))

    def test_a_comma_or_space_separated_list(self):
        self.assertEqual(self.resolve("3,5, 7"), frozenset({3, 5, 7}))
        self.assertEqual(self.resolve("11 12"), frozenset({11, 12}))

    def test_a_ligand_context_manifest_supplies_the_pocket(self):
        """A docked pocket is already written in this format; retyping it invites error."""

        manifest = {
            "schema_version": "protein-audit-ligand-context/1.0",
            "contact_residues": [{"position": 122}, {"position": 166}],
            "first_shell_residues": [{"position": 180}],
            "second_shell_residues": [{"position": 999}],
        }
        with TemporaryDirectory() as scratch:
            path = Path(scratch) / "pocket.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            resolved = self.resolve(str(path))
        self.assertEqual(resolved, frozenset({122, 166, 180}))
        self.assertNotIn(999, resolved, "the second shell is not the pocket")

    def test_a_nonsense_value_fails_loudly(self):
        with self.assertRaises(SystemExit):
            self.resolve("not-a-position")


class ContractTests(unittest.TestCase):
    def test_screen_fasta_accepts_the_argument(self):
        import inspect

        from protein_audit.screening import screen_fasta

        self.assertIn(
            "restrict_positions", inspect.signature(screen_fasta).parameters
        )

    def test_the_selection_function_was_not_touched(self):
        """The filter is upstream; rank_and_select_campaign is protected."""

        source = (
            Path(__file__).resolve().parents[1]
            / "src" / "protein_audit" / "campaign.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("restrict_positions", source)


if __name__ == "__main__":
    unittest.main()
