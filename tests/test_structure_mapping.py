"""Mapping variant positions onto structure residues, and the trap in doing it.

A wrong residue mapping does not raise. It scores a different residue and
returns a plausible number, which is how a structure-based comparison gets
quietly corrupted. The DDGun work hit two silent off-by-one traps of exactly
this kind before this mapping existed.

So the invariant these tests hold is not "the file is present" but "every
position it lists is one where the structure's own residue equals the parent's",
re-derived here from the FireProtDB table rather than read back out of the file
that claims it.

The second thing worth protecting is the ambiguity guard. Identity cannot choose
between offsets in a repeat protein: on polyubiquitin a ubiquitin structure
matches nine offsets at a perfect 76 of 76, and an earlier version of the script
took whichever the counter happened to return first. Ambiguous now means
unmapped, and the polyubiquitin entry is pinned as the worked example.
"""

import ast
import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAPPING = ROOT / "validation" / "campaign-retrospective-0.27" / "structure-mapping.json"
SCRIPT = ROOT / "scripts" / "build_structure_mapping_0_27.py"


def _load():
    if not MAPPING.is_file():
        raise unittest.SkipTest("the structure mapping is not present")
    return json.loads(MAPPING.read_text(encoding="utf-8"))


def _parents():
    """Parent sequences, from the source table rather than from the mapping."""
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import build_structure_mapping_0_27 as builder

        if not builder.RAW_FIREPROTDB.is_file():
            raise unittest.SkipTest("the FireProtDB export is a development asset")
        return builder._campaign_parents()
    finally:
        sys.path.pop(0)


class MappingCorrectnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_every_listed_residue_matches_the_parent_sequence(self):
        """The whole point, checked against the source rather than the file."""

        parents = _parents()
        checked = 0
        for accession, entry in self.payload["parents"].items():
            sequence = parents[accession]["sequence"]
            for position, value in entry["positions"].items():
                index = int(position)
                self.assertLessEqual(index, len(sequence), accession)
                self.assertEqual(
                    sequence[index - 1], value["residue"],
                    f"{accession} position {index} disagrees with the parent",
                )
                checked += 1
        self.assertGreater(checked, 1000, "too few positions to be meaningful")

    def test_the_offset_rule_reproduces_every_listed_position(self):
        """The rule is the artifact; the listed positions must follow from it."""

        for accession, entry in self.payload["parents"].items():
            offset = entry["uniprot_minus_author_offset"]
            for position, value in entry["positions"].items():
                self.assertEqual(
                    int(position), value["author_number"] + offset, accession
                )

    def test_one_chain_per_parent(self):
        for accession, entry in self.payload["parents"].items():
            chains = {value["chain"] for value in entry["positions"].values()}
            self.assertLessEqual(len(chains), 1, accession)
            if chains:
                self.assertEqual(chains, {entry["chain"]}, accession)

    def test_every_mapping_clears_the_identity_threshold(self):
        threshold = self.payload["thresholds"]["minimum_identity"]
        for accession, entry in self.payload["parents"].items():
            self.assertGreaterEqual(
                entry["chain_identity_to_parent"], threshold, accession
            )


class AmbiguityTests(unittest.TestCase):
    """A repeat protein matches several offsets equally well."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_polyubiquitin_is_unmapped_rather_than_guessed(self):
        unmapped = self.payload["unmapped"]
        if "P0CG48" not in unmapped:
            raise unittest.SkipTest("polyubiquitin is not in this corpus")
        self.assertIn("repeat protein", unmapped["P0CG48"])
        self.assertNotIn("P0CG48", self.payload["parents"])

    def test_every_unmapped_parent_states_why(self):
        for accession, reason in self.payload["unmapped"].items():
            self.assertTrue(reason.strip(), accession)

    def test_the_ambiguity_margin_is_recorded(self):
        self.assertIn("offsets equally", self.payload["method"])


class CoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.coverage = _load()["coverage"]

    def test_the_held_parents_are_mostly_mapped(self):
        """Below this the structure comparators would not be worth running."""

        self.assertGreaterEqual(self.coverage["parents_held_mapped"], 20)

    def test_most_variant_positions_are_covered(self):
        self.assertGreater(self.coverage["fraction_covered"], 0.85)

    def test_coverage_is_reported_as_a_fraction_of_what_was_wanted(self):
        self.assertLessEqual(
            self.coverage["variant_positions_covered"],
            self.coverage["variant_positions_wanted"],
        )


class ScriptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not SCRIPT.is_file():
            raise unittest.SkipTest("the mapping script is not present")
        cls.text = SCRIPT.read_text(encoding="utf-8")

    def test_it_adds_no_dependency(self):
        tree = ast.parse(self.text)
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots.add(node.module.split(".")[0])
        # Sibling scripts in this repository are not dependencies.
        siblings = {path.stem for path in (ROOT / "scripts").glob("*.py")}
        self.assertEqual(
            roots - set(sys.stdlib_module_names) - {"protein_audit"} - siblings,
            set(),
        )

    def test_residues_with_insertion_codes_are_excluded(self):
        """They cannot be addressed by a constant offset."""

        self.assertIn('residue.get("insertion")', self.text)

    def test_it_says_why_a_wrong_mapping_is_dangerous(self):
        self.assertIn("does not raise", self.text)


if __name__ == "__main__":
    unittest.main()
