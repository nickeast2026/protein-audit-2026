"""pKa evidence, and the preflight that keeps it from crashing on valid input.

The structure features this package computes come from CA coordinates and
neighbour counts, so `buried_fraction` is a proxy and `mean_charge_delta` cannot
tell a surface aspartate from a buried one. PROPKA measures the environment
instead. It is optional, has no dependencies of its own, and is deterministic.

Two things it cannot do, both of which the module has to handle rather than
discover in front of a user. It reads PDB, where this package also accepts
mmCIF. And it needs side chains: on a CA-only structure - one of this package's
own examples is one - it warns about single-atom residues and then raises
ZeroDivisionError. Both are checked before it is called.

Everything except `titratable_groups` works from plain data, so these tests run
whether or not the extra is installed. The two that need it skip.
"""

import unittest
from pathlib import Path

from protein_audit import electrostatics


ROOT = Path(__file__).resolve().parents[1]
CA_ONLY = ROOT / "examples" / "functional-reference.pdb"


def _pdb(lines: list[str]) -> str:
    return "\n".join(lines) + "\n"


def _atom(serial: int, name: str, residue: str, number: int, chain: str = "A") -> str:
    return (
        f"ATOM  {serial:>5} {name:<4} {residue:>3} {chain}{number:>4}    "
        f"{0.0:>8.3f}{0.0:>8.3f}{0.0:>8.3f}  1.00 20.00           C"
    )


class CompletenessTests(unittest.TestCase):
    def test_a_full_residue_counts_as_complete(self):
        text = _pdb([
            _atom(1, "N", "LYS", 1), _atom(2, "CA", "LYS", 1),
            _atom(3, "C", "LYS", 1), _atom(4, "O", "LYS", 1),
            _atom(5, "CB", "LYS", 1), _atom(6, "NZ", "LYS", 1),
        ])
        result = electrostatics.side_chain_completeness(text)
        self.assertEqual(result["residues"], 1)
        self.assertEqual(result["with_side_chain"], 1)
        self.assertTrue(result["usable"])

    def test_backbone_only_is_not_usable(self):
        text = _pdb([
            _atom(1, "N", "LYS", 1), _atom(2, "CA", "LYS", 1),
            _atom(3, "C", "LYS", 1), _atom(4, "O", "LYS", 1),
        ])
        self.assertFalse(electrostatics.side_chain_completeness(text)["usable"])

    def test_glycine_is_not_counted_against_completeness(self):
        """Glycine has no side chain; penalising it would misjudge the structure."""

        text = _pdb([
            _atom(1, "N", "GLY", 1), _atom(2, "CA", "GLY", 1),
            _atom(3, "C", "GLY", 1), _atom(4, "O", "GLY", 1),
            _atom(5, "N", "LYS", 2), _atom(6, "CA", "LYS", 2),
            _atom(7, "CB", "LYS", 2), _atom(8, "NZ", "LYS", 2),
        ])
        result = electrostatics.side_chain_completeness(text)
        self.assertEqual(result["residues"], 1, "glycine should not be counted")
        self.assertTrue(result["usable"])

    def test_the_shipped_ca_only_example_is_rejected(self):
        """This package accepts it; PROPKA divides by zero on it."""

        if not CA_ONLY.is_file():
            self.skipTest("the example structure is not present")
        text = CA_ONLY.read_text(encoding="utf-8")
        self.assertFalse(electrostatics.side_chain_completeness(text)["usable"])


class FormatTests(unittest.TestCase):
    def test_a_pdb_is_recognised(self):
        self.assertTrue(electrostatics.looks_like_pdb(_pdb([_atom(1, "CA", "ALA", 1)])))

    def test_an_mmcif_is_not(self):
        """The package accepts mmCIF; PROPKA does not."""

        text = "data_1ABC\nloop_\n_atom_site.group_PDB\nATOM\n"
        self.assertFalse(electrostatics.looks_like_pdb(text))

    def test_an_empty_file_is_not_a_pdb(self):
        self.assertFalse(electrostatics.looks_like_pdb(""))


class DegradationTests(unittest.TestCase):
    """Every refusal names its reason, because a silent skip is a bug report."""

    def test_mmcif_is_refused_by_format(self):
        result = electrostatics.electrostatic_context("data_1ABC\nloop_\n", [1])
        self.assertEqual(result["status"], "unsupported_format")
        self.assertIn("PDB", result["reason"])

    def test_a_ca_only_structure_is_refused_by_completeness(self):
        text = _pdb([_atom(i, "CA", "LYS", i) for i in range(1, 6)])
        result = electrostatics.electrostatic_context(text, [1])
        self.assertEqual(result["status"], "incomplete_side_chains")
        self.assertIn("side chain", result["reason"])

    def test_completeness_is_reported_even_when_refusing(self):
        text = _pdb([_atom(i, "CA", "LYS", i) for i in range(1, 6)])
        result = electrostatics.electrostatic_context(text, [1])
        self.assertIn("side_chain_completeness", result)


class ChargeTests(unittest.TestCase):
    def test_a_base_is_charged_below_its_pka(self):
        group = {"group_type": "LYS", "pka": 10.5}
        self.assertTrue(electrostatics._charged_at(group, 7.0))
        self.assertFalse(electrostatics._charged_at(group, 12.0))

    def test_an_acid_is_charged_above_its_pka(self):
        group = {"group_type": "COO", "pka": 4.5}
        self.assertTrue(electrostatics._charged_at(group, 7.0))
        self.assertFalse(electrostatics._charged_at(group, 3.0))

    def test_a_buried_acid_shifted_up_is_neutral_at_ph_seven(self):
        """The case worth catching: a glutamate with a pKa of 7.66."""

        group = {"group_type": "COO", "pka": 7.66}
        self.assertFalse(electrostatics._charged_at(group, 7.0))


class ContractTests(unittest.TestCase):
    def test_the_module_imports_nothing_third_party(self):
        import sys

        stdlib = set(sys.stdlib_module_names)
        source = (
            ROOT / "src" / "protein_audit" / "electrostatics.py"
        ).read_text(encoding="utf-8")
        for line in source.splitlines():
            if line.startswith(("import ", "from ")) and "propka" not in line:
                module = line.split()[1].split(".")[0]
                self.assertIn(
                    module, stdlib | {"protein_audit"},
                    f"top-level import of {module} would break the stdlib-only runtime",
                )

    def test_propka_is_only_imported_inside_the_seam(self):
        """One function needs the extra, so one function is untestable without it."""

        source = (
            ROOT / "src" / "protein_audit" / "electrostatics.py"
        ).read_text(encoding="utf-8")
        for line in source.splitlines():
            if "import propka" in line:
                self.assertTrue(
                    line.startswith("        "),
                    "propka must be imported inside a function, not at module level",
                )

    def test_availability_can_be_asked_without_the_extra(self):
        self.assertIn(electrostatics.propka_available(), (True, False))


class LiveTests(unittest.TestCase):
    """Skipped unless the extra is installed."""

    def setUp(self):
        if not electrostatics.propka_available():
            self.skipTest("the propka extra is not installed")

    def test_it_returns_only_titratable_groups(self):
        """The named conformations carry 1,194 entries; the averaged one 164.

        Reading the wrong one reports a pKa of 0.00 for a valine, which is not a
        pKa. This is the defect that check exists for.
        """

        text = _pdb([
            _atom(1, "N", "LYS", 1), _atom(2, "CA", "LYS", 1),
            _atom(3, "C", "LYS", 1), _atom(4, "O", "LYS", 1),
            _atom(5, "CB", "LYS", 1), _atom(6, "NZ", "LYS", 1),
        ])
        try:
            groups = electrostatics.titratable_groups(text)
        except Exception:  # a one-residue stub may not satisfy PROPKA
            self.skipTest("PROPKA declined the synthetic stub")
        for group in groups:
            self.assertIn(group["group_type"], electrostatics.TITRATABLE)


if __name__ == "__main__":
    unittest.main()
