"""The unverified ESM-2 forward pass must say so where it is used, and be dischargeable.

The module's docstring said the forward pass had never been executed. A docstring
is not where a caller looks. This pins two things: that the statement travels in
every result, and that the procedure which would turn it into a verified claim
exists and works.

The checker's own comparison logic is exercised here with a stub scorer, because
an unverified checker is a poor instrument for discharging an unverified claim.
"""

import json
import sys
import unittest
from pathlib import Path

from protein_audit.esm2 import VERIFICATION


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import verify_esm2_port_0_25 as checker  # noqa: E402


ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "validation" / "esm2-port-0.25" / "esm2-650M-reference.json"


class VerificationStatementTests(unittest.TestCase):
    """The forward pass was unverified through 0.25.4 and is verified in 0.25.5.

    These tests were written to pin the honest statement that it had never been
    run. They now pin the honest statement that it has, together with the
    evidence: 38 of 38 assays reproduced, worst absolute difference 1.9e-05.
    """

    def test_the_module_states_the_forward_pass_has_been_executed(self):
        self.assertTrue(VERIFICATION["forward_pass_executed_by_the_authors"])

    def test_the_claim_carries_the_evidence_rather_than_only_the_verdict(self):
        self.assertEqual(VERIFICATION["assays_agreeing"], 38)
        self.assertEqual(VERIFICATION["assays_scored"], 38)
        self.assertLess(VERIFICATION["worst_absolute_difference"], 1e-4)
        self.assertLessEqual(
            VERIFICATION["worst_absolute_difference"], VERIFICATION["tolerance"]
        )

    def test_it_names_what_the_run_actually_confirmed(self):
        """The tokenizer alignment is the part no synthetic table could reach."""

        self.assertIn("tokenizer", VERIFICATION["confirms"])
        self.assertIn("window schedule", VERIFICATION["confirms"])

    def test_verification_did_not_become_adoption(self):
        """A correct port is not the same as a feature the ranking uses.

        The easiest mistake available after a clean verification is to let it
        read as an endorsement, so the block states what is still not claimed.
        """

        self.assertIn("Nothing on the ranking path", VERIFICATION["still_not_claimed"])
        self.assertIn("rather than adopted", VERIFICATION["still_not_claimed"])

    def test_both_the_reference_and_the_result_are_committed(self):
        self.assertTrue((ROOT / VERIFICATION["reference"]).is_file())
        self.assertTrue((ROOT / VERIFICATION["result"]).is_file())

    def test_the_statement_travels_in_the_payload_not_only_the_docstring(self):
        """Checked in the source, since building a payload needs the weights."""

        source = (ROOT / "src" / "protein_audit" / "esm2.py").read_text(encoding="utf-8")
        self.assertIn('"verification": dict(VERIFICATION)', source)
        self.assertIn("verification block", source)


class RecordedResultTests(unittest.TestCase):
    """The committed run must agree with what the module claims about it."""

    RESULT = ROOT / "validation" / "esm2-port-0.25" / "port-verification.json"

    @classmethod
    def setUpClass(cls):
        if not cls.RESULT.is_file():
            raise unittest.SkipTest("the verification result is not in this checkout")
        cls.result = json.loads(cls.RESULT.read_text(encoding="utf-8"))

    def test_the_run_verified_the_port(self):
        self.assertTrue(self.result["port_verified"])
        self.assertEqual(self.result["assays_agreeing"], self.result["assays_scored"])

    def test_the_module_quotes_the_run_faithfully(self):
        self.assertEqual(
            VERIFICATION["assays_scored"], self.result["assays_scored"]
        )
        self.assertAlmostEqual(
            VERIFICATION["worst_absolute_difference"],
            self.result["worst_absolute_difference"],
            places=12,
        )

    def test_the_port_reproduces_the_reference_mean(self):
        self.assertAlmostEqual(
            self.result["mean_port_spearman"],
            self.result["mean_reference_spearman"],
            places=5,
        )


class ReferenceFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not REFERENCE.is_file():
            raise unittest.SkipTest("the reference fixture is not in this checkout")
        cls.reference = json.loads(REFERENCE.read_text(encoding="utf-8"))

    def test_it_covers_the_assays_the_claim_is_made_over(self):
        self.assertEqual(self.reference["assays"], 38)
        self.assertEqual(len(self.reference["per_assay"]), 38)
        self.assertEqual(self.reference["variants"], 119212)

    def test_it_records_the_number_the_module_docstring_quotes(self):
        self.assertAlmostEqual(
            self.reference["mean_per_assay_spearman"], 0.446647, places=6
        )

    def test_it_says_where_it_came_from(self):
        self.assertIn("outside this", self.reference["provenance"])
        self.assertIn("never been run", self.reference["provenance"])

    def test_every_entry_carries_a_spearman_and_a_row_count(self):
        for assay, entry in self.reference["per_assay"].items():
            self.assertIsInstance(entry["spearman"], float, assay)
            self.assertGreater(entry["variants"], 0, assay)


class PreflightTests(unittest.TestCase):
    """An hour is a long time to wait to discover a directory was wrong.

    The preflight reports every blocker at once rather than surfacing them one
    run at a time, and it is the part of the verification path this environment
    can actually exercise.
    """

    def test_a_missing_directory_is_reported(self):
        problems = checker.preflight(Path("nowhere-at-all"))
        self.assertTrue(any("is not a directory" in p for p in problems))

    def test_each_missing_model_file_is_named_individually(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "config.json").write_text("{}", encoding="utf-8")
            problems = checker.preflight(root)
        self.assertTrue(any("vocab.txt" in p for p in problems))
        self.assertTrue(any("weights" in p for p in problems))
        self.assertFalse(any("config.json" in p for p in problems))

    def test_a_missing_extra_names_the_install_command(self):
        import importlib.util

        if importlib.util.find_spec("torch") is not None:
            self.skipTest("torch is installed, so this branch cannot run")
        problems = checker.preflight(Path("nowhere-at-all"))
        self.assertTrue(any("protein-audit[esm2]" in p for p in problems))

    def test_the_reference_and_held_rows_are_checked_too(self):
        """Both are reported up front, because the forward pass takes an hour.

        The reference is committed. The held predictions are not: they live under
        validation/major-upgrade-0.23, a 2.9 GB development tree that no release
        ships, so on a fresh checkout their absence is expected and preflight
        naming them is the behaviour under test rather than a failure.

        This test asserted they were both committed and passed only because a
        working tree that had generated them still held them. CI on a clean
        checkout is what found that.
        """

        problems = checker.preflight(Path("nowhere-at-all"))
        self.assertFalse(any("esm2-650M-reference.json" in p for p in problems))
        if checker.PREDICTIONS.is_file():
            self.assertFalse(any("test-predictions" in p for p in problems))
        else:
            self.assertTrue(any("test-predictions" in p for p in problems))


class CheckerTests(unittest.TestCase):
    """The comparison logic, run with a stub in place of 2.5 GB of weights."""

    PARENT = "MKTAYIAKQRQISFVKSHFSRQLEERLGLIEVQAPILSRVGDGTQDNLSGAEKAVQVKVKA"

    def _table(self, *, favour):
        """A distribution where mutating toward `favour` scores high."""

        from protein_audit.esm2 import RESIDUES

        table = {}
        for position in range(1, len(self.PARENT) + 1):
            row = [-5.0] * len(RESIDUES)
            row[RESIDUES.index(self.PARENT[position - 1])] = -2.0
            row[RESIDUES.index(favour)] = -0.5
            table[position] = row
        return table

    def _held(self, count=40):
        rows = []
        for index in range(count):
            position = index + 1
            wild = self.PARENT[position - 1]
            mutant = "W" if index % 2 else "A"
            if mutant == wild:
                mutant = "Y"
            rows.append((f"{wild}{position}{mutant}", float(index)))
        return {"stub_assay": rows}

    def _run(self, reference_spearman, tolerance=0.01):
        scorer = lambda parent: self._table(favour="W")  # noqa: E731
        expected = {"stub_assay": {"spearman": reference_spearman, "variants": 40}}
        return checker.compare(
            scorer, ["stub_assay"], {"stub_assay": self.PARENT},
            self._held(), expected, tolerance,
        )

    def test_a_matching_reference_is_reported_as_agreeing(self):
        first = self._run(0.0)
        self.assertEqual(len(first), 1)
        matched = self._run(first[0]["port_spearman"])
        self.assertTrue(matched[0]["agrees"])
        self.assertAlmostEqual(matched[0]["difference"], 0.0, places=10)

    def test_a_mismatching_reference_is_reported_as_disagreeing(self):
        results = self._run(0.0)
        offset = self._run(results[0]["port_spearman"] + 0.5)
        self.assertFalse(offset[0]["agrees"])

    def test_the_verdict_requires_every_assay_to_agree(self):
        results = self._run(0.0)
        agreeing = self._run(results[0]["port_spearman"])
        self.assertTrue(checker.summarise(agreeing, 0.01)["port_verified"])
        disagreeing = self._run(results[0]["port_spearman"] + 0.5)
        summary = checker.summarise(disagreeing, 0.01)
        self.assertFalse(summary["port_verified"])
        self.assertIn("tokenizer", summary["verdict"])

    def test_an_assay_with_no_parent_is_skipped_rather_than_failing(self):
        scorer = lambda parent: self._table(favour="W")  # noqa: E731
        results = checker.compare(
            scorer, ["absent_assay"], {}, self._held(),
            {"absent_assay": {"spearman": 0.4, "variants": 10}}, 0.01,
        )
        self.assertEqual(results, [])

    def test_the_reference_tolerance_is_tight_enough_to_catch_a_wrong_port(self):
        """0.01 would not absorb a tokenizer misalignment, which is the point."""

        reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
        self.assertLessEqual(reference["agreement_tolerance"], 0.02)


if __name__ == "__main__":
    unittest.main()
