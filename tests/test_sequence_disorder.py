"""Disorder and charge patterning, implemented rather than depended on.

The obvious route to disorder was `metapredict`. It cannot be installed on
Windows at all: its sdist carries a test file whose name contains pipe
characters and there is no wheel, so pip fails while unpacking. `aggrescan3d`
fails to build, and DeepTMHMM is a cloud call. So the published algorithm is
implemented here instead, from primitives the package already has, following the
precedent set by the vendored Protein-Sol port.

That choice puts the burden on these tests. A dependency is wrong in public; a
reimplementation is wrong quietly, so the constants and the boundaries are
pinned against the papers they come from and the behaviour is checked on
sequences whose answer is known by construction.
"""

import unittest

from protein_audit import sequence_disorder as sd
from protein_audit.constants import KYTE_DOOLITTLE


# A charge-rich, hydrophobicity-poor repeat: disordered by construction.
DISORDERED = "MSEEQKSPEEKSPEEKSPEEKSPEEQKSPEEKSPEEKSEEQKSPEEKSPEEKSPEEQKSEEKSPEEKS"
# A hydrophobic, weakly charged stretch: ordered by construction.
ORDERED = "MAAVLLAVGGLLAVVGAALLAVGGVLAAVLGGALAVVAGLLAAVGGLLAVVAGA"


class ConstantTests(unittest.TestCase):
    """The published numbers, pinned so a typo cannot pass silently."""

    def test_the_foldindex_constants_match_the_paper(self):
        self.assertEqual(sd.FOLD_INDEX_HYDROPHOBICITY_WEIGHT, 2.785)
        self.assertEqual(sd.FOLD_INDEX_OFFSET, 1.151)

    def test_the_hydrophobicity_scaling_spans_the_kyte_doolittle_range(self):
        values = [KYTE_DOOLITTLE[r] for r in KYTE_DOOLITTLE]
        self.assertEqual(sd.KD_MINIMUM, min(values))
        self.assertEqual(sd.KD_RANGE, max(values) - min(values))

    def test_the_das_pappu_boundaries_match_the_paper(self):
        self.assertEqual(sd.WEAK_FCR, 0.25)
        self.assertEqual(sd.STRONG_FCR, 0.35)
        self.assertEqual(sd.POLYELECTROLYTE_NCPR, 0.35)


class ScalingTests(unittest.TestCase):
    def test_the_most_hydrophobic_residue_scales_to_one(self):
        self.assertAlmostEqual(sd.scaled_hydrophobicity("I"), 1.0, places=6)

    def test_the_most_hydrophilic_residue_scales_to_zero(self):
        self.assertAlmostEqual(sd.scaled_hydrophobicity("R"), 0.0, places=6)

    def test_an_empty_sequence_does_not_divide_by_zero(self):
        for call in (sd.scaled_hydrophobicity, sd.net_charge_per_residue,
                     sd.fraction_of_charged_residues, sd.fold_index):
            self.assertEqual(call(""), 0.0, call.__name__)


class ChargeTests(unittest.TestCase):
    def test_net_charge_counts_kr_positive_and_de_negative(self):
        self.assertAlmostEqual(sd.net_charge_per_residue("KKKK"), 1.0)
        self.assertAlmostEqual(sd.net_charge_per_residue("DDDD"), -1.0)
        self.assertAlmostEqual(sd.net_charge_per_residue("KKDD"), 0.0)

    def test_fraction_of_charged_counts_both_signs(self):
        self.assertAlmostEqual(sd.fraction_of_charged_residues("KKDD"), 1.0)
        self.assertAlmostEqual(sd.fraction_of_charged_residues("AAAA"), 0.0)
        self.assertAlmostEqual(sd.fraction_of_charged_residues("KADA"), 0.5)

    def test_histidine_is_not_counted_as_charged(self):
        """Das-Pappu uses K/R and D/E; histidine is largely neutral at pH 7."""

        self.assertEqual(sd.fraction_of_charged_residues("HHHH"), 0.0)


class FoldIndexTests(unittest.TestCase):
    def test_a_hydrophobic_stretch_is_predicted_ordered(self):
        self.assertGreater(sd.fold_index(ORDERED), 0.0)

    def test_a_charged_repeat_is_predicted_disordered(self):
        self.assertLess(sd.fold_index(DISORDERED), 0.0)

    def test_it_computes_the_published_formula_from_its_own_parts(self):
        """2.785<H> - |<R>| - 1.151, checked against the components.

        A sign-symmetry test cannot be written with real residues: no pair has
        equal Kyte-Doolittle hydrophobicity and opposite charge - lysine is -3.9
        and aspartate -3.5 - so KKKK and DDDD legitimately differ. Verifying the
        formula against its own terms pins the same property without that trap.
        """

        for sequence in (ORDERED, DISORDERED, "MKTAYIAKQRQ", "KDKDKDKDKD"):
            expected = (
                sd.FOLD_INDEX_HYDROPHOBICITY_WEIGHT
                * sd.scaled_hydrophobicity(sequence)
                - abs(sd.net_charge_per_residue(sequence))
                - sd.FOLD_INDEX_OFFSET
            )
            self.assertAlmostEqual(sd.fold_index(sequence), expected, places=9, msg=sequence)

    def test_more_net_charge_lowers_the_index_at_equal_hydrophobicity(self):
        """Built from one residue type so hydrophobicity is held constant."""

        balanced = sd.fold_index("K" * 5 + "D" * 5)
        polarised = sd.fold_index("K" * 10)
        self.assertLess(polarised, balanced)

    def test_a_window_shorter_than_the_sequence_gives_a_profile(self):
        profile = sd.fold_index_profile(ORDERED + DISORDERED, window=20)
        self.assertGreater(len(profile), 1)
        self.assertLess(min(profile), max(profile), "a profile that never varies is not one")

    def test_a_sequence_shorter_than_the_window_gives_one_value(self):
        self.assertEqual(len(sd.fold_index_profile("MKTAYIA", window=51)), 1)

    def test_a_non_positive_window_is_refused(self):
        with self.assertRaises(ValueError):
            sd.fold_index_profile(ORDERED, window=0)


class RegionTests(unittest.TestCase):
    def test_an_uncharged_sequence_is_region_one(self):
        self.assertEqual(sd.das_pappu_region("AAAAAAAAAA")["region"], 1)

    def test_a_balanced_highly_charged_sequence_is_region_three(self):
        self.assertEqual(sd.das_pappu_region("KDKDKDKDKD")["region"], 3)

    def test_a_positive_polyelectrolyte_is_region_four(self):
        self.assertEqual(sd.das_pappu_region("KKKKKKKKKK")["region"], 4)

    def test_a_negative_polyelectrolyte_is_region_five(self):
        self.assertEqual(sd.das_pappu_region("DDDDDDDDDD")["region"], 5)

    def test_every_region_is_described_in_words(self):
        for sequence in ("AAAA", "KDKDKDKDKD", "KKKKKKKKKK", "DDDDDDDDDD"):
            self.assertTrue(sd.das_pappu_region(sequence)["description"])


class EvidenceTests(unittest.TestCase):
    def test_it_reports_a_profile_summary_not_just_one_number(self):
        """A whole-sequence value averages a disordered tail into a domain."""

        evidence = sd.disorder_evidence(ORDERED + DISORDERED, window=20)
        self.assertEqual(evidence["status"], "assessed")
        self.assertGreater(evidence["windows_scored"], 1)
        self.assertGreater(evidence["disordered_window_fraction"], 0.0)
        self.assertLess(evidence["disordered_window_fraction"], 1.0)

    def test_an_empty_sequence_is_out_of_domain(self):
        self.assertEqual(sd.disorder_evidence("")["status"], "out_of_domain")

    def test_it_states_that_it_is_not_a_probability(self):
        evidence = sd.disorder_evidence(ORDERED)
        self.assertIn("not a probability", evidence["claim_limit"])
        self.assertIn("not shown to improve", evidence["claim_limit"])


class IntegrationTests(unittest.TestCase):
    def test_it_appears_as_a_metric_with_its_citations(self):
        from protein_audit.constants import CITATIONS
        from protein_audit.metrics import calculate_metrics

        metrics = {m.metric_id: m for m in calculate_metrics(ORDERED)}
        self.assertIn("intrinsic_disorder", metrics)
        metric = metrics["intrinsic_disorder"]
        self.assertTrue(metric.citation_keys)
        for key in metric.citation_keys:
            self.assertIn(key, CITATIONS, f"{key} has no citation record")

    def test_an_ambiguous_sequence_yields_no_value_rather_than_a_wrong_one(self):
        from protein_audit.metrics import calculate_metrics

        metrics = {m.metric_id: m for m in calculate_metrics("MKTAYXIAKQR")}
        self.assertIsNone(metrics["intrinsic_disorder"].value)

    def test_the_module_adds_no_dependency(self):
        """Parsed rather than pattern-matched.

        A prefix match on "from " also matches prose: the module docstring
        contains a line beginning "from a citable source", which this test
        first read as an import of a package called `a`.
        """

        import ast
        import sys
        from pathlib import Path

        stdlib = set(sys.stdlib_module_names)
        source = (
            Path(__file__).resolve().parents[1]
            / "src" / "protein_audit" / "sequence_disorder.py"
        ).read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [] if node.level else [(node.module or "").split(".")[0]]
            else:
                continue
            for name in names:
                self.assertIn(name, stdlib, name)


if __name__ == "__main__":
    unittest.main()
