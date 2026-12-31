"""Guards on the modern-comparator panel.

The panel exists to answer a reviewer objection, so the things worth pinning are
the ones that would make it answer the objection dishonestly: a comparator whose
leakage was assumed rather than checked, a sign chosen to taste, a contrast that
drifts into a superiority claim the interval does not support, and a panel that
quietly stops recording the comparators it failed to run.
"""

import json
import subprocess
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "validation" / "modern-comparators-0.30"
ANALYSIS = RECORD / "modern-comparators.json"
PROVENANCE = RECORD / "comparator-provenance.json"
SCORES = RECORD / "modern-comparator-scores.json"

PRIORITY = {"ThermoMPNN", "RaSP", "ACDC-NN", "PROSTATA"}


def _load(path: Path):
    if not path.is_file():
        raise unittest.SkipTest(f"{path.name} is not present")
    return json.loads(path.read_text(encoding="utf-8"))


class ProvenanceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load(PROVENANCE)
        cls.by_name = {c["name"]: c for c in cls.payload["comparators"]}

    def test_every_priority_comparator_is_accounted_for(self):
        """A comparator that could not be run must still be recorded."""
        missing = PRIORITY - set(self.by_name)
        self.assertEqual(missing, set(), f"not recorded at all: {sorted(missing)}")

    def test_the_ones_that_were_not_run_say_why(self):
        for name, entry in self.by_name.items():
            if entry["status"].startswith("attempted"):
                self.assertTrue(
                    entry.get("why_not_evaluated") or entry.get("why"),
                    f"{name} is marked attempted with no reason recorded",
                )

    def test_the_summary_does_not_overstate_the_panel(self):
        summary = self.payload["summary"]
        self.assertEqual(summary["priority_comparators_requested"], 4)
        self.assertLessEqual(summary["evaluated"], summary["priority_comparators_requested"])
        self.assertIn("does not close", summary["honest_reading"])


class LeakageTests(unittest.TestCase):
    """The leakage claim must rest on a computed overlap, not on a statement."""

    @classmethod
    def setUpClass(cls):
        cls.scores = _load(SCORES)

    def test_the_overlap_was_measured_at_three_levels(self):
        overlap = self.scores["prostata"]["training_overlap_with_s669"]
        for level in ("shared_variants", "shared_chains", "shared_pdb_entries"):
            self.assertIn(level, overlap)
        self.assertGreater(overlap["training_rows"], 1000)
        self.assertGreater(overlap["s669_variants"], 600)

    def test_the_clean_classification_requires_an_empty_overlap(self):
        overlap = self.scores["prostata"]["training_overlap_with_s669"]
        entry = next(c for c in _load(PROVENANCE)["comparators"]
                     if c["name"] == "PROSTATA")
        if entry.get("leakage_class") == "A":
            self.assertEqual(overlap["shared_variants"], 0)
            self.assertEqual(overlap["shared_chains"], 0)
            self.assertEqual(overlap["shared_pdb_entries"], 0)

    def test_the_homology_caveat_is_kept(self):
        overlap = self.scores["prostata"]["training_overlap_with_s669"]
        self.assertIn("homology", overlap["not_checked"])


class SignTests(unittest.TestCase):
    def test_the_direction_was_verified_against_measurement(self):
        check = _load(SCORES)["prostata"]["sign_check"]
        self.assertTrue(check["verified_not_assumed"])
        self.assertGreater(check["spearman_against_measured"], 0.0)

    def test_the_measured_values_agree_with_our_corpus(self):
        self.assertEqual(_load(SCORES)["prostata"]["measured_values_disagreeing"], 0)


class ReproductionTests(unittest.TestCase):
    def test_the_reference_arms_reproduce_the_published_replication(self):
        agreement = _load(ANALYSIS)["reproduces_the_s669_replication"]
        self.assertTrue(agreement["reproduces"])
        self.assertEqual(agreement["worst_absolute_difference"], 0.0)
        self.assertGreaterEqual(agreement["compared"], 10)

    def test_the_campaign_counts_match_the_published_replication(self):
        published = ROOT / "validation" / "s669-replication-0.28" / "s669-replication.json"
        if not published.is_file():
            raise unittest.SkipTest("the S669 replication is not present")
        theirs = json.loads(published.read_text(encoding="utf-8"))["scopes"]
        ours = _load(ANALYSIS)["scopes"]
        for scope in ("clean", "clean_and_held", "all"):
            self.assertEqual(ours[scope]["campaigns"], theirs[scope]["campaigns"])


class ClaimTests(unittest.TestCase):
    """What the panel is allowed to say."""

    @classmethod
    def setUpClass(cls):
        cls.clean = _load(ANALYSIS)["scopes"]["clean"]

    def test_the_modern_comparator_does_not_beat_ddgun(self):
        """If this ever clears zero the manuscript's claim must narrow."""
        contrast = self.clean["contrasts"]["prostata_minus_ddgun_seq"]
        for metric in ("auc_over_chance", "enrichment_over_chance"):
            self.assertFalse(
                contrast[metric]["distinguishable_from_zero"],
                f"PROSTATA now separates from DDGun on {metric}; the "
                "manuscript's campaign-regime claim needs narrowing",
            )

    def test_it_does_beat_our_head_on_auc_and_not_on_enrichment(self):
        contrast = self.clean["contrasts"]["prostata_minus_mutation_stability"]
        self.assertTrue(contrast["auc_over_chance"]["distinguishable_from_zero"])
        self.assertGreater(contrast["auc_over_chance"]["interval_95"][0], 0.0)
        self.assertFalse(
            contrast["enrichment_over_chance"]["distinguishable_from_zero"])

    def test_every_contrast_is_paired_on_a_complete_population(self):
        campaigns = self.clean["campaigns"]
        for name, block in self.clean["contrasts"].items():
            for metric, entry in block.items():
                self.assertEqual(
                    entry["campaigns_paired"], campaigns,
                    f"{name}/{metric} pairs {entry['campaigns_paired']} of "
                    f"{campaigns} campaigns",
                )

    def test_the_scope_limit_is_stated(self):
        text = _load(ANALYSIS)["what_this_cannot_answer"]
        self.assertIn("FireProtDB", text)
        self.assertIn("cannot settle", text.lower().replace("cannot settle", "cannot settle"))


class RecordTests(unittest.TestCase):
    def test_the_record_matches_its_payloads(self):
        if not (RECORD / "MODERN_COMPARATORS.md").is_file():
            raise unittest.SkipTest("the record is not present")
        result = subprocess.run(
            [sys.executable, "scripts/build_modern_comparator_record.py", "--check"],
            cwd=ROOT, capture_output=True, text=True,
            env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src"),
                 "PYTHONIOENCODING": "utf-8"},
        )
        self.assertEqual(result.returncode, 0,
                         result.stdout[-1500:] + result.stderr[-1500:])


if __name__ == "__main__":
    unittest.main()
