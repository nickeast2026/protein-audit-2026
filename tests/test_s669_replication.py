"""The second corpus, and the half of it that did not replicate.

A replication is only worth having if both outcomes are held. DDGun's lead over
this package reproduced on S669 and is pinned here; this package clearing chance
did not reproduce, and that is pinned too, along with the reason it is a failure
to confirm rather than a refutation - the S669 interval contains the FireProtDB
estimate.

The guards that make the comparison readable are also pinned: the null lands on
chance, every variant's wild type matched the structure, the sign was checked
against a method whose own sign was verified, and the leakage exclusion runs
against this package rather than against the comparator.
"""

import ast
import json
import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "validation" / "s669-replication-0.28"
RESULT = RECORD / "s669-replication.json"
SCORES = RECORD / "s669-scores.json"
DOCUMENT = RECORD / "S669_REPLICATION.md"
SOURCE = RECORD / "source" / "s669_clean_dir.csv"
FIREPROTDB = (
    ROOT / "validation" / "campaign-retrospective-0.27" / "campaign-retrospective.json"
)


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest("the S669 replication payload is not present")
    return json.loads(RESULT.read_text(encoding="utf-8"))


def _scores():
    if not SCORES.is_file():
        raise unittest.SkipTest("the S669 score table is not present")
    return json.loads(SCORES.read_text(encoding="utf-8"))


class ReplicatedTests(unittest.TestCase):
    """DDGun beating this package reproduced on a second corpus."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_ddgun_leads_on_every_scope(self):
        for name, scope in self.payload["scopes"].items():
            if not scope.get("campaigns"):
                continue
            for metric, decision in scope["ddgun_versus_package"].items():
                self.assertGreater(
                    decision["mean"], 0.0, f"{name}/{metric} favours this package"
                )

    def test_the_lead_clears_zero_on_the_clean_scope(self):
        decision = self.payload["scopes"]["clean"]["ddgun_versus_package"][
            "auc_over_chance"
        ]
        self.assertTrue(decision["distinguishable_from_zero"])
        self.assertGreater(decision["interval_95"][0], 0.0)

    def test_ddgun_clears_chance_where_this_package_does_not(self):
        arms = self.payload["scopes"]["clean"]["arms"]
        self.assertTrue(
            arms["ddgun_seq"]["enrichment_over_chance_by_structure"][
                "distinguishable_from_zero"
            ]
        )
        self.assertFalse(
            arms["mutation_stability"]["enrichment_over_chance_by_structure"][
                "distinguishable_from_zero"
            ]
        )


class DidNotReplicateTests(unittest.TestCase):
    """The uncomfortable half, and why it is not a refutation."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_this_package_does_not_clear_chance_on_s669(self):
        clustered = self.payload["scopes"]["clean"]["arms"]["mutation_stability"][
            "enrichment_over_chance_by_structure"
        ]
        self.assertFalse(clustered["distinguishable_from_zero"])
        self.assertLess(clustered["interval_95"][0], 0.0)

    def test_the_interval_contains_the_fireprotdb_estimate(self):
        """Underpowered, not contradicted - the distinction the record makes."""

        if not FIREPROTDB.is_file():
            raise unittest.SkipTest("the FireProtDB payload is not present")
        fireprotdb = json.loads(FIREPROTDB.read_text(encoding="utf-8"))
        estimate = fireprotdb["endpoints"]["delta_delta_g"]["held_min10"]["arms"][
            "mutation_stability"
        ]["enrichment_over_chance_by_parent"]["mean"]
        low, high = self.payload["scopes"]["clean"]["arms"]["mutation_stability"][
            "enrichment_over_chance_by_structure"
        ]["interval_95"]
        self.assertLessEqual(low, estimate)
        self.assertGreaterEqual(high, estimate)

    def test_the_record_calls_it_a_failure_to_confirm(self):
        if not DOCUMENT.is_file():
            raise unittest.SkipTest("the record is not present")
        text = DOCUMENT.read_text(encoding="utf-8")
        self.assertIn("failure to confirm, not a refutation", text)
        self.assertIn("Report both halves", text)


class GuardTests(unittest.TestCase):
    """What licenses reading any of it."""

    def test_the_null_lands_on_chance(self):
        for name, scope in _load()["scopes"].items():
            if not scope.get("campaigns"):
                continue
            null = scope["arms"]["random_baseline"][
                "enrichment_over_chance_by_structure"
            ]
            self.assertLess(abs(null["mean"]), 0.01, name)
            self.assertFalse(null["distinguishable_from_zero"], name)

    def test_every_variant_passed_the_wild_type_check(self):
        self.assertEqual(_scores()["skipped"], {})

    def test_the_sign_was_checked_against_a_verified_method(self):
        check = _scores()["sign_check"]
        self.assertTrue(check["agrees"])
        self.assertGreater(check["spearman_ddgun_against_measured"], 0.0)

    def test_the_leakage_exclusion_runs_against_this_package(self):
        leakage = _scores()["leakage"]
        self.assertGreater(leakage["variants"]["trained"], 0)
        self.assertIn("DDGun is untrained", leakage["note"])

    def test_the_clean_scope_excludes_the_trained_proteins(self):
        payload = _load()
        clean = payload["scopes"]["clean"]
        every = payload["scopes"]["all"]
        self.assertTrue(clean["leakage_safe_for_this_package"])
        self.assertFalse(every["leakage_safe_for_this_package"])
        self.assertLess(clean["variants"], every["variants"])


class MethodTests(unittest.TestCase):
    def test_the_statistics_are_imported_not_reimplemented(self):
        script = ROOT / "scripts" / "replicate_s669_0_28.py"
        if not script.is_file():
            raise unittest.SkipTest("the replication script is not present")
        tree = ast.parse(script.read_text(encoding="utf-8"))
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            and node.module == "campaign_retrospective_0_27"
            for alias in node.names
        }
        for name in ("_auc", "_expected_positives_at_k", "_cluster_core"):
            self.assertIn(name, imported)

    def test_the_source_dataset_is_committed_with_its_citation(self):
        if not SOURCE.is_file():
            raise unittest.SkipTest("the S669 source is not present")
        source = _scores()["source"]
        self.assertIn("10.1093/bib/bbab555", source["citation"])
        self.assertEqual(source["rows"], 669)

    def test_the_campaign_unit_difference_is_declared(self):
        differences = _load()["differences_from_the_fireprotdb_benchmark"]
        self.assertIn("not one (parent, publication)", differences["campaign_unit"])


if __name__ == "__main__":
    unittest.main()
