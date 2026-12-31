"""The pre-registered blend decision, and the discipline that makes it worth having.

A pre-registration is only evidence if the rule was fixed before the result and
is applied mechanically afterwards. These tests hold both ends: the rule as
stated, and the decision the payload reached from it.

The temptation this guards against is specific and was live. The blend beats what
ships today, clearly on three of six contrasts. It is also worse than DDGun alone
on all six. The pre-registration ruled the first out as a basis for changing
anything, and a later reader with a deadline should find that ruling enforced
rather than argued.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RECORD = ROOT / "validation" / "blend-preregistration-0.28"
PLAN = RECORD / "PREREGISTRATION.md"
RESULT = RECORD / "blend-decision.json"
DOCUMENT = RECORD / "BLEND_DECISION.md"
ORDER_CLAUSE = ROOT / "src" / "protein_audit" / "campaign.py"


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest("the blend decision payload is not present")
    return json.loads(RESULT.read_text(encoding="utf-8"))


class RuleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_deciding_comparison_is_the_one_that_was_registered(self):
        deciding = self.payload["deciding_comparison"]
        self.assertEqual(deciding["scope"], "fireprotdb_held_min10")
        self.assertEqual(deciding["metric"], "enrichment_over_chance")
        self.assertEqual(deciding["contrast"], "blend_minus_ddgun")

    def test_the_rule_failed_and_the_ranking_is_unchanged(self):
        rule = self.payload["rule"]
        self.assertFalse(rule["ship_the_blend"])
        self.assertIn("do not change the ranking", self.payload["decision"])

    def test_the_decision_follows_mechanically_from_the_two_conditions(self):
        rule = self.payload["rule"]
        self.assertEqual(
            rule["ship_the_blend"],
            rule["one_primary_interval_clear_and_positive"]
            and rule["two_replication_positive_in_sign"],
        )

    def test_the_blend_is_behind_ddgun_on_every_scope(self):
        for scope, entry in self.payload["scopes"].items():
            if not entry.get("campaigns"):
                continue
            for metric, decision in entry["contrasts"]["blend_minus_ddgun"].items():
                self.assertLess(
                    decision["mean"], 0.0, f"{scope}/{metric} now favours the blend"
                )


class TemptationTests(unittest.TestCase):
    """The blend beats what ships. That was ruled out in advance."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_blend_does_beat_the_shipped_score_somewhere(self):
        clearing = [
            f"{scope}/{metric}"
            for scope, entry in cls_scopes(self.payload)
            for metric, decision in entry["contrasts"]["blend_minus_package"].items()
            if decision["distinguishable_from_zero"] and decision["mean"] > 0
        ]
        self.assertTrue(clearing, "the temptation this test describes is gone")

    def test_and_it_still_did_not_ship(self):
        self.assertFalse(self.payload["rule"]["ship_the_blend"])

    def test_the_preregistration_ruled_that_comparison_out_in_advance(self):
        if not PLAN.is_file():
            raise unittest.SkipTest("the pre-registration is not present")
        # Collapsed: these documents wrap, and a line break inside a phrase
        # is not a missing commitment.
        text = " ".join(PLAN.read_text(encoding="utf-8").split())
        self.assertIn("Beating the current head is not the question", text)
        self.assertIn("beating the better of the two available options", text)

    def test_the_multiplicity_was_declared_in_advance(self):
        text = " ".join(PLAN.read_text(encoding="utf-8").split())
        self.assertIn("Twelve comparisons will be computed", text)
        self.assertEqual(self.payload["comparisons_computed"], 12)


class UnaskedQuestionTests(unittest.TestCase):
    """Replacing rather than blending looks good and was not registered."""

    def test_the_record_declines_to_act_on_it(self):
        if not DOCUMENT.is_file():
            raise unittest.SkipTest("the record is not present")
        text = " ".join(DOCUMENT.read_text(encoding="utf-8").split())
        self.assertIn("was not pre-registered", text)
        self.assertIn("needs its own pre-registration", text)

    def test_the_record_names_the_product_constraint(self):
        text = " ".join(DOCUMENT.read_text(encoding="utf-8").split())
        self.assertIn("MSA profile", text)


class NothingShippedTests(unittest.TestCase):
    def test_the_ordering_still_sorts_on_the_package_score(self):
        """The change the blend would have made, confirmed absent."""

        if not ORDER_CLAUSE.is_file():
            raise unittest.SkipTest("campaign.py is not present")
        text = ORDER_CLAUSE.read_text(encoding="utf-8")
        self.assertIn("mutation_stabilizing_score IS NULL ASC", text)
        self.assertNotIn("ddgun", text.lower())


def cls_scopes(payload):
    return [
        (scope, entry) for scope, entry in payload["scopes"].items()
        if entry.get("campaigns")
    ]


if __name__ == "__main__":
    unittest.main()
