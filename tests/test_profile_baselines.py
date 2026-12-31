"""The profile-baseline record, pinned to its payload.

The campaign record's table drifted once, in the one row a five-arm guard did not
cover, so this pins every row of this record's tables from the start rather than
after a correction.

It also holds the two things that make the record readable at all: the primary
comparison was declared before the run and spans zero, and the reference arms
reproduce the campaign benchmark exactly. A record that quietly compared against
a different campaign set would still produce plausible numbers.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RECORD_DIR = ROOT / "validation" / "profile-baselines-0.29"
PAYLOAD = RECORD_DIR / "profile-baselines.json"
RECORD = RECORD_DIR / "PROFILE_BASELINES.md"

MINUS = "−"


def _load():
    if not PAYLOAD.is_file():
        raise unittest.SkipTest("the profile-baseline payload is not present")
    return json.loads(PAYLOAD.read_text(encoding="utf-8"))


def _signed(value):
    return f"{value:+.3f}".replace("-", MINUS)


def _interval(block):
    low, high = block["interval_95"]
    return f"[{_signed(low)}, {_signed(high)}]"


class PrimaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_primary_was_declared_and_is_one_comparison(self):
        primary = self.payload["primary_comparison"]
        self.assertEqual(primary["arm"], "profile_consensus")
        self.assertEqual(primary["against"], "mutation_stability")
        self.assertEqual(primary["metric"], "enrichment_over_chance")
        self.assertEqual(primary["endpoint"], "delta_delta_g")
        self.assertEqual(primary["scope"], "held_min10")
        self.assertEqual(primary["clustering"], "parent")

    def test_the_primary_spans_zero_and_the_record_says_so(self):
        """The headline claim is a negative one; it must not drift positive."""
        primary = self.payload["primary_comparison"]["result"]
        self.assertFalse(primary["distinguishable_from_zero"])
        self.assertLess(primary["interval_95"][0], 0.0)
        self.assertGreater(primary["interval_95"][1], 0.0)
        if RECORD.is_file():
            text = RECORD.read_text(encoding="utf-8")
            self.assertIn("It spans zero.", text)
            self.assertIn(
                f"**{_signed(primary['mean'])} {_interval(primary)}**", text
            )

    def test_the_primary_matches_the_scope_it_names(self):
        primary = self.payload["primary_comparison"]
        stated = self.payload["endpoints"][primary["endpoint"]][primary["scope"]]
        contrast = stated["contrasts"][
            f"{primary['arm']}_minus_{primary['against']}"
        ][primary["metric"]]
        self.assertEqual(contrast, primary["result"])


class ReproductionTests(unittest.TestCase):
    """The reference arms must land on the campaign benchmark, not near it."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_reference_arms_reproduce_the_campaign_benchmark(self):
        agreement = self.payload["reproduces_the_campaign_benchmark"]
        if agreement.get("reproduces") is None:
            raise unittest.SkipTest("the campaign payload was absent at run time")
        self.assertTrue(agreement["reproduces"])
        self.assertEqual(agreement["worst_absolute_difference"], 0.0)
        self.assertGreaterEqual(agreement["statistics_compared"], 48)

    def test_the_campaign_populations_are_identical(self):
        campaign = ROOT / "validation" / "campaign-retrospective-0.27" / \
            "campaign-retrospective.json"
        if not campaign.is_file():
            raise unittest.SkipTest("the campaign payload is not present")
        published = json.loads(campaign.read_text(encoding="utf-8"))["endpoints"]
        for endpoint, scopes in self.payload["endpoints"].items():
            for name, scope in scopes.items():
                if not scope.get("arms"):
                    continue
                reference = published[endpoint][name]
                self.assertEqual(scope["campaigns"], reference["campaigns"])
                self.assertEqual(scope["parents"], reference["parents"])
                self.assertEqual(scope["variants"], reference["variants"])

    def test_no_campaign_was_dropped_for_an_incomplete_arm(self):
        for scopes in self.payload["endpoints"].values():
            for scope in scopes.values():
                self.assertEqual(scope.get("dropped_for_incomplete_arms", 0), 0)


class CoverageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_every_ddgun_variant_was_scored(self):
        self.assertEqual(self.payload["variants_scored"], 3758)

    def test_nothing_was_abstained_on(self):
        """Four ways a profile lookup can fail; all four counted, all four zero."""
        abstentions = self.payload["abstentions"]
        self.assertEqual(
            set(abstentions),
            {"no_profile", "no_column", "no_mass", "wild_type_mismatch"},
        )
        self.assertEqual(sum(abstentions.values()), 0)

    def test_the_pseudocount_does_not_decide_the_answer(self):
        sensitivity = self.payload["profiles"]["pseudocount_sensitivity"]["results"]
        self.assertGreaterEqual(len(sensitivity), 3)
        for value in sensitivity.values():
            self.assertFalse(value["distinguishable_from_zero"])


class ControlTests(unittest.TestCase):
    """Site entropy is the negative control and has to behave like one."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_site_entropy_is_at_chance_on_the_primary_scope(self):
        arm = self.payload["endpoints"]["delta_delta_g"]["held_min10"]["arms"][
            "profile_site_entropy"
        ]
        self.assertFalse(
            arm["enrichment_over_chance_by_parent"]["distinguishable_from_zero"]
        )
        self.assertLess(abs(arm["auc"] - 0.5), 0.05)

    def test_site_entropy_loses_to_ddgun_on_the_primary_scope(self):
        contrast = self.payload["endpoints"]["delta_delta_g"]["held_min10"][
            "contrasts"
        ]["profile_site_entropy_minus_ddgun"]["auc_over_chance"]
        self.assertTrue(contrast["distinguishable_from_zero"])
        self.assertLess(contrast["interval_95"][1], 0.0)


class MultiplicityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def _contrasts(self):
        return [
            value
            for scopes in self.payload["endpoints"].values()
            for scope in scopes.values()
            if scope.get("contrasts")
            for contrast in scope["contrasts"].values()
            for value in contrast.values()
        ]

    def test_the_record_declares_the_count_it_computed(self):
        contrasts = self._contrasts()
        clearing = [c for c in contrasts if c["distinguishable_from_zero"]]
        if not RECORD.is_file():
            raise unittest.SkipTest("the record is not present")
        text = RECORD.read_text(encoding="utf-8")
        self.assertIn(
            f"**{len(contrasts)} contrasts were computed and all "
            f"{len(contrasts)} are in the payload. {len(clearing)} clear zero.**",
            text,
        )


class RecordTableTests(unittest.TestCase):
    """Every row of both tables, rebuilt from the payload."""

    @classmethod
    def setUpClass(cls):
        cls.payload = _load()
        if not RECORD.is_file():
            raise unittest.SkipTest("the record is not present")
        cls.text = RECORD.read_text(encoding="utf-8")

    def _row(self, scope, arm, label, bold):
        values = scope["arms"][arm]
        enrich = values["enrichment_over_chance_by_parent"]
        mark = "**" if bold else ""
        return (
            f"| {label} | {mark}{values['auc']:.3f}{mark} | "
            f"{mark}{_signed(enrich['mean'])} {_interval(enrich)}{mark} |"
        )

    def test_the_headline_table_matches_the_payload(self):
        scope = self.payload["endpoints"]["delta_delta_g"]["held_min10"]
        for arm, label, bold in (
            ("ddgun", "**DDGun (published, untrained)**", True),
            ("profile_consensus", "`profile_consensus` (1994 heuristic)", False),
            ("mutation_stability",
             "`mutation_stability` (this package, trained)", False),
            ("profile_wt_rarity", "`profile_wt_rarity`", False),
            ("profile_site_entropy", "`profile_site_entropy`", False),
        ):
            self.assertIn(
                self._row(scope, arm, label, bold), self.text, f"{arm} row is stale"
            )

    def test_the_delta_tm_table_matches_the_payload(self):
        scope = self.payload["endpoints"]["delta_tm"]["held_min10"]
        for arm, label in (
            ("profile_consensus", "`profile_consensus`"),
            ("ddgun", "DDGun"),
            ("mutation_stability", "`mutation_stability` (ΔTm head)"),
        ):
            self.assertIn(
                self._row(scope, arm, label, False), self.text, f"{arm} row is stale"
            )

    def test_the_scope_line_matches_the_payload(self):
        scope = self.payload["endpoints"]["delta_delta_g"]["held_min10"]
        self.assertIn(
            f"{scope['campaigns']} campaigns · {scope['parents']} parents ·\n"
            f"{scope['variants']:,} variants, base rate "
            f"{scope['base_rate']:.3f}",
            self.text,
        )


if __name__ == "__main__":
    unittest.main()
