"""The model inventory's campaign figures, rebuilt from the payloads.

The README has been protected this way since 0.26 and the campaign record since
0.28, after a reseeding moved four interval bounds under prose that kept the old
ones. The model inventory carries the same figures and had no such guard, which
is the last place in this project where a number can drift silently.

Four documents quote the campaign results. Three are now derived; the changelog
is the fourth and is deliberately not, because a released entry is a historical
record and must not be rewritten when a rerun moves a number.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INVENTORY = ROOT / "validation" / "MODEL_INVENTORY.md"
CAMPAIGN = (
    ROOT / "validation" / "campaign-retrospective-0.27" / "campaign-retrospective.json"
)
S669 = ROOT / "validation" / "s669-replication-0.28" / "s669-replication.json"
MINUS = "−"


def _payload(path):
    if not path.is_file():
        raise unittest.SkipTest(f"{path.name} is not present")
    return json.loads(path.read_text(encoding="utf-8"))


class InventoryFigureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not INVENTORY.is_file():
            raise unittest.SkipTest("the model inventory is not present")
        # Collapsed, because these tables wrap and a line break inside an
        # interval is not a stale number.
        cls.text = " ".join(INVENTORY.read_text(encoding="utf-8").split())
        cls.campaign = _payload(CAMPAIGN)

    def _row(self, arm, endpoint, scope):
        values = self.campaign["endpoints"][endpoint][scope]["arms"][arm]
        clustered = values["enrichment_over_chance_by_parent"]
        low, high = clustered["interval_95"]
        return (
            f"{values['auc']['mean']:.3f}",
            f"{clustered['mean']:+.3f} [{low:+.3f}, {high:+.3f}]",
        )

    def test_the_campaign_table_matches_the_payload(self):
        for arm, endpoint, scope in (
            ("ddgun3d", "delta_delta_g", "held_min10"),
            ("ddgun", "delta_delta_g", "held_min10"),
            ("mutation_stability", "delta_delta_g", "held_min10"),
            ("delta_tm_only", "delta_delta_g", "held_min10"),
            ("mutation_stability", "delta_tm", "held_min10"),
        ):
            auc, enrichment = self._row(arm, endpoint, scope)
            self.assertIn(auc, self.text, f"{arm}/{endpoint} AUC is stale")
            self.assertIn(
                enrichment, self.text, f"{arm}/{endpoint} enrichment is stale"
            )

    def test_the_campaign_counts_match_the_payload(self):
        for endpoint, scope, in (("delta_delta_g", "held_min10"),
                                 ("delta_tm", "held_min10")):
            count = self.campaign["endpoints"][endpoint][scope]["campaigns"]
            self.assertIn(f"| {count} |", self.text, f"{endpoint} campaign count")

    def test_the_ddgun_margin_matches_the_payload(self):
        for scope, label in (("held_min10", "10"), ("held_min20", "20")):
            decision = self.campaign["endpoints"]["delta_delta_g"][scope][
                "ddgun_versus_package"
            ]["auc_over_chance"]
            low, high = decision["interval_95"]
            self.assertIn(
                f"{decision['mean']:+.3f} [{low:+.3f}, {high:+.3f}]",
                self.text,
                f"the DDGun margin at >={label} variants is stale",
            )


class ScopeTests(unittest.TestCase):
    """The inventory must carry the replication result, not just the first one."""

    @classmethod
    def setUpClass(cls):
        if not INVENTORY.is_file():
            raise unittest.SkipTest("the model inventory is not present")
        cls.text = " ".join(INVENTORY.read_text(encoding="utf-8").split())

    def test_it_reports_both_halves_of_the_s669_replication(self):
        payload = _payload(S669)
        clean = payload["scopes"]["clean"]
        lead = clean["ddgun_versus_package"]["auc_over_chance"]
        self.assertIn(f"{lead['mean']:+.3f}", self.text)
        self.assertIn("does not replicate", self.text)

    def test_it_states_the_endpoint_limitation(self):
        self.assertIn("no campaign-regime evidence", self.text)


if __name__ == "__main__":
    unittest.main()
