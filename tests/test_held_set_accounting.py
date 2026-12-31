"""Held-split accounting, re-derived rather than read back.

The claim these tests protect is uncomfortable and easy to let rot: rank
eligibility is gated on each head's own untouched test split, so the shipped set
of rank-eligible heads is conditioned on held data. The ProteinGym accounting
said "Tier 1 - None" for a release and a half before anyone checked.

So the facts are re-derived here from the shipped model files and from source,
not asserted against the audit payload that claims them. If the gate moves, or a
head's pass/fail flips, or someone restores the word "None", a test fails.
"""

import gzip
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RECORD_DIR = ROOT / "validation" / "held-set-accounting-0.27"
PAYLOAD = RECORD_DIR / "fireprotdb-held-accounting.json"
FIREPROTDB_RECORD = RECORD_DIR / "FIREPROTDB_HELD_ACCOUNTING.md"
PROTEINGYM_RECORD = RECORD_DIR / "HELD_SET_ACCOUNTING.md"
MODEL_DATA = ROOT / "src" / "protein_audit" / "model_data"
SOURCE = ROOT / "src" / "protein_audit"


def _gated_heads():
    """Heads carrying a release gate, read from the shipped models themselves."""
    found = {}
    for path in sorted(MODEL_DATA.glob("*.json.gz")):
        try:
            with gzip.open(path, "rt", encoding="utf-8") as handle:
                model = json.load(handle)
        except Exception:  # noqa: BLE001
            continue
        for name, head in (model.get("heads") or {}).items():
            if isinstance(head, dict) and "release_gate_passed" in head:
                found[f"{path.name.split('.')[0]}/{name}"] = bool(
                    head["release_gate_passed"]
                )
    return found


def _load():
    if not PAYLOAD.is_file():
        raise unittest.SkipTest("the accounting payload is not present")
    return json.loads(PAYLOAD.read_text(encoding="utf-8"))


class GateDerivationTests(unittest.TestCase):
    """The facts, taken from the models rather than from the record."""

    def test_ranking_eligibility_is_computed_from_the_gate(self):
        """If this moves, the accounting's central claim needs rechecking."""

        sites = []
        for path in sorted(SOURCE.glob("*.py")):
            for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if "release_gate_passed" in line and "eligible" in line:
                    sites.append(f"{path.name}:{number}")
        self.assertGreaterEqual(len(sites), 3, "the gate no longer drives eligibility")

    def test_some_head_has_actually_failed_its_gate(self):
        """A gate nothing ever fails would not be a selection concern."""

        gated = _gated_heads()
        self.assertTrue(gated, "no shipped head carries a release gate")
        self.assertTrue(
            [name for name, passed in gated.items() if not passed],
            "no head fails its gate; the Tier 1 finding would need restating",
        )

    def test_the_payload_lists_exactly_the_failed_heads(self):
        gated = _gated_heads()
        expected = sorted(name for name, passed in gated.items() if not passed)
        self.assertEqual(sorted(_load()["release_gates"]["failed"]), expected)

    def test_the_payload_counts_every_gated_head(self):
        self.assertEqual(len(_load()["release_gates"]["heads"]), len(_gated_heads()))


class CorrectionTests(unittest.TestCase):
    """The ProteinGym record said None. It must not say None again."""

    @classmethod
    def setUpClass(cls):
        if not PROTEINGYM_RECORD.is_file():
            raise unittest.SkipTest("the ProteinGym accounting is not present")
        cls.text = PROTEINGYM_RECORD.read_text(encoding="utf-8")

    def test_the_first_tier_is_no_longer_claimed_empty(self):
        self.assertNotIn("**None.**", self.text)
        self.assertNotIn("and it is empty", self.text)

    def test_it_carries_the_correction_and_points_at_the_evidence(self):
        self.assertIn("Corrected in 0.28", self.text)
        self.assertIn("FIREPROTDB_HELD_ACCOUNTING.md", self.text)

    def test_it_still_rules_out_the_thing_that_was_ruled_out(self):
        """No candidate search on a held split; that part was always true."""

        self.assertIn("comparing candidates", self.text)


class FireProtDbRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not FIREPROTDB_RECORD.is_file():
            raise unittest.SkipTest("the FireProtDB accounting is not present")
        cls.text = FIREPROTDB_RECORD.read_text(encoding="utf-8")

    def test_it_names_the_source_sites(self):
        for site in ("developability.py", "mutation_fitness.py", "mutation_stability.py"):
            self.assertIn(site, self.text)

    def test_it_states_the_campaign_benchmark_usage(self):
        payload = _load()["campaign_benchmark_held_usage"]
        if not payload:
            raise unittest.SkipTest("the campaign benchmark payload is not present")
        self.assertIn(str(payload["arm_summaries_on_held_scopes"]), self.text)

    def test_it_says_no_held_informed_change_reached_the_model(self):
        self.assertIn("No held-informed change reached the shipped model", self.text)

    def test_it_defends_keeping_the_gates(self):
        """The correction is to the description, not the design."""

        self.assertIn("should be kept", self.text)


class ScopeTests(unittest.TestCase):
    def test_the_classification_is_declared_separately_from_the_facts(self):
        payload = _load()
        self.assertIn("classification", payload)
        self.assertIn("tier_1_selection_on_the_held_split", payload["classification"])

    def test_the_correction_is_recorded_in_the_payload(self):
        self.assertIn(
            "None", _load()["correction_to_the_proteingym_accounting"]
        )


if __name__ == "__main__":
    unittest.main()
