"""The committed leakage findings for the five remaining heads must stay consistent.

These are not tests of a computation the suite can run: clustering 53,676
sequences needs MMseqs2 and several minutes. They check that the committed
artifacts still say what the documentation says they say, and that the manifests
are shaped the way a consumer expects. A finding that quietly changes shape or
value while the prose keeps its old numbers is the failure mode worth catching.

The SGC Stockholm inflation is pinned explicitly. It is the one result in this
release that says a shipped, released-gated number is not what it appears to be,
and it should not be able to disappear without a test going red.
"""

import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "validation" / "split-audit-0.24"
IMPACT = ROOT / "validation" / "cluster-disjoint-retrain-0.24" / "developability"
UNIVERSES = (
    "netsolp-solubility", "netsolp-usability",
    "sgc-stockholm", "sgc-toronto", "meltome-mixed",
)


def _load(path):
    if not path.is_file():
        raise unittest.SkipTest(f"{path.name} is not present in this checkout")
    return json.loads(path.read_text(encoding="utf-8"))


class ManifestShapeTests(unittest.TestCase):
    def test_every_universe_has_a_manifest(self):
        for name in UNIVERSES:
            payload = _load(AUDIT / f"{name}-cluster-split-manifest.json")
            self.assertEqual(payload["universe"], name)
            self.assertTrue(payload["assignments"], name)

    def test_thresholds_match_the_rest_of_the_audit(self):
        for name in UNIVERSES:
            clustering = _load(AUDIT / f"{name}-cluster-split-manifest.json")["clustering"]
            self.assertEqual(clustering["identity_threshold"], 0.30, name)
            self.assertEqual(clustering["coverage_threshold"], 0.80, name)

    def test_manifests_were_built_with_mmseqs_not_the_fallback(self):
        """A fallback-built manifest would make every count a bound again."""

        for name in UNIVERSES:
            clustering = _load(AUDIT / f"{name}-cluster-split-manifest.json")["clustering"]
            self.assertEqual(clustering["backend"], "mmseqs", name)

    def test_every_sequence_lands_in_exactly_one_split(self):
        for name in UNIVERSES:
            payload = _load(AUDIT / f"{name}-cluster-split-manifest.json")
            keys = [str(item["sequence_id"]) for item in payload["assignments"]]
            self.assertEqual(len(keys), len(set(keys)), name)
            labels = {str(item["split"]) for item in payload["assignments"]}
            self.assertTrue(labels <= {"train", "valid", "test"}, f"{name}: {labels}")

    def test_the_summary_agrees_with_the_manifests(self):
        report = _load(AUDIT / "remaining-heads-splits.json")
        self.assertEqual(sorted(report["universes"]), sorted(UNIVERSES))
        for name, entry in report["universes"].items():
            payload = _load(AUDIT / f"{name}-cluster-split-manifest.json")
            self.assertEqual(entry["clusters"], payload["clustering"]["cluster_count"], name)
            self.assertEqual(
                entry["leakage"]["leaked_held_sequence_count"],
                payload["leakage_against_released_split"]["leaked_held_sequence_count"],
                name,
            )


class LeakageFindingTests(unittest.TestCase):
    """The headline counts, pinned so the prose and the artifacts cannot drift apart."""

    EXPECTED = {
        "netsolp-usability": (0, 7256),
        "meltome-mixed": (31, 3127),
        "netsolp-solubility": (178, 1322),
        "sgc-stockholm": (107, 225),
        "sgc-toronto": (428, 597),
    }

    def test_the_committed_counts_are_the_documented_ones(self):
        report = _load(AUDIT / "remaining-heads-splits.json")
        for name, (leaked, held) in self.EXPECTED.items():
            leakage = report["universes"][name]["leakage"]
            self.assertEqual(leakage["leaked_held_sequence_count"], leaked, name)
            self.assertEqual(leakage["held_sequence_count"], held, name)

    def test_the_usability_partitions_are_exactly_clean(self):
        """The only split in the audit with no spanning cluster at all."""

        leakage = _load(AUDIT / "remaining-heads-splits.json")["universes"][
            "netsolp-usability"]["leakage"]
        self.assertEqual(leakage["clusters_spanning_splits"], 0)
        self.assertEqual(leakage["leaked_held_fraction"], 0.0)

    def test_counting_is_exhaustive_rather_than_sampled(self):
        report = _load(AUDIT / "remaining-heads-splits.json")
        for name in UNIVERSES:
            self.assertEqual(
                report["universes"][name]["leakage"]["mode"], "exhaustive_by_clustering", name
            )


class InflationFindingTests(unittest.TestCase):
    def test_sgc_stockholm_is_recorded_as_inflated(self):
        entry = _load(IMPACT / "leaked-head-impact.json")["universes"]["sgc-stockholm"]
        self.assertTrue(entry["inflation_distinguishable_from_zero"])
        self.assertGreater(entry["leaked_minus_clean"], 0.25)
        self.assertGreater(entry["leaked_minus_clean_interval"]["p2_5"], 0.0)

    def test_sgc_stockholm_is_at_chance_on_clean_rows(self):
        clean = _load(IMPACT / "leaked-head-impact.json")["universes"][
            "sgc-stockholm"]["clean"]
        self.assertLess(clean["interval"]["p2_5"], 0.5)
        self.assertGreater(clean["interval"]["p97_5"], 0.5)

    def test_the_other_two_heads_are_not_inflated(self):
        universes = _load(IMPACT / "leaked-head-impact.json")["universes"]
        for name in ("sgc-toronto", "netsolp-solubility"):
            self.assertFalse(universes[name]["inflation_distinguishable_from_zero"], name)

    def test_netsolp_clean_rows_reproduce_the_reported_number(self):
        entry = _load(IMPACT / "leaked-head-impact.json")["universes"]["netsolp-solubility"]
        self.assertAlmostEqual(
            entry["clean"]["roc_auc"], entry["reported_style_auc_on_all_held_rows"], places=2
        )


class ProspectiveGateTests(unittest.TestCase):
    """The gate that decides whether the SGC heads keep shipping."""

    def test_the_prospective_set_is_clean(self):
        payload = _load(IMPACT / "prospective-97-leakage.json")
        self.assertLess(payload["prospective_with_fitted_relative_fraction"], 0.10)
        self.assertEqual(payload["prospective_constructs"], 97)

    def test_every_head_clears_the_gate_on_clean_constructs(self):
        payload = _load(IMPACT / "prospective-97-clean-auc.json")
        self.assertEqual(payload["clean_constructs"], 93)
        for name, entry in payload["heads"].items():
            self.assertTrue(entry["gate_passes_on_clean_rows"], name)
            self.assertGreaterEqual(entry["auc_clean"], payload["gate_threshold"], name)

    def test_the_whole_interval_clears_the_gate_not_just_the_point(self):
        payload = _load(IMPACT / "prospective-97-clean-auc.json")
        for name, entry in payload["heads"].items():
            self.assertTrue(entry["interval_clears_the_gate"], name)

    def test_the_published_baseline_is_still_reported_as_ahead(self):
        """It beat the heads when 0.21 shipped and it still does; do not lose that."""

        payload = _load(IMPACT / "prospective-97-clean-auc.json")
        published = payload["published_rp3net_score_on_clean_rows"]
        for name, entry in payload["heads"].items():
            self.assertGreater(published, entry["auc_clean"], name)


if __name__ == "__main__":
    unittest.main()
