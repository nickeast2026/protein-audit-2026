"""The per-row JSON parse in the ranking loop, and why this one is pinned loosely.

Every other validation record in this project reproduces byte-for-byte from a
seed. This one is a wall-clock timing profile, so it cannot: the seconds differ
on every run and every machine. Asserting equality would produce a test that
fails for reasons unrelated to the code.

What is durable is the shape of the result - the parse is a small, flat share of
the screen and grows linearly with rows - so that is what these tests hold, with
tolerances wide enough to survive a slow machine and narrow enough to catch the
regression the profile exists to detect.

The other thing worth protecting is the profile's own validity. It measures one
call site, found by name. If that call site moves and the profile silently starts
measuring nothing, the record would keep reporting a reassuring number, so the
script raises instead and a test pins the guard.
"""

import ast
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULT = ROOT / "validation" / "ranking-parse-profile-0.27" / "ranking-parse-profile.json"
RECORD = ROOT / "validation" / "ranking-parse-profile-0.27" / "RANKING_PARSE_PROFILE.md"
SCRIPT = ROOT / "scripts" / "profile_ranking_parse_0_27.py"

# A tenth of the screen would be a regression worth acting on; the measured
# figure is 0.4%, so this leaves an order of magnitude of headroom.
SHARE_CEILING = 0.10


def _load():
    if not RESULT.is_file():
        raise unittest.SkipTest("the profile payload is not present")
    return json.loads(RESULT.read_text(encoding="utf-8"))


class MeasurementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = _load()

    def test_the_parse_is_a_small_share_of_the_screen_at_every_scale(self):
        for run in self.payload["runs"]:
            share = run["ranking_parse"]["share_of_screen"]
            self.assertLess(
                share, SHARE_CEILING,
                f"{run['ranked_rows']} rows: parse is {share:.1%} of the screen",
            )

    def test_it_was_measured_at_more_than_one_scale(self):
        """One point cannot separate a fixed overhead from a growing one."""

        rows = [run["ranked_rows"] for run in self.payload["runs"]]
        self.assertGreaterEqual(len(rows), 2)
        self.assertGreater(max(rows), min(rows))

    def test_the_parse_is_linear_in_rows(self):
        self.assertTrue(self.payload["scaling"]["parse_is_linear_in_rows"])

    def test_the_share_does_not_grow_with_scale(self):
        """The regression this profile exists to detect would show up here."""

        self.assertTrue(self.payload["scaling"]["share_is_flat"])

    def test_one_row_is_parsed_per_ranked_candidate(self):
        for run in self.payload["runs"]:
            self.assertEqual(run["ranking_parse"]["calls"], run["ranked_rows"])

    def test_the_one_off_model_loads_are_not_charged_to_the_loop(self):
        """The first run of this profile made exactly that mistake."""

        for run in self.payload["runs"]:
            self.assertLess(run["ranking_parse"]["mean_payload_bytes"], 100_000)
            for other in run["other_sites"]:
                self.assertNotIn("rank_and_select_campaign", other["site"])

    def test_the_verdict_is_recorded(self):
        self.assertIn("not a regression", self.payload["verdict"])

    def test_the_extrapolation_is_labelled_as_one(self):
        extrapolation = self.payload["extrapolation_to_one_million_rows"]
        self.assertIn("not a third measurement", extrapolation["caveat"])


class ProfileValidityTests(unittest.TestCase):
    """A profile that measures nothing must fail, not report a good number."""

    @classmethod
    def setUpClass(cls):
        if not SCRIPT.is_file():
            raise unittest.SkipTest("the profiler is not present")
        cls.text = SCRIPT.read_text(encoding="utf-8")

    def test_it_raises_when_the_call_site_moves(self):
        self.assertIn("no json.loads was attributed to the ranking loop", self.text)

    def test_it_attributes_calls_by_call_site(self):
        self.assertIn("f_code.co_filename", self.text)
        self.assertIn("f_code.co_name", self.text)

    def test_it_restores_the_real_parser(self):
        """A leaked patch would silently time every later test in the process."""

        tree = ast.parse(self.text)
        restored = any(
            isinstance(node, ast.Try) and any(
                isinstance(statement, ast.Assign)
                and getattr(statement.targets[0], "attr", None) == "loads"
                for statement in node.finalbody
            )
            for node in ast.walk(tree)
        )
        self.assertTrue(restored, "json.loads must be restored in a finally block")

    def test_it_builds_the_larger_fixture_rather_than_committing_one(self):
        self.assertIn("no new asset is committed", self.text)

    def test_it_adds_no_dependency(self):
        tree = ast.parse(self.text)
        roots = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                roots.add(node.module.split(".")[0])
        import sys
        self.assertEqual(
            roots - set(sys.stdlib_module_names) - {"protein_audit"}, set()
        )


class RecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not RECORD.is_file():
            raise unittest.SkipTest("the record is not present")
        cls.text = RECORD.read_text(encoding="utf-8")

    def test_it_says_this_record_is_not_byte_reproducible(self):
        """Every other record in this project is; a reader must be told."""

        self.assertIn("not byte-reproducible", self.text)

    def test_it_records_the_attribution_mistake(self):
        self.assertIn("1,675,961", self.text)

    def test_it_states_the_limit_of_the_range_tested(self):
        self.assertIn("is not a million", self.text)

    def test_it_declines_the_schema_change(self):
        self.assertIn("not worth a schema change", self.text)


if __name__ == "__main__":
    unittest.main()
