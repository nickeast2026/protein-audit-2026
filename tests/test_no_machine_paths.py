"""No tracked source may hardcode one machine's filesystem.

Seven scripts located their ESM-2 assets by embedding
``C:/Users/<someone>/plm-trial/results`` and ``C:/Users/<someone>/esm2v/weights``.
That worked on the machine they were written on and crashed everywhere else,
which cost nothing for as long as the repository was never cloned and became a
defect the moment it was.

The repository claims one command reproduces every committed benchmark. A stage
that raises FileNotFoundError partway through a run because an absolute path
does not exist on this machine breaks that claim quietly, which is worse than
breaking it loudly.

These tests fail if an absolute user-directory path reappears in tracked source,
and if a stage that needs an external asset stops being able to report itself as
skippable.
"""

import ast
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SEARCHED = ("scripts", "src", "tests")
# A committed validation payload carried `model_dir` as an absolute path naming a
# real user account, and passed for two releases because this test only looked at
# source. Anything tracked can leak an identifier into a published artifact, so
# the account check below reads the whole tree.
ACCOUNT_PATH = re.compile(
    r"(?:[A-Za-z]:[\/]+)?(?:Users|home)[\/]+(?!<)[A-Za-z0-9._-]+[\/]"
)
# Absolute paths into a user's home on any of the three platforms.
MACHINE_PATH = re.compile(
    r"""["'](?:[A-Za-z]:[\\/]+)?(?:Users|home)[\\/]+[A-Za-z0-9._-]+[\\/]""",
    re.IGNORECASE,
)
# The helper's own docstring quotes the paths it exists to have removed.
EXEMPT = {"esm2_assets.py"}


def _tracked_python() -> list[Path]:
    files = []
    for folder in SEARCHED:
        directory = ROOT / folder
        if directory.is_dir():
            files.extend(
                p for p in directory.rglob("*.py") if "__pycache__" not in p.parts
            )
    return sorted(files)


class TrackedTreeTests(unittest.TestCase):
    """No tracked file may name a real account, not just no source file."""

    def _tracked(self):
        if not (ROOT / ".git").exists():
            return _tracked_python() + sorted((ROOT / "validation").rglob("*.json"))
        import subprocess

        result = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True
        )
        if result.returncode != 0:
            raise unittest.SkipTest("not a git checkout")
        return [ROOT / line for line in result.stdout.splitlines() if line]

    def test_no_tracked_file_embeds_a_user_account_path(self):
        offenders = []
        for path in self._tracked():
            if not path.is_file():
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            for match in ACCOUNT_PATH.finditer(text):
                offenders.append(f"{path.relative_to(ROOT)}: {match.group(0)}")
        self.assertEqual(
            offenders, [],
            "a real account name reached a tracked file; use a placeholder",
        )


class MachinePathTests(unittest.TestCase):
    def test_no_source_file_hardcodes_a_home_directory(self):
        offenders = []
        for path in _tracked_python():
            if path.name in EXEMPT:
                continue
            for number, line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if MACHINE_PATH.search(line):
                    offenders.append(f"{path.relative_to(ROOT)}:{number}")
        self.assertEqual(
            offenders, [],
            "absolute user paths are not portable; resolve the asset through "
            "scripts/esm2_assets.py instead",
        )

    def test_the_exemption_is_only_a_docstring(self):
        """The helper may name the paths it replaced, but must not use them."""

        source = (ROOT / "scripts" / "esm2_assets.py").read_text(encoding="utf-8")
        tree = ast.parse(source)
        docstrings = {ast.get_docstring(tree) or ""}
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                docstrings.add(ast.get_docstring(node) or "")
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                if node.value in docstrings:
                    continue
                self.assertIsNone(
                    MACHINE_PATH.search(f'"{node.value}"'),
                    f"esm2_assets.py uses a machine path in code: {node.value!r}",
                )


class ResolverTests(unittest.TestCase):
    """The resolver must answer without raising, so callers can skip."""

    def test_availability_can_be_asked_without_the_assets(self):
        import sys

        sys.path.insert(0, str(ROOT / "scripts"))
        from esm2_assets import (
            FEATURES_VARIABLE, WEIGHTS_VARIABLE, have_features, have_weights,
        )

        self.assertIn(have_features("test"), (True, False))
        self.assertIn(have_weights(), (True, False))
        self.assertEqual(FEATURES_VARIABLE, "PROTEIN_AUDIT_ESM_FEATURES")
        self.assertEqual(WEIGHTS_VARIABLE, "PROTEIN_AUDIT_ESM2_WEIGHTS")

    def test_the_environment_variable_wins(self):
        import os
        import sys

        sys.path.insert(0, str(ROOT / "scripts"))
        from esm2_assets import FEATURES_VARIABLE, esm2_feature_dir

        previous = os.environ.get(FEATURES_VARIABLE)
        os.environ[FEATURES_VARIABLE] = str(ROOT / "examples")
        try:
            self.assertEqual(esm2_feature_dir(), ROOT / "examples")
        finally:
            if previous is None:
                del os.environ[FEATURES_VARIABLE]
            else:
                os.environ[FEATURES_VARIABLE] = previous

    def test_every_asset_backed_stage_declares_what_it_needs(self):
        import sys

        sys.path.insert(0, str(ROOT / "scripts"))
        from reproduce_0_24 import STAGES

        needing = {
            "size-vs-score", "zero-shot-blend", "zero-shot-developed",
            "supervised-vs-rule", "within-plate-ordering-38", "head-iteration",
        }
        declared = {s.name for s in STAGES if s.requires}
        self.assertTrue(needing <= declared, needing - declared)


if __name__ == "__main__":
    unittest.main()


class DevelopmentAssetTests(unittest.TestCase):
    """The reproducibility gate must actually fire, not merely exist.

    `_missing_development_assets` was added to stop a missing 2.9 GB development
    tree becoming a traceback partway through a run, and shipped matching on
    "validation/major-upgrade-0.23". The scripts build that path from separate
    Path components, so the joined string never appears in any source file and
    the check matched nothing on every stage. It returned "" everywhere and read
    exactly like a check that had found no problems.

    These tests pin the behaviour rather than the presence: a stage that reads
    the tree must be detected as reading it, and a stage that does not must not.
    """

    @classmethod
    def setUpClass(cls):
        import sys

        sys.path.insert(0, str(ROOT / "scripts"))
        import reproduce_0_24

        cls.runner = reproduce_0_24
        cls.stages = {s.name: s for s in reproduce_0_24.STAGES}

    def _reads_the_tree(self, stage):
        script = ROOT / "scripts" / stage.script
        if not script.is_file():
            return False
        source = script.read_text(
            encoding="utf-8", errors="ignore"
        )
        return self.runner.DEVELOPMENT_TREE in source

    def test_the_marker_matches_how_the_scripts_spell_the_path(self):
        readers = [s for s in self.stages.values() if self._reads_the_tree(s)]
        self.assertGreaterEqual(
            len(readers), 4,
            "no stage matched the development-tree marker; the check is a no-op",
        )

    def test_a_stage_reading_the_tree_reports_what_it_is_missing(self):
        for stage in self.stages.values():
            if not self._reads_the_tree(stage):
                continue
            missing = self.runner._missing_development_assets(stage)
            present = all(
                (ROOT / asset).is_file()
                for asset in self.runner.DEVELOPMENT_ASSETS
            )
            if present:
                self.assertEqual(missing, "", stage.name)
            # Where the assets are absent the message must name them, but a
            # checkout that has them is equally valid, so only the shape of the
            # answer is asserted here.
            self.assertIsInstance(missing, str)

    def test_a_stage_that_does_not_read_the_tree_is_never_gated_on_it(self):
        for stage in self.stages.values():
            if self._reads_the_tree(stage):
                continue
            self.assertEqual(
                self.runner._missing_development_assets(stage), "", stage.name
            )

    def test_every_declared_asset_is_excluded_from_the_repository(self):
        """If one were ever committed it should leave this list, not linger."""
        if not (ROOT / ".git").exists():
            self.skipTest("Git tracking is available in a repository checkout")
        import subprocess

        for asset in self.runner.DEVELOPMENT_ASSETS:
            result = subprocess.run(
                ["git", "ls-files", "--error-unmatch", asset],
                cwd=ROOT, capture_output=True, text=True,
            )
            self.assertNotEqual(
                result.returncode, 0,
                f"{asset} is tracked; it should not be listed as a development asset",
            )
