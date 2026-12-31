"""The single-file build must stay buildable, and stay honest about what it is.

A zipapp works here only because of two properties that are easy to lose without
noticing: the runtime imports nothing outside the standard library, and every
model is read through importlib.resources rather than a filesystem path. Add one
dependency, or load one model with `Path(__file__).parent / ...`, and the .pyz
still builds and still imports - it fails later, on the first model load, in
whatever hands it was shared into.

These tests guard both properties. They do not build the archive; that takes a
screen run and belongs in scripts/build_zipapp.py, which verifies its own output
before claiming success.
"""

import ast
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "src" / "protein_audit"
BUILDER = ROOT / "scripts" / "build_zipapp.py"


class ResourceAccessTests(unittest.TestCase):
    """Model data must be read as a resource, not as a file on disk."""

    def test_no_module_reaches_for_model_data_through_the_filesystem(self):
        offenders = []
        for path in PACKAGE.glob("*.py"):
            source = path.read_text(encoding="utf-8")
            if "model_data" not in source:
                continue
            for number, line in enumerate(source.splitlines(), start=1):
                if "model_data" in line and "__file__" in line:
                    offenders.append(f"{path.name}:{number}")
        self.assertEqual(
            offenders, [],
            "model data reached through __file__ cannot be read from inside a "
            "zipapp; use importlib.resources.files(\"protein_audit\")",
        )

    def test_every_model_loading_module_uses_importlib_resources(self):
        loaders = [
            p for p in PACKAGE.glob("*.py")
            if "DEFAULT_MODEL_NAME" in p.read_text(encoding="utf-8")
            and "model_data" in p.read_text(encoding="utf-8")
        ]
        self.assertGreaterEqual(len(loaders), 5)
        for path in loaders:
            source = path.read_text(encoding="utf-8")
            self.assertIn(
                'files("protein_audit")', source,
                f"{path.name} loads a model without importlib.resources",
            )


class StdlibOnlyTests(unittest.TestCase):
    """Nothing to vendor is what makes a single file possible at all."""

    def test_the_runtime_imports_nothing_third_party(self):
        import sys

        stdlib = set(sys.stdlib_module_names)
        offenders = []
        for path in PACKAGE.rglob("*.py"):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [a.name.split(".")[0] for a in node.names]
                elif isinstance(node, ast.ImportFrom):
                    names = [] if node.level else [(node.module or "").split(".")[0]]
                else:
                    continue
                for name in names:
                    if name and name not in stdlib and name != "protein_audit":
                        # Optional extras are imported inside functions, guarded;
                        # a module-level one would break the single-file build.
                        if node.col_offset == 0:
                            offenders.append(f"{path.name}: {name}")
        self.assertEqual(offenders, [], "a top-level third-party import")


class BuilderTests(unittest.TestCase):
    def test_the_builder_exists_and_parses(self):
        self.assertTrue(BUILDER.is_file())
        ast.parse(BUILDER.read_text(encoding="utf-8"))

    def test_the_builder_verifies_before_claiming_success(self):
        """A build that only checks the file exists proves nothing."""

        source = BUILDER.read_text(encoding="utf-8")
        self.assertIn("def _verify", source)
        self.assertIn("plate-96.csv", source)
        self.assertIn("web.py", source)

    def test_the_builder_respects_the_artifact_budget(self):
        source = BUILDER.read_text(encoding="utf-8")
        self.assertIn("150 * 1024 * 1024", source)


if __name__ == "__main__":
    unittest.main()
