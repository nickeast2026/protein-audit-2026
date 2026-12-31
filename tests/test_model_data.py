"""Everything in the wheel's model data must be loaded by something.

`mutation_fitness_v1.json.gz` shipped for several releases after nothing
referenced it. It was a superseded SGD model, 20,777 bytes, and it travelled in
every wheel because `pyproject.toml` globbed `model_data/*.json.gz` — so a file
left in a directory became a file shipped to users, with no decision taken and
nothing to notice.

The size is not the point. A package that claims a 150 MB artifact budget and an
auditable set of models should be able to say what each shipped model is for, and
a glob makes that unanswerable by construction.

These tests hold three things in agreement: the files on disk, the list in
pyproject.toml, and the models the package actually loads.
"""

import gzip
import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL_DATA = ROOT / "src" / "protein_audit" / "model_data"
PYPROJECT = ROOT / "pyproject.toml"
PACKAGE = ROOT / "src" / "protein_audit"


def _on_disk() -> set[str]:
    return {p.name for p in MODEL_DATA.glob("*.json.gz")}


def _declared() -> set[str]:
    text = PYPROJECT.read_text(encoding="utf-8")
    block = re.search(
        r"\[tool\.setuptools\.package-data\](.*?)(?=\n\[|\Z)", text, re.S
    )
    if block is None:
        raise AssertionError("pyproject.toml has no package-data section")
    return set(re.findall(r'"model_data/([^"]+\.json\.gz)"', block.group(1)))


def _loaded() -> set[str]:
    names = set()
    for path in PACKAGE.glob("*.py"):
        names.update(
            re.findall(r'"([A-Za-z0-9_]+\.json\.gz)"', path.read_text(encoding="utf-8"))
        )
    return names


class ModelDataTests(unittest.TestCase):
    def test_the_list_is_not_a_glob(self):
        """A glob makes 'what does this wheel ship' unanswerable."""

        block = re.search(
            r"\[tool\.setuptools\.package-data\](.*?)(?=\n\[|\Z)",
            PYPROJECT.read_text(encoding="utf-8"),
            re.S,
        )
        self.assertIsNotNone(block)
        self.assertNotIn("*", block.group(1))

    def test_every_declared_model_exists(self):
        missing = sorted(_declared() - _on_disk())
        self.assertEqual(missing, [], "declared in pyproject.toml but not on disk")

    def test_every_model_on_disk_is_declared(self):
        undeclared = sorted(_on_disk() - _declared())
        self.assertEqual(
            undeclared, [],
            "present in model_data but not listed in pyproject.toml; add it "
            "deliberately or delete it",
        )

    def test_every_shipped_model_is_loaded_by_a_module(self):
        """The check that would have caught the dead file."""

        orphans = sorted(_on_disk() - _loaded())
        self.assertEqual(
            orphans, [],
            "shipped but no module names it; a model nothing loads should not "
            "travel in the wheel",
        )

    def test_every_model_a_module_names_is_present(self):
        absent = sorted(_loaded() - _on_disk())
        self.assertEqual(absent, [], "a module loads a model that is not shipped")


class ModelContentTests(unittest.TestCase):
    """Each shipped model must at least be readable and self-identifying."""

    def test_each_model_parses_and_names_itself(self):
        for name in sorted(_on_disk()):
            with self.subTest(model=name):
                with gzip.open(MODEL_DATA / name, "rt", encoding="utf-8") as handle:
                    payload = json.load(handle)
                self.assertIsInstance(payload, dict)
                self.assertTrue(
                    payload.get("model_id") or payload.get("schema_version"),
                    f"{name} identifies itself with neither model_id nor schema_version",
                )

    def test_the_shipped_set_stays_within_the_artifact_budget(self):
        total = sum((MODEL_DATA / n).stat().st_size for n in _on_disk())
        self.assertLess(total, 150 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
