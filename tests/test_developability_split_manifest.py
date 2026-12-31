"""Tests for the cluster-disjoint split override in the developability trainer.

The trainer lives in scripts/, so it is imported by path here rather than as an
installed module. Only the manifest lookup is exercised; fitting needs the
evidence database and scikit-learn, neither of which the suite carries.

The override silently drops sequences a manifest does not mention, which is the
right behaviour for a manifest that defines the universe but would hide a keying
mistake. These tests pin the keying so a change to either side fails loudly.
"""

import json
import os
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

try:
    import train_developability_prescreen as trainer  # noqa: E402
except ImportError as error:  # pragma: no cover - depends on the extras
    # The trainer needs numpy, scipy and scikit-learn. The runtime does not,
    # and someone checking this package out has no reason to install them, so
    # this skips rather than failing collection and taking six tests with it.
    raise unittest.SkipTest(
        f"the developability trainer needs its training dependencies: {error}"
    ) from error


class ManifestSplitTest(unittest.TestCase):
    def setUp(self):
        self._previous = os.environ.get("PROTEIN_AUDIT_SPLITS_DIR")
        self._directory = TemporaryDirectory()
        self.addCleanup(self._directory.cleanup)
        self.addCleanup(self._restore)
        self.root = Path(self._directory.name)

    def _restore(self):
        if self._previous is None:
            os.environ.pop("PROTEIN_AUDIT_SPLITS_DIR", None)
        else:
            os.environ["PROTEIN_AUDIT_SPLITS_DIR"] = self._previous

    def _write(self, name, assignments):
        path = self.root / f"{name}-cluster-split-manifest.json"
        path.write_text(
            json.dumps({"assignments": assignments}, indent=2) + "\n", encoding="utf-8"
        )
        os.environ["PROTEIN_AUDIT_SPLITS_DIR"] = str(self.root)

    def test_absent_environment_variable_keeps_the_released_rule(self):
        os.environ.pop("PROTEIN_AUDIT_SPLITS_DIR", None)
        self.assertIsNone(trainer._manifest_splits("esol"))

    def test_absent_manifest_keeps_the_released_rule(self):
        os.environ["PROTEIN_AUDIT_SPLITS_DIR"] = str(self.root)
        self.assertIsNone(trainer._manifest_splits("esol"))

    def test_assignments_are_returned_as_strings(self):
        self._write("esol", [
            {"sequence_id": 41, "split": "train"},
            {"sequence_id": "42", "split": "test"},
        ])
        self.assertEqual(
            trainer._manifest_splits("esol"), {"41": "train", "42": "test"}
        )

    def test_universes_do_not_share_a_manifest(self):
        self._write("esol", [{"sequence_id": "1", "split": "train"}])
        self.assertIsNotNone(trainer._manifest_splits("esol"))
        self.assertIsNone(trainer._manifest_splits("meltome-human"))


class ShippedManifestKeyingTest(unittest.TestCase):
    """The manifests in validation/ must key the way the trainer looks them up.

    A silent keying mismatch would drop every row rather than raise, so the
    committed manifests are checked against the loaders that produced them.
    """

    ROOT = Path(__file__).resolve().parents[1] / "validation" / "split-audit-0.24"

    def _manifest(self, name):
        path = self.ROOT / f"{name}-cluster-split-manifest.json"
        if not path.is_file():
            self.skipTest(f"{path.name} is not present in this checkout")
        return json.loads(path.read_text(encoding="utf-8"))

    def test_esol_keys_are_sequence_primary_keys(self):
        payload = self._manifest("esol")
        keys = [str(item["sequence_id"]) for item in payload["assignments"]]
        self.assertTrue(keys)
        self.assertTrue(all(key.isdigit() for key in keys))

    def test_meltome_keys_are_sixteen_hex_characters(self):
        payload = self._manifest("meltome-human")
        keys = [str(item["sequence_id"]) for item in payload["assignments"]]
        self.assertTrue(keys)
        for key in keys[:200]:
            self.assertEqual(len(key), 16)
            int(key, 16)

    def test_every_split_label_is_one_the_trainer_understands(self):
        for name in ("esol", "meltome-human"):
            payload = self._manifest(name)
            labels = {str(item["split"]) for item in payload["assignments"]}
            self.assertEqual(labels, {"train", "valid", "test"}, name)


if __name__ == "__main__":
    unittest.main()
