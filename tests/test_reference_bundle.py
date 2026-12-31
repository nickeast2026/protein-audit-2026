import json
import io
import shutil
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from protein_audit.cli import main
from protein_audit.reference_bundle import (
    build_reference_bundle,
    load_reference_bundle_text,
    reference_bundle_json,
)
from workdir import work_root



ROOT = Path(__file__).parents[1]


class ReferenceBundleTests(unittest.TestCase):
    def _bundle(self):
        examples = ROOT / "examples"
        return build_reference_bundle(
            (examples / "functional-reference.fasta").read_text(encoding="utf-8"),
            functional_annotations_text=(examples / "functional-reference.json").read_text(encoding="utf-8"),
            structure_text=(examples / "functional-reference.pdb").read_text(encoding="utf-8"),
            structure_kind="experimental",
            source_names={"reference": "some/folder/reference.fasta", "structure": "private/reference.pdb"},
        )

    def test_round_trip_validates_and_loads_all_assets(self):
        bundle = self._bundle()
        loaded = load_reference_bundle_text(reference_bundle_json(bundle))
        self.assertEqual(loaded.reference.sequence, "AKDEF")
        self.assertIsNotNone(loaded.functional_annotations_data)
        self.assertIn("HETATM", loaded.structure_data)
        self.assertEqual(loaded.structure_kind, "experimental")
        self.assertEqual(loaded.structure_chain, "A")
        self.assertEqual(bundle["sources"]["structure"], "reference.pdb")
        self.assertEqual(bundle["structure"]["validation"]["mapped_identity"], 1.0)

    def test_tampering_is_rejected(self):
        bundle = self._bundle()
        bundle["reference"]["sequence"] = "AADEF"
        with self.assertRaisesRegex(ValueError, "reference hash"):
            load_reference_bundle_text(reference_bundle_json(bundle))

    def test_cli_builds_reference_bundle(self):
        output_dir = work_root() / "test-reference-bundle"
        output = output_dir / "demo.pa-reference.json"
        output_dir.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, output_dir, ignore_errors=True)
        with redirect_stdout(io.StringIO()):
            code = main(
                [
                    "build-reference",
                    str(ROOT / "examples" / "functional-reference.fasta"),
                    "--functional-annotations", str(ROOT / "examples" / "functional-reference.json"),
                    "--structure", str(ROOT / "examples" / "functional-reference.pdb"),
                    "--structure-kind", "experimental",
                    "--output", str(output),
                ]
            )
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(output.read_text(encoding="utf-8"))["schema_version"], "protein-audit-reference/1.0")


if __name__ == "__main__":
    unittest.main()
