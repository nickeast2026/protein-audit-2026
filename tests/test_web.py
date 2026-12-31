import io
import unittest
import zipfile
from pathlib import Path

from protein_audit.web import build_bundle_zip, render_analysis, render_function_benchmark, render_home, render_validation, serve


BASE_FIELDS = {
    "candidates": ">a\nACDEFGHIK\n>b\nACDEYGHIK\n>c\nVVVVVVVVV\n",
    "reference": ">parent\nACDEFGHIK\n",
    "panel_size": "2",
    "cluster_identity": "0.8",
    "ph": "7.0",
    "fixed_positions": "",
}


class WebTests(unittest.TestCase):
    def test_home_has_analysis_and_validation_forms_without_external_assets(self):
        page = render_home()
        self.assertIn('action="/analyze"', page)
        self.assertIn('action="/validate"', page)
        self.assertIn('action="/benchmark-function"', page)
        self.assertNotIn("https://", page)
        self.assertNotIn("<script", page)

    def test_home_reports_optional_local_model_status(self):
        self.assertIn("Protein-Sol built in", render_home())
        self.assertIn("NetSolP ensemble", render_home(netsolp_enabled=True))

    def test_home_accepts_local_function_and_structure_files(self):
        page = render_home()
        self.assertIn('name="reference_bundle_file"', page)
        self.assertIn('name="functional_annotations_file"', page)
        self.assertIn('name="function_library_file"', page)
        self.assertIn('name="structure_file"', page)

    def test_analysis_renders_selected_panel(self):
        page = render_analysis(dict(BASE_FIELDS))
        self.assertIn("Selected candidate comparison", page)
        self.assertIn("Reference comparison", page)

    def test_analysis_uses_uploaded_function_and_structure_evidence(self):
        example_dir = Path(__file__).parents[1] / "examples"
        fields = dict(BASE_FIELDS)
        fields.update(
            {
                "candidates": ">preserved\nAKDEF\n>changed\nAADEF\n",
                "reference": ">reference\nAKDEF\n",
                "functional_annotations_file": (example_dir / "functional-reference.json").read_text(encoding="utf-8"),
                "structure_file": (example_dir / "functional-reference.pdb").read_text(encoding="utf-8"),
                "structure_kind": "experimental",
            }
        )
        page = render_analysis(fields)
        self.assertIn("Reference function and site integrity", page)
        self.assertIn("Local structural context", page)
        self.assertIn("Synthetic catalytic lysine", page)

    def test_analysis_uses_uploaded_targeted_function_library(self):
        from protein_audit.sequence_function import build_function_library, function_library_json

        example_dir = Path(__file__).parents[1] / "examples"
        asset = __import__("json").loads(
            (example_dir / "functional-reference.json").read_text(encoding="utf-8")
        )
        fields = dict(BASE_FIELDS)
        fields.update({
            "candidates": ">candidate\nAKDEF\n",
            "reference": "",
            "function_library_file": function_library_json(build_function_library([asset])),
        })
        page = render_analysis(fields)
        self.assertIn("Function and binding hypothesis", page)
        self.assertIn("Synthetic demonstration enzyme", page)

    def test_bundle_zip_is_built_in_memory(self):
        payload = build_bundle_zip(dict(BASE_FIELDS))
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertEqual(
                set(archive.namelist()),
                {"summary.csv", "results.json", "metrics.csv", "findings.csv", "annotations.csv", "selection.json", "manifest.json", "report.html"},
            )

    def test_analysis_accepts_reference_bundle(self):
        from protein_audit.reference_bundle import build_reference_bundle, reference_bundle_json

        example_dir = Path(__file__).parents[1] / "examples"
        bundle = build_reference_bundle(
            (example_dir / "functional-reference.fasta").read_text(encoding="utf-8"),
            functional_annotations_text=(example_dir / "functional-reference.json").read_text(encoding="utf-8"),
            structure_text=(example_dir / "functional-reference.pdb").read_text(encoding="utf-8"),
            structure_kind="experimental",
        )
        fields = dict(BASE_FIELDS)
        fields.update(
            {
                "candidates": ">preserved\nAKDEF\n>changed\nAADEF\n",
                "reference": "",
                "reference_bundle_file": reference_bundle_json(bundle),
            }
        )
        page = render_analysis(fields)
        self.assertIn("Selected candidate comparison", page)
        self.assertIn("Synthetic catalytic lysine", page)
        self.assertIn("Local structural context", page)

    def test_validation_renders_outcome_comparison(self):
        fields = dict(BASE_FIELDS)
        fields.update(
            {
                "outcomes": "sequence_id,yield,aggregation\na,10,0.2\nb,3,0.7\nc,8,0.1\n",
                "objectives": "yield:max\naggregation:min",
            }
        )
        page = render_validation(fields)
        self.assertIn("Outcome comparisons", page)
        self.assertIn("yield", page)
        self.assertIn("aggregation", page)

    def test_function_benchmark_runs_from_local_uploads(self):
        import json
        from protein_audit.function_pack import build_function_pack, function_pack_json

        asset = {
            "schema_version": "1.0", "reference_sequence": "ACDEFGHIKLMNPQRSTVWY",
            "uniprot_accession": "WEB1", "function": {"name": "Web enzyme"},
            "domains": [], "sites": [],
        }
        pack = build_function_pack([("web.json", json.dumps(asset))], name="Web pack")
        page = render_function_benchmark({
            "benchmark_candidates": ">known\nACDEFGHIKLMNPQRSTVWY\n",
            "benchmark_expectations": "sequence_id,expected_entry_id\nknown,WEB1\n",
            "benchmark_function_pack_file": function_pack_json(pack),
        })
        self.assertIn("Web pack: function benchmark", page)
        self.assertIn("Top-1 accuracy", page)

    def test_server_rejects_non_local_binding(self):
        with self.assertRaisesRegex(ValueError, "localhost only"):
            serve("0.0.0.0", 8765)


if __name__ == "__main__":
    unittest.main()
