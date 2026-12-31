import json
import shutil
import unittest
from pathlib import Path

from protein_audit.analysis import analyze_records
from protein_audit.models import AuditConfig, PanelConfig, SequenceRecord
from protein_audit.reporting import write_bundle
from protein_audit.selection import select_panel
from workdir import work_root


class ReportingTests(unittest.TestCase):
    def test_bundle_contains_offline_manifest_and_all_files(self):
        results = analyze_records([SequenceRecord("candidate", "ACDEFGHIK")])
        panel_config = PanelConfig(size=1)
        selection = select_panel(results, panel_config)
        output_dir = work_root() / "test-report-output"
        output_dir.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, output_dir, ignore_errors=True)
        paths = write_bundle(
            output_dir,
            results,
            audit_config=AuditConfig(),
            panel_config=panel_config,
            selection=selection,
        )
        for path in paths.values():
            self.assertTrue(path.exists(), path)
        manifest = json.loads(Path(paths["manifest"]).read_text(encoding="utf-8"))
        self.assertEqual(manifest["execution_policy"]["network_access"], "none")
        self.assertFalse(manifest["execution_policy"]["remote_sequence_submission"])
        self.assertIn("reference", manifest)
        report = Path(paths["report"]).read_text(encoding="utf-8")
        self.assertIn("Protease susceptibility map", report)
        self.assertIn("N-terminal signal-site evidence", report)
        self.assertIn("Protein-Sol score", report)
        self.assertIn("Selected candidate comparison", report)
        self.assertIn("Candidate details", report)
        self.assertLess(report.index("Selected candidate comparison"), report.index("Candidate details"))
        self.assertTrue(paths["summary"].exists())
        self.assertIn("review_status", paths["summary"].read_text(encoding="utf-8"))
        self.assertNotIn("<script src=", report)
        self.assertNotIn("<link href=", report)


if __name__ == "__main__":
    unittest.main()
