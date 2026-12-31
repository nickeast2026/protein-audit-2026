import unittest
from pathlib import Path

from protein_audit.assets import PFAM_ASSET_PLAN, pfam_asset_status
from workdir import work_root


class AssetTests(unittest.TestCase):
    def test_plan_excludes_large_sequence_archives(self):
        self.assertIn("Pfam-A.fasta.gz", PFAM_ASSET_PLAN["explicitly_not_required"])
        self.assertFalse(any(item["download_automatically"] for item in PFAM_ASSET_PLAN["required"]))

    def test_status_does_not_claim_unindexed_file_is_ready(self):
        hmm = work_root() / "test-Pfam-A.hmm"
        hmm.parent.mkdir(parents=True, exist_ok=True)
        self.addCleanup(hmm.unlink, missing_ok=True)
        hmm.write_text("HMMER3/f\n", encoding="utf-8")
        status = pfam_asset_status(str(hmm), hmmscan_path="missing-hmmscan.exe")
        self.assertTrue(status["hmm_present"])
        self.assertFalse(status["ready_for_scan"])
        self.assertFalse(status["network_required_at_runtime"])
