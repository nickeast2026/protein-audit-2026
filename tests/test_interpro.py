import hashlib
import shutil
import unittest
from pathlib import Path

from protein_audit.analysis import analyze_record
from protein_audit.interpro import interpro_evidence
from protein_audit.models import AuditConfig, SequenceRecord
from workdir import work_root


class InterProTests(unittest.TestCase):
    def _tsv(self, path: Path, *, md5: str) -> None:
        path.write_text(
            "candidate\t" + md5 + "\t5\tPfam\tPF00001\tDemo family\t1\t5\t42.0\tT\t2026-08-07\tIPR000001\tDemo fold\tGO:0000001\t-\n",
            encoding="utf-8",
        )

    def test_local_tsv_adds_family_level_evidence(self):
        sequence = "AKDEF"
        directory = work_root() / "test-interpro-match"
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        path = directory / "interpro.tsv"
        self._tsv(path, md5=hashlib.md5(sequence.encode(), usedforsecurity=False).hexdigest())
        result = analyze_record(
            SequenceRecord("candidate", sequence),
            config=AuditConfig(interpro_tsv_path=str(path)),
        )
        interpro = result.metric_map()["interpro_domain_analysis"]
        self.assertEqual(interpro.value["status"], "matched")
        self.assertEqual(interpro.value["pfam_hits"][0]["signature_accession"], "PF00001")
        integrated = result.metric_map()["integrated_function_evidence"]
        self.assertEqual(integrated.value["status"], "family_level_only")
        self.assertIn("Demo fold", integrated.value["function_name"])
        self.assertTrue(any(item.annotation_id.startswith("interpro.pfam") for item in result.annotations))

    def test_sequence_mismatch_is_rejected(self):
        directory = work_root() / "test-interpro-mismatch"
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        path = directory / "interpro.tsv"
        self._tsv(path, md5="0" * 32)
        with self.assertRaisesRegex(ValueError, "MD5 mismatch"):
            interpro_evidence(SequenceRecord("candidate", "AKDEF"), str(path))


if __name__ == "__main__":
    unittest.main()
