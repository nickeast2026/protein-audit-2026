import csv
import json
import shutil
import unittest
from pathlib import Path

from protein_audit.analysis import analyze_record
from protein_audit.campaign import CampaignConfig
from protein_audit.models import AuditConfig, SequenceRecord
from protein_audit.screening import screen_fasta
from protein_audit.sequence import compare_sequences, scalable_sequence_identity
from workdir import work_root


class ScalingTests(unittest.TestCase):
    def setUp(self):
        self.root = work_root() / "test-scaling"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def _fasta(self, count: int = 8) -> Path:
        path = self.root / "candidates.fasta"
        alphabet = "ACDEFGHIKLMNPQRSTVWY"
        records = []
        for index in range(count):
            sequence = alphabet[index:] + alphabet[:index]
            records.append(f">candidate_{index:03d}\n{sequence}\n")
        path.write_text("".join(records), encoding="utf-8", newline="")
        return path

    def test_very_large_protein_keeps_whole_audit_available(self):
        sequence = "ACDEFGHIKLMNPQRSTVWY" * 1500
        result = analyze_record(SequenceRecord("long30k", sequence), config=AuditConfig())
        route = result.metric_map()["sequence_scale_routing"].value
        self.assertEqual(route["scale_class"], "very_large_protein")
        self.assertTrue(route["whole_sequence_audit_available"])
        self.assertEqual(result.record.sequence, sequence)

    def test_large_unequal_parent_comparison_abstains_without_dense_alignment(self):
        reference = "ACDEFGHIKLMNPQRSTVWY" * 100
        query = "YWVTSRQPNMLKIHGFEDCA" * 101
        comparison = compare_sequences(reference, query)
        self.assertEqual(comparison["status"], "alignment_abstained_size_limit")
        self.assertIsNone(comparison["mutation_count"])
        self.assertIsNone(comparison["aligned_reference"])
        similarity, method = scalable_sequence_identity(reference, query)
        self.assertEqual(method, "bounded_minhash_estimate")
        self.assertGreaterEqual(similarity, 0.0)
        self.assertLessEqual(similarity, 1.0)

    def test_multiple_plates_are_globally_ranked_and_written_separately(self):
        outcome = screen_fasta(
            self._fasta(), self.root / "multiple",
            config=AuditConfig(), results_format="none", progress_every=0,
            campaign_config=CampaignConfig(
                plate_size=2, plate_count=3, diversity_identity=1.0,
                maximum_high_findings=None,
            ),
        )
        self.assertEqual(outcome["selected_count"], 6)
        self.assertEqual(len(outcome["plates"]), 3)
        for item in outcome["plates"]:
            self.assertTrue((self.root / "multiple" / str(item["csv"])).is_file())
            self.assertTrue((self.root / "multiple" / str(item["fasta"])).is_file())
            self.assertEqual(item["selected_count"], 2)
        with outcome["plate"].open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual([int(row["plate_number"]) for row in rows], [1, 1, 2, 2, 3, 3])
        self.assertEqual([row["well"] for row in rows], ["A1", "A2"] * 3)

    def test_parallel_screen_is_deterministic(self):
        fasta = self._fasta()
        common = dict(
            config=AuditConfig(), results_format="none", progress_every=0,
            campaign_config=CampaignConfig(
                plate_size=4, diversity_identity=1.0, maximum_high_findings=None
            ),
        )
        one = screen_fasta(fasta, self.root / "one", workers=1, **common)
        two = screen_fasta(fasta, self.root / "two", workers=3, **common)
        self.assertEqual(one["summary"].read_text(encoding="utf-8"), two["summary"].read_text(encoding="utf-8"))
        self.assertEqual(one["ranked"].read_text(encoding="utf-8"), two["ranked"].read_text(encoding="utf-8"))

    def test_interrupted_summary_only_screen_resumes_without_reanalysis(self):
        fasta = self._fasta(6)
        output = self.root / "resume"

        def interrupt(count: int, _identifier: str) -> None:
            if count == 3:
                raise RuntimeError("simulated interruption")

        with self.assertRaisesRegex(RuntimeError, "simulated"):
            screen_fasta(
                fasta, output, config=AuditConfig(), results_format="none",
                campaign_config=CampaignConfig(
                    plate_size=4, diversity_identity=1.0, maximum_high_findings=None
                ),
                progress_every=1, progress=interrupt, resume=True, checkpoint_every=1,
            )
        state = json.loads((output / ".screen-resume.json").read_text(encoding="utf-8"))
        self.assertEqual(state["sequence_count"], 3)
        outcome = screen_fasta(
            fasta, output, config=AuditConfig(), results_format="none",
            campaign_config=CampaignConfig(
                plate_size=4, diversity_identity=1.0, maximum_high_findings=None
            ),
            progress_every=0, resume=True, checkpoint_every=1,
        )
        self.assertEqual(outcome["sequence_count"], 6)
        self.assertFalse((output / ".screen-resume.json").exists())
        with outcome["summary"].open(encoding="utf-8", newline="") as handle:
            self.assertEqual(len(list(csv.DictReader(handle))), 6)


if __name__ == "__main__":
    unittest.main()
