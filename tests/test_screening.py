import csv
import gzip
import json
import shutil
import unittest
from pathlib import Path

from protein_audit.analysis import analyze_record
from protein_audit.campaign import CampaignConfig
from protein_audit.models import AuditConfig, SequenceRecord
from protein_audit.screening import screen_fasta
from protein_audit.sequence import SequenceValidationError
from workdir import work_root



ROOT = Path(__file__).parents[1]


class ScreeningTests(unittest.TestCase):
    def test_mutation_stability_fields_reach_large_screen_ranking(self):
        parent = (
            "MVKVYAPASSANMSVGFDVLGAAVTPVDGALLGDVVTVEAAETFSLNNLGRFADKLPSEPRENIVYQCWERFCQELG"
            "KQIPVAMTLEKNMPIGSGLGSSACSVVAALMAMNEHCGKPLNDTRLLALMGELEGRISGSIHYDNVAPCFLGGMQLM"
            "IEENDIISQQVPGFDEWLWVLAYPGIKVSTAEARAILPAQYRRQDCIAHGRHLAGFIHACYSRQPELAAKLMKDVIAE"
            "PYRERLLPGFRQARQAVAEIGAVASGISGSGPTLFALCDKPETAQRVADWLGKNYLQNQEGFVHICRLDTAGARVLEN"
        )
        single = parent[:100] + "A" + parent[101:]
        second_single = parent[:100] + "V" + parent[101:]
        multi = "A" + parent[1:100] + "A" + parent[101:]
        work = work_root()
        work.mkdir(parents=True, exist_ok=True)
        fasta = work / "mutation-screen.fasta"
        output = work / "mutation-screen-output"
        fasta.write_text(
            f">single\n{single}\n>second_single\n{second_single}\n>multi\n{multi}\n",
            encoding="utf-8",
        )
        shutil.rmtree(output, ignore_errors=True)
        self.addCleanup(fasta.unlink, missing_ok=True)
        self.addCleanup(shutil.rmtree, output, ignore_errors=True)
        outcome = screen_fasta(
            fasta, output, config=AuditConfig(), reference=SequenceRecord("parent", parent),
            campaign_config=CampaignConfig(
                rank_profile="mutation-stability", plate_size=2,
                maximum_high_findings=None, maximum_medium_findings=None,
                maximum_per_sequence_family=None,
            ),
            results_format="none", progress_every=0,
        )
        with outcome["summary"].open(encoding="utf-8", newline="") as handle:
            summary = {row["sequence_id"]: row for row in csv.DictReader(handle)}
        self.assertEqual(summary["single"]["mutation_stability_status"], "rankable_prediction")
        self.assertTrue(summary["single"]["mutation_stabilizing_score"])
        self.assertEqual(summary["single"]["mutation_fitness_status"], "rankable_prediction")
        self.assertTrue(summary["single"]["mutation_fitness_probability"])
        self.assertEqual(summary["second_single"]["mutation_stability_status"], "rankable_prediction")
        self.assertEqual(summary["multi"]["mutation_stability_status"], "out_of_domain")
        with outcome["ranked"].open(encoding="utf-8", newline="") as handle:
            ranked = {row["sequence_id"]: row for row in csv.DictReader(handle)}
        self.assertEqual(ranked["single"]["eligible_for_purchase"], "True")
        self.assertEqual(ranked["multi"]["eligible_for_purchase"], "False")
        self.assertEqual(outcome["selected_count"], 2)

    def test_stream_output_matches_single_record_analysis(self):
        output = work_root() / "test-stream-screen"
        shutil.rmtree(output, ignore_errors=True)
        self.addCleanup(shutil.rmtree, output, ignore_errors=True)
        config = AuditConfig(
            function_library_path=str(ROOT / "examples" / "functional-demo.pa-function-pack.json")
        )
        outcome = screen_fasta(
            ROOT / "examples" / "functional-candidates.fasta",
            output,
            config=config,
            progress_every=0,
        )
        self.assertEqual(outcome["sequence_count"], 3)
        with gzip.open(outcome["results"], "rt", encoding="utf-8") as handle:
            lines = handle.read().splitlines()
        self.assertEqual(len(lines), 3)
        first = json.loads(lines[0])
        direct = analyze_record(SequenceRecord("site_preserved", "AKDEF"), config=config).to_dict()
        streamed_function = next(
            item for item in first["metrics"] if item["metric_id"] == "integrated_function_evidence"
        )
        direct_function = next(
            item for item in direct["metrics"] if item["metric_id"] == "integrated_function_evidence"
        )
        self.assertEqual(streamed_function["value"], direct_function["value"])
        with outcome["summary"].open(encoding="utf-8", newline="") as handle:
            summary_rows = list(csv.DictReader(handle))
        self.assertEqual(len(summary_rows), 3)
        self.assertTrue(all(row["sequence_family_id"] for row in summary_rows))
        self.assertTrue(outcome["family_summary"].is_file())
        manifest = json.loads(outcome["manifest"].read_text(encoding="utf-8"))
        self.assertEqual(manifest["sequence_count"], 3)
        self.assertEqual(manifest["execution_policy"]["network_access"], "none")
        self.assertEqual(outcome["selected_count"], 3)
        self.assertTrue(outcome["ranked"].is_file())
        self.assertTrue(outcome["plate"].is_file())
        self.assertTrue(outcome["plate_fasta"].is_file())

    def test_summary_only_still_ranks_and_builds_plate(self):
        output = work_root() / "test-summary-only-screen"
        shutil.rmtree(output, ignore_errors=True)
        self.addCleanup(shutil.rmtree, output, ignore_errors=True)
        outcome = screen_fasta(
            ROOT / "examples" / "functional-candidates.fasta",
            output,
            config=AuditConfig(),
            results_format="none",
            progress_every=0,
        )
        self.assertIsNone(outcome["results"])
        self.assertFalse((output / "results.jsonl").exists())
        self.assertFalse((output / "results.jsonl.gz").exists())
        self.assertEqual(outcome["selected_count"], 3)
        self.assertTrue((output / "plate-96.csv").is_file())

    def test_duplicate_ids_abort_without_partial_results(self):
        work = work_root()
        work.mkdir(parents=True, exist_ok=True)
        fasta = work / "duplicate-screen.fasta"
        output = work / "duplicate-screen-output"
        fasta.write_text(">same\nACDE\n>same\nACDF\n", encoding="utf-8")
        shutil.rmtree(output, ignore_errors=True)
        self.addCleanup(fasta.unlink, missing_ok=True)
        self.addCleanup(shutil.rmtree, output, ignore_errors=True)
        with self.assertRaisesRegex(SequenceValidationError, "duplicate"):
            screen_fasta(fasta, output, config=AuditConfig(), progress_every=0)
        self.assertFalse((output / "results.jsonl").exists())
        self.assertFalse((output / ".sequence-identifiers.partial.sqlite3").exists())
