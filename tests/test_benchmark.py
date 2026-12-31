import json
import unittest

from protein_audit.benchmark import benchmark_function_pack, parse_function_expectations
from protein_audit.function_pack import build_function_pack
from protein_audit.models import SequenceRecord


ASSET = {
    "schema_version": "1.0", "reference_sequence": "ACDEFGHIKLMNPQRSTVWY",
    "uniprot_accession": "BENCH1", "function": {"name": "Benchmark enzyme"},
    "domains": [{"name": "Benchmark domain", "accession": "PFTEST", "start": 1, "end": 20}],
    "sites": [{
        "site_id": "active_c2", "label": "Active Cys", "site_type": "active_site",
        "residues": [{"position": 2, "residue": "C"}],
    }],
}


class BenchmarkTests(unittest.TestCase):
    def test_benchmark_reports_function_domain_site_and_negative_metrics(self):
        pack = build_function_pack([("bench.json", json.dumps(ASSET))], name="Benchmark pack")
        records = [
            SequenceRecord("positive", ASSET["reference_sequence"]),
            SequenceRecord("site_changed", "AADEFGHIKLMNPQRSTVWY"),
            SequenceRecord("negative", "YYYYYYYYYYYYYYYYYYYY"),
        ]
        expectations = parse_function_expectations(
            "sequence_id,expected_entry_id,expected_domains,expected_perturbed_sites\n"
            "positive,BENCH1,PFTEST,\n"
            "site_changed,BENCH1,PFTEST,active_c2\n"
            "negative,,,\n"
        )
        result = benchmark_function_pack(records, expectations, pack)
        self.assertEqual(result["function_identification"]["top1_accuracy"], 1.0)
        self.assertEqual(result["function_identification"]["negative_rejection_rate"], 1.0)
        self.assertEqual(result["domain_detection"]["recall"], 1.0)
        self.assertEqual(result["perturbed_site_detection"]["f1"], 1.0)

    def test_expectations_require_unique_matching_ids(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            parse_function_expectations(
                "sequence_id,expected_entry_id\na,X\na,X\n"
            )
