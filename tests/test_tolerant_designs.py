import csv
import json
import shutil
import sqlite3
import unittest

from protein_audit.analysis import analyze_record
from protein_audit.evidence_db import import_measurements_csv, initialize_evidence_database
from protein_audit.models import AuditConfig, SequenceRecord
from protein_audit.campaign import CampaignConfig
from protein_audit.screening import screen_fasta
from protein_audit.sequence_function import build_function_library, function_library_json
from workdir import work_root


def asset(entry_id, sequence, name):
    return {
        "schema_version": "1.0",
        "reference_sequence": sequence,
        "uniprot_accession": entry_id,
        "function": {"name": name},
        "domains": [{"name": name + " domain", "accession": "PF" + entry_id, "start": 1, "end": len(sequence)}],
        "sites": [],
    }


class TolerantDesignTests(unittest.TestCase):
    def setUp(self):
        self.root = work_root() / f"test-tolerant-{self._testMethodName}"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def test_unbounded_fusion_finds_two_components_and_retains_linker_as_unknown(self):
        left = "ACDEFGHIKLMNPQRSTVWY"
        right = "MSTNPKPQRKTKRNTNRRPQ"
        library = build_function_library([
            asset("LEFT1", left, "Left enzyme"),
            asset("RIGHT1", right, "Right binder"),
        ])
        result = analyze_record(
            SequenceRecord("fusion", left + "GGGGS" + right),
            config=AuditConfig(function_library_data=function_library_json(library)),
        )
        hypotheses = result.metric_map()["sequence_function_hypotheses"].value
        self.assertEqual(len(hypotheses["component_hypotheses"]), 2)
        architecture = result.metric_map()["reference_free_construct_architecture"].value
        self.assertEqual(architecture["status"], "multi_component")
        self.assertEqual(architecture["architecture_block_count"], 2)
        self.assertTrue(any(item["interpretation"] == "recognized_linker_or_construct_element" for item in architecture["junctions"]))
        integrated = result.metric_map()["integrated_function_evidence"].value
        self.assertIn("Fusion/multi-component", integrated["function_name"])

    def test_de_novo_sequence_is_unresolved_not_mislabeled_as_mutated(self):
        result = analyze_record(SequenceRecord("denovo", "MAVKQLEDKVEELLSKNYHLENEVARLKK"))
        architecture = result.metric_map()["reference_free_construct_architecture"].value
        mutation = result.metric_map()["parent_relative_mutation_effect"].value
        self.assertEqual(architecture["status"], "reference_free_unresolved")
        self.assertEqual(architecture["unknown_fraction"], 1.0)
        self.assertEqual(mutation["status"], "reference_free")
        self.assertEqual(mutation["variant_class"], "de_novo_or_parent_unspecified")

    def test_compact_mutation_gets_model_delta_but_fusion_does_not(self):
        parent = SequenceRecord("parent", "ACDEFGHIKLMNPQRSTVWY")
        mutant = analyze_record(
            SequenceRecord("mutant", "ACDEFGHIKLMNPQRSTVWF"), reference=parent
        ).metric_map()["parent_relative_mutation_effect"].value
        self.assertEqual(mutant["variant_class"], "substitution_variant")
        self.assertTrue(mutant["delta_applicable"])
        self.assertTrue(mutant["predicted_deltas"])
        fusion = analyze_record(
            SequenceRecord("fusion", parent.sequence + "GGGGSMSTNPKPQRKTKRNTNRRPQ"), reference=parent
        ).metric_map()["parent_relative_mutation_effect"].value
        self.assertEqual(fusion["variant_class"], "parent_component_with_extension_or_fusion")
        self.assertFalse(fusion["delta_applicable"])
        self.assertEqual(fusion["predicted_deltas"], [])

    def test_exact_same_assay_twofold_activity_gain_is_encoded(self):
        database_path = self.root / "evidence.sqlite3"
        with sqlite3.connect(database_path) as database:
            initialize_evidence_database(database)
            measurements = self.root / "measurements.csv"
            with measurements.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=[
                    "source_record_id", "sequence", "property_type", "value", "unit",
                    "assay_system", "condition_buffer",
                ])
                writer.writeheader()
                writer.writerow({
                    "source_record_id": "parent", "sequence": "ACDEFGHIKL",
                    "property_type": "specific_activity", "value": 2.0, "unit": "U/mg",
                    "assay_system": "matched purified assay", "condition_buffer": "HEPES",
                })
                writer.writerow({
                    "source_record_id": "mutant", "sequence": "ACDEFGHIKM",
                    "property_type": "specific_activity", "value": 4.0, "unit": "U/mg",
                    "assay_system": "matched purified assay", "condition_buffer": "HEPES",
                })
            import_measurements_csv(
                database, measurements, source_id="paired", title="Paired assay",
                url="https://example.test", license_text="test", citation="Test",
            )
        result = analyze_record(
            SequenceRecord("mutant", "ACDEFGHIKM"),
            reference=SequenceRecord("parent", "ACDEFGHIKL"),
            config=AuditConfig(evidence_database_path=str(database_path)),
        )
        effect = result.metric_map()["parent_relative_mutation_effect"].value
        self.assertEqual(effect["beneficial_measurement_count"], 1)
        comparison = effect["measured_comparisons"][0]
        self.assertEqual(comparison["category"], "activity")
        self.assertEqual(comparison["fold_change"], 2.0)
        self.assertEqual(comparison["log2_fold_change"], 1.0)

    def test_stream_screen_accepts_one_parent_but_keeps_fusions_tolerant(self):
        parent = SequenceRecord("parent", "ACDEFGHIKLMNPQRSTVWY")
        fasta = self.root / "mixed.fasta"
        fasta.write_text(
            ">compact_variant\nACDEFGHIKLMNPQRSTVWF\n"
            ">parent_fusion\nACDEFGHIKLMNPQRSTVWYGGGGSMSTNPKPQRKTKRNTNRRPQ\n",
            encoding="utf-8",
        )
        outcome = screen_fasta(
            fasta, self.root / "screen", config=AuditConfig(), reference=parent,
            campaign_config=CampaignConfig(
                rank_profile="mutation-improvement", plate_size=2, maximum_high_findings=None
            ),
            results_format="none", progress_every=0,
        )
        with outcome["summary"].open(encoding="utf-8", newline="") as handle:
            rows = {row["sequence_id"]: row for row in csv.DictReader(handle)}
        self.assertEqual(rows["compact_variant"]["variant_class"], "substitution_variant")
        self.assertEqual(rows["parent_fusion"]["variant_class"], "parent_component_with_extension_or_fusion")
        manifest = json.loads(outcome["manifest"].read_text(encoding="utf-8"))
        self.assertEqual(manifest["reference"]["identifier"], "parent")


if __name__ == "__main__":
    unittest.main()
