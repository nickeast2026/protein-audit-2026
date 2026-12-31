import json
import unittest

from protein_audit.analysis import analyze_record
from protein_audit.models import AuditConfig, SequenceRecord
from protein_audit.sequence_function import build_function_library, function_library_json, infer_sequence_function, load_function_library


def fixture():
    return {
        "schema_version": "1.0",
        "reference_sequence": "ACDEFGHIKLMNPQRSTVWY",
        "uniprot_accession": "TEST1",
        "function": {"name": "Test zinc enzyme", "cofactors": ["Zn(2+)"]},
        "domains": [{"name": "Test domain", "accession": "PFTEST", "start": 1, "end": 20}],
        "sites": [{
            "site_id": "catalytic_cys",
            "label": "Catalytic cysteine",
            "site_type": "catalytic_site",
            "cofactor": "Zn(2+)",
            "residues": [{"position": 2, "residue": "C"}],
        }],
    }


class SequenceFunctionTests(unittest.TestCase):
    def test_exact_sequence_produces_supported_site_aware_hypothesis(self):
        library = build_function_library([fixture()])
        metrics, annotations, findings = infer_sequence_function(
            SequenceRecord("candidate", fixture()["reference_sequence"]), library
        )
        best = metrics[0].value["best_hypothesis"]
        self.assertEqual(best["confidence"], "high")
        self.assertEqual(best["critical_site_summary"]["preserved"], 1)
        self.assertEqual(best["binding_site_summary"]["total"], 1)
        self.assertTrue(any(item.annotation_id == "function.sequence_library_hypothesis" for item in annotations))
        self.assertEqual(findings, [])

    def test_changed_catalytic_residue_is_a_contradiction_and_finding(self):
        library = build_function_library([fixture()])
        sequence = "AADEFGHIKLMNPQRSTVWY"
        metrics, _annotations, findings = infer_sequence_function(SequenceRecord("changed", sequence), library)
        best = metrics[0].value["best_hypothesis"]
        self.assertEqual(best["critical_site_summary"]["perturbed"], 1)
        self.assertTrue(best["contradictions"])
        self.assertTrue(any(item.rule_id == "function.inferred_site_perturbed" for item in findings))
        self.assertEqual(best["rescue_suggestions"][0]["mutation"], "A2C")

    def test_kmer_index_shortlists_exact_match_from_large_pack(self):
        assets = []
        for index in range(60):
            item = fixture()
            item["uniprot_accession"] = f"DECOY{index}"
            item["reference_sequence"] = "Y" * 20
            item["domains"] = []
            item["sites"] = []
            assets.append(item)
        target = fixture()
        target["uniprot_accession"] = "TARGET"
        assets.append(target)
        library = build_function_library(assets)
        metrics, _annotations, _findings = infer_sequence_function(
            SequenceRecord("query", target["reference_sequence"]), library
        )
        value = metrics[0].value
        self.assertEqual(value["best_hypothesis"]["entry_id"], "TARGET")
        self.assertEqual(value["shortlisted_entry_count"], 50)

    def test_library_validation_rejects_duplicate_entry_ids(self):
        library = build_function_library([fixture()])
        library["entries"].append(dict(library["entries"][0]))
        with self.assertRaisesRegex(ValueError, "unique"):
            load_function_library(None, json.dumps(library))

    def test_integrated_summary_deduplicates_same_reference_and_library_site(self):
        asset = fixture()
        result = analyze_record(
            SequenceRecord("candidate", asset["reference_sequence"]),
            reference=SequenceRecord("reference", asset["reference_sequence"]),
            config=AuditConfig(
                functional_annotations_data=json.dumps(asset),
                function_library_data=function_library_json(build_function_library([asset])),
            ),
        )
        integrated = result.metric_map()["integrated_function_evidence"].value
        self.assertEqual(len(integrated["binding_hypotheses"]), 1)
