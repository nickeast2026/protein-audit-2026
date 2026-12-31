import json
import unittest

from protein_audit.analysis import analyze_record
from protein_audit.function_pack import build_function_pack, function_pack_json, load_function_pack
from protein_audit.models import AuditConfig, SequenceRecord
from protein_audit.reference_bundle import build_reference_bundle, reference_bundle_json


ASSET = {
    "schema_version": "1.0",
    "reference_sequence": "ACDEFGHIKLMNPQRSTVWY",
    "uniprot_accession": "PACK1",
    "function": {"name": "Pack test enzyme"},
    "domains": [{"name": "Pack domain", "accession": "PF00001", "start": 1, "end": 20}],
    "sites": [{
        "site_id": "active_c2", "label": "Active Cys", "site_type": "active_site",
        "residues": [{"position": 2, "residue": "C"}],
    }],
}

PDB = """HEADER    PACK TEST
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C
ATOM      2  CA  CYS A   2       3.000   0.000   0.000  1.00 20.00           C
ATOM      3  CA  ASP A   3       6.000   0.000   0.000  1.00 20.00           C
ATOM      4  CA  GLU A   4       9.000   0.000   0.000  1.00 20.00           C
ATOM      5  CA  PHE A   5      12.000   0.000   0.000  1.00 20.00           C
ATOM      6  CA  GLY A   6      15.000   0.000   0.000  1.00 20.00           C
ATOM      7  CA  HIS A   7      18.000   0.000   0.000  1.00 20.00           C
ATOM      8  CA  ILE A   8      21.000   0.000   0.000  1.00 20.00           C
ATOM      9  CA  LYS A   9      24.000   0.000   0.000  1.00 20.00           C
ATOM     10  CA  LEU A  10      27.000   0.000   0.000  1.00 20.00           C
ATOM     11  CA  MET A  11      30.000   0.000   0.000  1.00 20.00           C
ATOM     12  CA  ASN A  12      33.000   0.000   0.000  1.00 20.00           C
ATOM     13  CA  PRO A  13      36.000   0.000   0.000  1.00 20.00           C
ATOM     14  CA  GLN A  14      39.000   0.000   0.000  1.00 20.00           C
ATOM     15  CA  ARG A  15      42.000   0.000   0.000  1.00 20.00           C
ATOM     16  CA  SER A  16      45.000   0.000   0.000  1.00 20.00           C
ATOM     17  CA  THR A  17      48.000   0.000   0.000  1.00 20.00           C
ATOM     18  CA  VAL A  18      51.000   0.000   0.000  1.00 20.00           C
ATOM     19  CA  TRP A  19      54.000   0.000   0.000  1.00 20.00           C
ATOM     20  CA  TYR A  20      57.000   0.000   0.000  1.00 20.00           C
END
"""


class FunctionPackTests(unittest.TestCase):
    def test_round_trip_and_analysis(self):
        pack = build_function_pack(
            [("PACK1.functional.json", json.dumps(ASSET))],
            name="Test family",
            description="Fixture",
        )
        loaded = load_function_pack(data=function_pack_json(pack))
        self.assertEqual(loaded["entry_count"], 1)
        result = analyze_record(
            SequenceRecord("query", ASSET["reference_sequence"]),
            config=AuditConfig(function_library_data=function_pack_json(pack)),
        )
        best = result.metric_map()["sequence_function_hypotheses"].value["best_hypothesis"]
        self.assertEqual(best["entry_id"], "PACK1")

    def test_tampering_is_rejected(self):
        pack = build_function_pack([("asset.json", json.dumps(ASSET))], name="Test")
        pack["function_library"]["entries"][0]["function"]["name"] = "Tampered"
        with self.assertRaisesRegex(ValueError, "hash"):
            load_function_pack(data=json.dumps(pack))

    def test_metadata_tampering_is_rejected(self):
        pack = build_function_pack([("asset.json", json.dumps(ASSET))], name="Test")
        pack["name"] = "Changed"
        with self.assertRaisesRegex(ValueError, "payload hash"):
            load_function_pack(data=json.dumps(pack))

    def test_reference_bundle_structure_is_used_automatically(self):
        bundle = build_reference_bundle(
            f">PACK1\n{ASSET['reference_sequence']}\n",
            functional_annotations_text=json.dumps(ASSET),
            structure_text=PDB,
            structure_kind="experimental",
        )
        pack = build_function_pack(
            [("pack.pa-reference.json", reference_bundle_json(bundle))], name="Structured pack"
        )
        result = analyze_record(
            SequenceRecord("query", ASSET["reference_sequence"]),
            config=AuditConfig(function_library_data=function_pack_json(pack)),
        )
        structure = result.metric_map()["local_structure_context"].value
        self.assertEqual(structure["source"], "function_pack")
        self.assertEqual(structure["source_reference_id"], "PACK1")
