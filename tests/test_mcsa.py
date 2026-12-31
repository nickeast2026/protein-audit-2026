import unittest

from protein_audit.mcsa import enrich_functional_asset_with_mcsa


CSV = """M-CSA ID,Uniprot IDs,PDB,EC,residue/reactant/product/cofactor,PDB code,chain/kegg compound,resid/chebi id,function location/name,role,role type,role group
M0001,DEMO1,1ABC,1.2.3.4,residue,LYS,A,2,,general base,catalytic,chemistry
M0001,DEMO1,1ABC,1.2.3.4,cofactor,ZN,ZN,29105,,zinc cofactor,cofactor,cofactor
"""

PDB = """ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C
ATOM      2  CA  LYS A   2       3.800   0.000   0.000  1.00 20.00           C
ATOM      3  CA  ASP A   3       7.600   0.000   0.000  1.00 20.00           C
ATOM      4  CA  GLU A   4      11.400   0.000   0.000  1.00 20.00           C
ATOM      5  CA  PHE A   5      15.200   0.000   0.000  1.00 20.00           C
END
"""


class McsaTests(unittest.TestCase):
    def test_curated_pdb_residue_maps_to_reference(self):
        asset = {
            "schema_version": "1.0", "uniprot_accession": "DEMO1",
            "reference_sequence": "AKDEF", "function": {"name": "Demo"}, "sites": [],
        }
        enriched, report = enrich_functional_asset_with_mcsa(asset, PDB, CSV, pdb_id="1abc")
        self.assertEqual(report["sites_added"], 1)
        self.assertEqual(enriched["sites"][0]["residues"][0]["position"], 2)
        self.assertEqual(enriched["sites"][0]["residues"][0]["residue"], "K")
        self.assertEqual(enriched["source"]["mcsa"]["license"], "CC BY 4.0")

    def test_nonmatching_pdb_adds_nothing(self):
        asset = {
            "schema_version": "1.0", "uniprot_accession": "DEMO1",
            "reference_sequence": "AKDEF", "function": {}, "sites": [],
        }
        enriched, report = enrich_functional_asset_with_mcsa(asset, PDB, CSV, pdb_id="9xyz")
        self.assertEqual(report["sites_added"], 0)
        self.assertEqual(enriched["sites"], [])
