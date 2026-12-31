import unittest

from protein_audit.uniprot import convert_uniprot_json


class UniProtImportTests(unittest.TestCase):
    def test_converts_local_reviewed_entry_features(self):
        asset = convert_uniprot_json(
            {
                "primaryAccession": "P12345",
                "entryType": "UniProtKB reviewed (Swiss-Prot)",
                "sequence": {"value": "AKDEF"},
                "proteinDescription": {"recommendedName": {"fullName": {"value": "Example enzyme"}}},
                "comments": [
                    {"commentType": "FUNCTION", "texts": [{"value": "Catalyses an example reaction."}]},
                    {"commentType": "COFACTOR", "cofactors": [{"name": "Zn(2+)"}]},
                ],
                "features": [
                    {"type": "Domain", "description": "Example domain", "location": {"start": {"value": 1}, "end": {"value": 5}}},
                    {"type": "Active site", "description": "Proton donor", "location": {"start": {"value": 2}, "end": {"value": 2}}, "evidences": [{"evidenceCode": "ECO:0000269"}]},
                ],
            }
        )
        self.assertEqual(asset["uniprot_accession"], "P12345")
        self.assertEqual(asset["sites"][0]["residues"][0]["residue"], "K")
        self.assertEqual(asset["sites"][0]["confidence"], "high")
        self.assertEqual(asset["function"]["cofactors"], ["Zn(2+)"])


if __name__ == "__main__":
    unittest.main()
