import json
import unittest

from protein_audit.functional import functional_evidence, load_functional_asset
from protein_audit.models import SequenceRecord


class FunctionalTests(unittest.TestCase):
    def test_maps_and_flags_a_curated_active_site(self):
        reference = SequenceRecord("parent", "AKDEF")
        candidate = SequenceRecord("design", "AADEF")
        asset = load_functional_asset(
            None,
            json.dumps(
                {
                    "schema_version": "1.0",
                    "reference_sequence": "AKDEF",
                    "function": {"name": "Example enzyme"},
                    "domains": [{"name": "Example domain", "start": 1, "end": 5, "source": "Pfam"}],
                    "sites": [
                        {
                            "site_id": "catalytic_lys",
                            "label": "Catalytic lysine",
                            "site_type": "active_site",
                            "residues": [{"position": 2, "residue": "K", "role": "general base"}],
                        }
                    ],
                }
            ),
        )
        metrics, annotations, findings = functional_evidence(candidate, reference, asset)
        self.assertEqual(metrics[0].value["sites"][0]["state"], "nonconservative_substitution")
        self.assertTrue(any(item.category == "functional domain" for item in annotations))
        self.assertEqual(findings[0].severity, "high")
        self.assertIn("expected K", findings[0].description)

    def test_reference_sequence_must_match(self):
        asset = {"schema_version": "1.0", "reference_sequence": "AAAA", "domains": [], "sites": []}
        with self.assertRaisesRegex(ValueError, "does not match"):
            functional_evidence(
                SequenceRecord("design", "CCCC"),
                SequenceRecord("parent", "CCCC"),
                asset,
            )


if __name__ == "__main__":
    unittest.main()
