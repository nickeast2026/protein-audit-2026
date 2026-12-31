import json
import unittest

from protein_audit.ligand_context import ligand_context_evidence
from protein_audit.models import SequenceRecord


class LigandContextTests(unittest.TestCase):
    def test_declared_shell_changes_are_objective_specific_and_traceable(self):
        payload = json.dumps({
            "schema_version": "protein-audit-ligand-context/1.0",
            "ligand_identity": "ATP",
            "contact_residues": [2],
            "first_shell_residues": [3],
            "catalytic_residues": [2],
        })
        metrics, findings = ligand_context_evidence(
            SequenceRecord("variant", "AWDE"),
            SequenceRecord("parent", "ACDE"),
            None,
            context_path=None,
            context_data=payload,
        )
        value = metrics[0].value
        self.assertEqual(value["direct_contact_mutation_count"], 1)
        self.assertEqual(value["catalytic_mutation_count"], 1)
        self.assertEqual(value["ligand_identity"], "ATP")
        self.assertEqual(findings[0].severity, "high")

    def test_reference_free_case_abstains(self):
        payload = json.dumps({
            "schema_version": "protein-audit-ligand-context/1.0",
            "contact_residues": [2],
        })
        metrics, _ = ligand_context_evidence(
            SequenceRecord("novo", "ACDE"), None, None,
            context_path=None, context_data=payload,
        )
        self.assertEqual(metrics[0].value["status"], "reference_required")


if __name__ == "__main__":
    unittest.main()
