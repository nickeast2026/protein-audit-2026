import unittest

from protein_audit.liabilities import scan_liabilities
from protein_audit.models import AuditConfig


class LiabilityTests(unittest.TestCase):
    def test_expected_rules_and_positions(self):
        sequence = "MNGSNVTDGDSWCDPAAAAA"
        findings = scan_liabilities(sequence, AuditConfig())
        by_rule = {}
        for finding in findings:
            by_rule.setdefault(finding.rule_id, []).append(finding)

        self.assertEqual(by_rule["chemical.deamidation.ng"][0].start, 2)
        self.assertEqual(by_rule["ptm.n_linked_glycosylation"][0].matched_sequence, "NGS")
        self.assertEqual(by_rule["chemical.isomerization.dg"][0].start, 8)
        self.assertEqual(by_rule["chemical.asp_pro_cleavage"][0].matched_sequence, "DP")
        self.assertEqual(by_rule["sequence.homopolymer"][0].matched_sequence, "AAAAA")
        self.assertIn("structure.odd_cysteine_count", by_rule)

    def test_hydrophobic_windows_are_merged(self):
        findings = scan_liabilities("ACDEAVILMFWYVVACDE", AuditConfig())
        hydrophobic = [f for f in findings if f.rule_id == "sequence.hydrophobic_region"]
        self.assertEqual(len(hydrophobic), 1)
        self.assertGreaterEqual(len(hydrophobic[0].matched_sequence), 9)

    def test_ambiguous_residue_finding(self):
        findings = scan_liabilities("ACDX", AuditConfig(allow_ambiguous=True))
        ambiguous = [f for f in findings if f.rule_id == "input.ambiguous_residue"]
        self.assertEqual([(finding.start, finding.matched_sequence) for finding in ambiguous], [(4, "X")])


if __name__ == "__main__":
    unittest.main()

