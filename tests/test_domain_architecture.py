import unittest

from protein_audit.domain_architecture import domain_architecture_evidence
from protein_audit.models import MetricResult


def metric(metric_id, value):
    return MetricResult(metric_id, metric_id, value, None, "test", "test", "test")


class DomainArchitectureTests(unittest.TestCase):
    def test_reports_missing_and_unexpected_pfam_domains(self):
        function = metric("sequence_function_hypotheses", {"best_hypothesis": {
            "entry_id": "REF", "domains": [
                {"accession": "PF1", "mapped_fraction": 1.0},
                {"accession": "PF2", "mapped_fraction": 1.0},
            ],
        }})
        pfam = metric("pfam_domain_analysis", {"accepted_hits": [
            {"accession": "PF1", "alignment_from": 1, "alignment_to": 20},
            {"accession": "PF3", "alignment_from": 30, "alignment_to": 50},
        ]})
        metrics, findings = domain_architecture_evidence([function, pfam])
        value = metrics[0].value
        self.assertEqual(value["status"], "review")
        self.assertEqual(value["missing_expected_domains"], ["PF2"])
        self.assertEqual(value["unexpected_domains"], ["PF3"])
        self.assertEqual(findings[0].rule_id, "function.domain_architecture_review")
