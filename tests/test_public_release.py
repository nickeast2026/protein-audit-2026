"""Checks for the RP3Net records shipped with the public distribution."""

import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
EXPRESSION = ROOT / 'benchmarks' / 'results' / 'expression_sensitivity.json'
VALIDATION = ROOT / 'validation' / 'cluster-disjoint-retrain-0.24' / 'developability'
SUMMARY = VALIDATION / 'prospective-97-leakage-summary.json'
MAPPING = VALIDATION / 'prospective-97-leakage.json'


class PublicRP3NetTests(unittest.TestCase):
    def test_expression_results_use_an_aggregate_exclusion_count(self):
        record = json.loads(EXPRESSION.read_text(encoding='utf-8'))
        self.assertNotIn('archived_exclusions', record)
        self.assertEqual(record['archived_exclusion_count'], 4)
        for name, expected in [('all_97', 97), ('archived_exclusion_93', 93)]:
            self.assertEqual({result['n'] for result in record['scopes'][name].values()}, {expected})

    def test_leakage_summary_contains_only_aggregate_fields(self):
        record = json.loads(SUMMARY.read_text(encoding='utf-8'))
        self.assertEqual(set(record), {
            'prospective_constructs', 'prospective_with_fitted_relative',
            'prospective_without_archived_exclusions', 'prospective_with_fitted_relative_fraction',
            'distinct_fitted_clusters_among_excluded_constructs',
        })
        self.assertEqual(record['prospective_constructs'], 97)
        self.assertEqual(record['prospective_with_fitted_relative'], 4)
        self.assertEqual(record['prospective_without_archived_exclusions'], 93)

    def test_git_ignores_a_local_construct_mapping(self):
        entries = (ROOT / '.gitignore').read_text(encoding='utf-8').splitlines()
        self.assertIn('/' + MAPPING.relative_to(ROOT).as_posix(), entries)
