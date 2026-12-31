import unittest

from protein_audit.metrics import (
    calculate_metrics,
    charge_at_ph,
    extinction_coefficients,
    gravy,
    molecular_weight,
    theoretical_pi,
)


class MetricTests(unittest.TestCase):
    def test_single_alanine_mass_includes_water(self):
        self.assertAlmostEqual(molecular_weight("A"), 89.09408, places=5)

    def test_gravy_average(self):
        self.assertAlmostEqual(gravy("AV"), 3.0)

    def test_extinction_coefficients(self):
        self.assertEqual(extinction_coefficients("WWYYCC"), (13980, 14105))

    def test_pi_is_charge_root(self):
        sequence = "ACDEFGHIKLMNPQRSTVWY"
        pi = theoretical_pi(sequence)
        self.assertGreaterEqual(pi, 0.0)
        self.assertLessEqual(pi, 14.0)
        self.assertAlmostEqual(charge_at_ph(sequence, pi), 0.0, places=3)

    def test_ambiguous_sequence_withholds_exact_metrics(self):
        metrics = {metric.metric_id: metric for metric in calculate_metrics("ACDX")}
        self.assertIsNone(metrics["molecular_weight_average"].value)
        self.assertIsNone(metrics["theoretical_pi"].value)
        self.assertEqual(metrics["sequence_length"].value, 4)


if __name__ == "__main__":
    unittest.main()

