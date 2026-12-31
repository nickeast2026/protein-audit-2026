import unittest

from protein_audit.protease import protease_profile


class ProteaseTests(unittest.TestCase):
    def test_common_digest_rules_and_positions(self):
        profile = protease_profile("AKRPWFYEKD")
        self.assertEqual(profile["trypsin"]["cut_after_positions"], [2, 9])
        self.assertEqual(profile["chymotrypsin_high"]["cut_after_positions"], [5, 6, 7])
        self.assertEqual(profile["lys_c"]["cut_after_positions"], [2, 9])
        self.assertEqual(profile["asp_n"]["cut_after_positions"], [9])

    def test_trypsin_is_blocked_before_proline(self):
        profile = protease_profile("AKPRA")
        self.assertEqual(profile["trypsin"]["cut_after_positions"], [4])


if __name__ == "__main__":
    unittest.main()
