import unittest

from protein_audit.netsolp import ESM12_CLS, ESM12_TOKEN_INDEX, netsolp_metrics, tokenize_esm12


class NetSolPAdapterTests(unittest.TestCase):
    def test_disabled_adapter_adds_no_placeholder_score(self):
        self.assertEqual(netsolp_metrics("ACDE", None), [])

    def test_upstream_esm12_token_indices(self):
        # tokenize_esm12 imports numpy lazily, which is what keeps the
        # runtime stdlib-only. The test has to respect that or it fails for
        # anyone who has not installed the netsolp extra.
        try:
            import numpy  # noqa: F401
        except ImportError:
            self.skipTest("tokenize_esm12 needs the netsolp extra (numpy)")
        tokens, lengths, mask = tokenize_esm12("LACX")
        self.assertEqual(tokens.tolist(), [[ESM12_CLS, ESM12_TOKEN_INDEX["L"], ESM12_TOKEN_INDEX["A"], ESM12_TOKEN_INDEX["C"], ESM12_TOKEN_INDEX["X"]]])
        self.assertEqual(lengths.tolist(), [4])
        self.assertEqual(mask.tolist(), [[False, True, True, True, True]])


if __name__ == "__main__":
    unittest.main()
