import unittest

from protein_audit.sequence import (
    align_reference_to_region,
    SequenceValidationError,
    compare_sequences,
    parse_fasta,
    sequence_identity,
)


class SequenceTests(unittest.TestCase):
    def test_reference_is_found_inside_unbounded_fusion(self):
        relationship = align_reference_to_region("ACDEFGHIK", "GGGGACDEYGHIKSSSS")
        self.assertEqual(relationship["query_start"], 5)
        self.assertEqual(relationship["query_end"], 13)
        self.assertGreater(relationship["aligned_identity"], 0.80)
        self.assertEqual(relationship["reference_coverage"], 1.0)
    def test_parse_multiple_records(self):
        records = parse_fasta(">a first\nACDE\n>b\nFGHI\n")
        self.assertEqual([record.identifier for record in records], ["a", "b"])
        self.assertEqual(records[0].description, "first")
        self.assertEqual(records[1].sequence, "FGHI")

    def test_rejects_duplicate_ids(self):
        with self.assertRaisesRegex(SequenceValidationError, "duplicate"):
            parse_fasta(">a\nACDE\n>a\nFGHI\n")

    def test_rejects_invalid_residue(self):
        with self.assertRaisesRegex(SequenceValidationError, "unsupported"):
            parse_fasta(">a\nACD*\n")

    def test_ambiguous_residue_requires_opt_in(self):
        with self.assertRaises(SequenceValidationError):
            parse_fasta(">a\nACDX\n")
        self.assertEqual(parse_fasta(">a\nACDX\n", allow_ambiguous=True)[0].sequence, "ACDX")

    def test_substitution_comparison(self):
        comparison = compare_sequences("ACDE", "ACQE")
        self.assertEqual(comparison["mutation_count"], 1)
        self.assertEqual(comparison["mutations"][0]["label"], "D3Q")
        self.assertAlmostEqual(comparison["sequence_identity"], 0.75)

    def test_indel_alignment_and_identity(self):
        comparison = compare_sequences("ACDE", "ACDGE")
        self.assertEqual(comparison["mutation_count"], 1)
        self.assertEqual(comparison["mutations"][0]["kind"], "insertion")
        self.assertAlmostEqual(sequence_identity("ACDE", "ACDGE"), 0.8)


if __name__ == "__main__":
    unittest.main()
