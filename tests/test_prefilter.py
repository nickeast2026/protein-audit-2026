import json
import shutil
import unittest
import uuid
from pathlib import Path

from protein_audit.prefilter import prefilter_fasta
from protein_audit.sequence import read_fasta
from workdir import work_root


class PrefilterTests(unittest.TestCase):
    def test_large_stage_is_bounded_and_removes_exact_sequence_duplicates(self):
        root = work_root() / f"prefilter-test-{uuid.uuid4().hex}"
        root.mkdir(parents=True, exist_ok=True)
        try:
            source = root / "input.fasta"
            alphabet = "ACDEFGHIKLMNPQRSTVWY"
            with source.open("w", encoding="utf-8") as handle:
                for index in range(200):
                    source_id = "run-a" if index < 190 else "run-b"
                    unique_index = index if index < 199 else 0
                    suffix = "ACDEFGHIKLMNPQRSTVWY" + alphabet[unique_index // 20] + alphabet[unique_index % 20]
                    handle.write(f">{source_id}::candidate-{index}\nMKTAYIAKQRQISFVKSHF{suffix}\n")
            output = root / "shortlist.fasta"
            report = prefilter_fasta(source, output, shortlist_size=25)
            records = read_fasta(output)
            self.assertEqual(len(records), 25)
            self.assertEqual(report["rich_shortlist_candidates"], 25)
            self.assertIn("deterministic-exploration", report["role_counts"])
            self.assertLess(report["rich_shortlist_candidates"], report["input_candidates"])
            self.assertEqual(report["exact_duplicate_sequences_removed"], 1)
        finally:
            shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
