import unittest
import gzip
from pathlib import Path

from protein_audit.pfam import classify_pfam_hits, counterfactual_crossings, parse_domtbl, parse_pfam_dat_metadata
from workdir import work_root


class PfamTests(unittest.TestCase):
    def test_domtbl_parser_and_gathering_threshold(self):
        row = "PFTEST PF00001.2 100 query - 120 1e-20 30.0 0.0 1 1 1e-18 1e-18 24.0 0.0 1 90 10 99 8 101 0.95 Test domain"
        hit = parse_domtbl(row)[0]
        classified = classify_pfam_hits(
            [hit],
            {"PF00001": {"name": "Test", "sequence_ga": 25.0, "domain_ga": 23.0}},
        )[0]
        self.assertEqual(classified["status"], "accepted")
        self.assertEqual(classified["alignment_from"], 10)

    def test_single_reversion_crossing_requires_overlap_and_acceptance(self):
        base = {
            "accession": "PF00001", "name": "Test", "alignment_from": 10,
            "alignment_to": 90, "domain_ga": 25.0,
        }
        candidate = [{**base, "domain_score": 24.0, "status": "below_gathering_threshold"}]
        reverted = [{**base, "domain_score": 27.0, "status": "accepted"}]
        result = counterfactual_crossings(candidate, {"A42D": reverted})
        self.assertEqual(result[0]["mutation_reverted"], "A42D")
        self.assertEqual(result[0]["candidate_domain_score"], 24.0)

    def test_small_companion_metadata_is_parsed_from_gzip(self):
        text = """# STOCKHOLM 1.0\n#=GF ID Test_family\n#=GF AC PF00001.7\n#=GF DE Useful test family\n#=GF GA 25.0 23.0;\n#=GF TP Domain\n#=GF ML 100\n#=GF CL CL0001;\n//\n"""
        path = work_root() / "test-Pfam-A.hmm.dat.gz"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.addCleanup(path.unlink, missing_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(text)
        parsed = parse_pfam_dat_metadata(path)["PF00001"]
        self.assertEqual(parsed["name"], "Test_family")
        self.assertEqual(parsed["model_type"], "Domain")
        self.assertEqual(parsed["model_length"], 100)
        self.assertEqual(parsed["clan"], "CL0001")


if __name__ == "__main__":
    unittest.main()
