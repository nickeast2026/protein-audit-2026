import unittest

from protein_audit.analysis import analyze_records
from protein_audit.annotations import annotate_construct
from protein_audit.models import SequenceRecord


class AnnotationTests(unittest.TestCase):
    def test_polyhistidine_is_annotated_and_not_reported_as_homopolymer(self):
        result = analyze_records([SequenceRecord("tagged", "MHHHHHHACDEFG")])[0]
        self.assertIn("construct.polyhistidine_tag", {item.annotation_id for item in result.annotations})
        self.assertNotIn("sequence.homopolymer", {item.rule_id for item in result.findings})

    def test_exact_tags_and_engineered_protease_sites(self):
        sequence = "MDYKDDDDKGGGGSENLYFQGWSHPQFEK"
        identifiers = {item.annotation_id for item in annotate_construct(sequence)}
        self.assertIn("construct.flag_tag", identifiers)
        self.assertIn("construct.gly_ser_linker", identifiers)
        self.assertIn("construct.tev_site", identifiers)
        self.assertIn("construct.strep_ii", identifiers)

    def test_tetracysteine_fluorophore_tag(self):
        annotations = annotate_construct("MACCPGCCG")
        self.assertIn("fluorophore.tetracysteine", {item.annotation_id for item in annotations})

    def test_contextual_gfp_chromophore_candidate(self):
        residues = ["A"] * 238
        residues[64:67] = list("SYG")
        residues[95] = "R"
        residues[221] = "E"
        annotations = annotate_construct("".join(residues))
        gfp = [item for item in annotations if item.annotation_id == "fluorophore.gfp_like_chromophore"]
        self.assertEqual(len(gfp), 1)
        self.assertEqual((gfp[0].start, gfp[0].end), (65, 67))


if __name__ == "__main__":
    unittest.main()
