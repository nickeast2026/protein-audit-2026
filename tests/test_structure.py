import unittest

from protein_audit.models import SequenceRecord
from protein_audit.sequence import compare_sequences
from protein_audit.structure import build_structure_context, structure_evidence
from protein_audit.structure_fitness import (
    STRUCTURE_FEATURE_COUNT,
    predict_structure_mutation_fitness,
    structure_mutation_features,
)


PDB = """HEADER    EXAMPLE EXPERIMENTAL STRUCTURE
ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C
ATOM      2  CA  LYS A   2       3.000   0.000   0.000  1.00 21.00           C
ATOM      3  NZ  LYS A   2       4.000   0.000   0.000  1.00 21.00           N
ATOM      4  CA  ASP A   3       6.000   0.000   0.000  1.00 22.00           C
HETATM    5 ZN    ZN A 101       4.500   0.000   0.000  1.00 15.00          ZN
END
"""

MMCIF = """data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.auth_asym_id
_atom_site.auth_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.B_iso_or_equiv
ATOM 1 C CA . ALA A 1 ? 0.0 0.0 0.0 20.0
ATOM 2 C CA . LYS A 2 ? 3.0 0.0 0.0 21.0
ATOM 3 N NZ . LYS A 2 ? 4.0 0.0 0.0 21.0
ATOM 4 C CA . ASP A 3 ? 6.0 0.0 0.0 22.0
HETATM 5 ZN ZN . ZN A 101 ? 4.5 0.0 0.0 15.0
#
"""


class StructureTests(unittest.TestCase):
    def test_maps_chain_and_heteroatom_contacts(self):
        context = build_structure_context(PDB, "AKD", requested_chain="A", structure_kind="experimental")
        self.assertEqual(context["mapped_identity"], 1.0)
        contacts = context["reference_position_context"][2]["heteroatom_contacts"]
        self.assertEqual(contacts[0]["name"], "ZN")
        self.assertEqual(contacts[0]["role"], "ion_or_metal")
        self.assertLess(contacts[0]["distance_angstrom"], 1.0)
        self.assertEqual(context["reference_position_context"][2]["exposure_proxy"], "likely_exposed")
        self.assertIn("hydrophobic_fraction", context["reference_position_context"][2]["neighbor_composition_10a"])

    def test_structure_mutation_features_capture_microenvironment_and_ligand_role(self):
        context = build_structure_context(PDB, "AKD", requested_chain="A", structure_kind="experimental")
        features = structure_mutation_features("AKD", "AAD", context)
        self.assertEqual(len(features), STRUCTURE_FEATURE_COUNT)
        self.assertEqual(features[0], 1.0)
        self.assertEqual(features[33], 1.0)  # ion/metal contact fraction
        self.assertEqual(features[36], 1.0)  # any heteroatom contact fraction

    def test_interchain_contacts_are_mapped(self):
        multimer = PDB.replace(
            "END\n",
            "ATOM      6  CA  GLY B   1       3.000   2.000   0.000  1.00 20.00           C\nEND\n",
        )
        context = build_structure_context(
            multimer, "AKD", requested_chain="A", structure_kind="experimental"
        )
        residue = context["reference_position_context"][2]
        self.assertEqual(residue["interface_chains_8a"], ["B"])
        self.assertEqual(residue["interface_contact_count_8a"], 1)

    def test_low_structure_coverage_disables_every_endpoint_head(self):
        context = build_structure_context(
            PDB, "AKED", requested_chain="A", structure_kind="experimental"
        )
        prediction = predict_structure_mutation_fitness("AKED", "AAED", context)
        self.assertFalse(prediction["ranking_eligible"])
        self.assertTrue(any(
            "coverage is below 90%" in reason
            for reason in prediction["applicability_reasons"]
        ))
        self.assertTrue(prediction["endpoint_heads"])
        self.assertTrue(all(
            not head["ranking_eligible"]
            for head in prediction["endpoint_heads"].values()
        ))

    def test_reports_unresolved_target_positions(self):
        context = build_structure_context(PDB, "AKED", requested_chain="A", structure_kind="experimental")
        self.assertEqual(len(context["unresolved_target_positions"]), 1)
        self.assertEqual(context["unresolved_target_ranges"][0]["start"], context["unresolved_target_positions"][0])

    def test_mmcif_atom_site_mapping_and_ligand_contact(self):
        context = build_structure_context(MMCIF, "AKD", requested_chain="A", structure_kind="experimental")
        self.assertEqual(context["mapped_identity"], 1.0)
        self.assertEqual(context["reference_position_context"][2]["heteroatom_contacts"][0]["name"], "ZN")

    def test_mutated_contact_is_reported_without_claiming_loss(self):
        reference = SequenceRecord("parent", "AKD")
        candidate = SequenceRecord("design", "AAD")
        metrics, annotations, findings, _context = structure_evidence(
            candidate,
            reference,
            compare_sequences(reference.sequence, candidate.sequence),
            structure_path=None,
            structure_data=PDB,
            structure_kind="experimental",
            structure_chain="A",
        )
        self.assertEqual(metrics[0].metric_id, "local_structure_context")
        self.assertEqual(annotations[0].annotation_id, "structure.mutated_heteroatom_contact")
        self.assertIn("Review ligand identity", findings[0].description)


if __name__ == "__main__":
    unittest.main()
