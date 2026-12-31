import csv
from contextlib import contextmanager
import json
import shutil
import unittest
import uuid
from pathlib import Path

from protein_audit.campaign_manifest import (
    enrich_campaign_csv,
    prepare_campaign_manifest,
    write_marginal_explanations,
)
from protein_audit.models import AuditConfig, SequenceRecord
from protein_audit.campaign import CampaignConfig
from protein_audit.screening import screen_fasta
from workdir import work_root


@contextmanager
def writable_directory():
    path = work_root() / f"campaign-manifest-test-{uuid.uuid4().hex}"
    path.mkdir(parents=True, exist_ok=True)
    try:
        yield path
    finally:
        # Tolerant, like every other teardown in the suite: a scratch directory
        # that outlives its test is untidy, but failing the test over it reports
        # a filesystem race as a defect in the code under test.
        shutil.rmtree(path, ignore_errors=True)


class CampaignManifestTests(unittest.TestCase):
    def test_streams_sources_and_resolves_per_backbone_parent(self):
        with writable_directory() as root:
            (root / "a.fasta").write_text(">x\nACDE\n", encoding="utf-8")
            (root / "b.fasta").write_text(">x\nACDF\n", encoding="utf-8")
            (root / "parent-a.fasta").write_text(">pa\nACDE\n", encoding="utf-8")
            (root / "parent-b.fasta").write_text(">pb\nACDF\n", encoding="utf-8")
            (root / "meta.csv").write_text(
                "sequence_id,docking_score,model\nx,-7.5,LigandMPNN\n", encoding="utf-8"
            )
            manifest = {
                "schema_version": "protein-audit-campaign-manifest/1.0",
                "backbones": {
                    "A": {"reference": "parent-a.fasta", "metadata": {"ligand_identity": "LIG"}},
                    "B": {"reference": "parent-b.fasta"},
                },
                "sources": [
                    {"id": "run-a", "fasta": "a.fasta", "backbone_id": "A", "candidate_metadata": "meta.csv"},
                    {"id": "run-b", "fasta": "b.fasta", "backbone_id": "B"},
                ],
            }
            path = root / "campaign.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            prepared = prepare_campaign_manifest(path, root / "out", base_config=AuditConfig())
            text = prepared.fasta.read_text(encoding="utf-8")
            self.assertIn(">run-a::x", text)
            self.assertIn(">run-b::x", text)
            _, parent = prepared.context_resolver(SequenceRecord("run-b::x", "ACDF"))
            self.assertEqual(parent.identifier, "pb")
            with prepared.provenance.open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            self.assertEqual(rows[0]["docking_score"], "-7.5")
            self.assertEqual(rows[0]["ligand_identity"], "LIG")

    def test_enrichment_and_explanation_outputs_are_traceable(self):
        with writable_directory() as root:
            provenance = root / "provenance.csv"
            provenance.write_text(
                "sequence_id,backbone_id,source_id\ns1,A,run-a\ns2,A,run-a\n", encoding="utf-8"
            )
            ranked = root / "ranked.csv"
            ranked.write_text(
                "sequence_id,campaign_rank,plate_selected,plate_role,selection_note,purchase_rationale,exclusion_reasons,maximum_identity_to_selected\n"
                "s1,1,1,ranked,distinct backbone,good,,0.2\n"
                "s2,2,0,,,good,,0.95\n",
                encoding="utf-8",
            )
            enrich_campaign_csv(ranked, provenance)
            explanations = root / "explanations.csv"
            write_marginal_explanations(ranked, explanations)
            self.assertIn("backbone_id", ranked.read_text(encoding="utf-8").splitlines()[0])
            self.assertIn("redundancy", explanations.read_text(encoding="utf-8"))

    def test_minimum_backbone_representation_is_applied_to_the_portfolio(self):
        with writable_directory() as root:
            fasta = root / "pool.fasta"
            fasta.write_text(
                ">a::one\nMKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPQAA\n"
                ">a::two\nMKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPQAT\n"
                ">b::one\nGKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPQAA\n"
                ">b::two\nGKTAYIAKQRQISFVKSHFSRQDILDLWIYHTQGYFPQAT\n",
                encoding="utf-8",
            )
            outcome = screen_fasta(
                fasta,
                root / "out",
                config=AuditConfig(),
                campaign_config=CampaignConfig(
                    plate_size=2, minimum_per_backbone=1,
                    maximum_high_findings=None, diversity_identity=1.0,
                    first_plate_planning="fixed",
                ),
                results_format="none",
                portfolio_resolver=lambda record: {
                    "campaign_source_id": record.identifier.split("::", 1)[0],
                    "campaign_backbone_id": record.identifier.split("::", 1)[0].upper(),
                },
            )
            manifest = json.loads(outcome["manifest"].read_text(encoding="utf-8"))
            self.assertEqual(manifest["campaign"]["selected_by_backbone"], {"A": 1, "B": 1})


if __name__ == "__main__":
    unittest.main()
