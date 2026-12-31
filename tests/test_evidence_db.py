import csv
import json
import sqlite3
import shutil
import unittest
import zipfile
from pathlib import Path

from protein_audit.evidence_db import (
    database_stats,
    experimental_evidence_metric,
    import_brenda_json,
    import_esol_tables,
    import_measurements_csv,
    import_proteingym_csv,
    import_sabio_tsv,
    import_uniprot_dataset,
    initialize_evidence_database,
)
from protein_audit.models import MetricResult, SequenceRecord
from workdir import work_root


class EvidenceDatabaseTests(unittest.TestCase):
    def setUp(self):
        self.root = work_root() / "test-evidence-db"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)
        self.database_path = self.root / "evidence.sqlite3"
        self.database = sqlite3.connect(self.database_path)
        self.addCleanup(self.database.close)
        initialize_evidence_database(self.database)

    def _seed_uniprot(self):
        fasta = self.root / "seed.fasta"
        fasta.write_text(">sp|P00001|TEST_ECOLI Test GN=thrB OX=83333\nACDEFGHIKL\n", encoding="utf-8")
        annotations = self.root / "seed.tsv"
        annotations.write_text(
            "Entry\tProtein names\tSubcellular location [CC]\tPfam\n"
            "P00001\tTest enzyme\tCytoplasm\tPF00001;\n", encoding="utf-8",
        )
        import_uniprot_dataset(self.database, fasta, annotations, source_id="uniprot_seed")

    def test_exact_esol_measurements_and_family_context_remain_distinct(self):
        fasta = self.root / "ecoli.fasta"
        fasta.write_text(">sp|P00001|TEST_ECOLI Test GN=thrB\nACDEFGHIKL\n", encoding="utf-8")
        annotations = self.root / "ecoli.tsv"
        annotations.write_text(
            "Entry\tProtein names\tSubcellular location [CC]\tPfam\n"
            "P00001\tTest enzyme\tCytoplasm\tPF00001;\n",
            encoding="utf-8",
        )
        import_uniprot_dataset(
            self.database, fasta, annotations, source_id="uniprot_test"
        )
        quant = self.root / "quant.tab"
        columns = [
            "JW_ID", "Locustag K-12", "Locustag MG1655", "Gene name K-12",
            "Locus name K-12", "Synonyms of locus names K-12", "Solubility(%)",
            "yield_new(uM)", "yield_new(ug/ml)", "Gene product description", "Cell location",
        ]
        with quant.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
            writer.writeheader()
            writer.writerow({
                "JW_ID": "JWTEST", "Locustag MG1655": "b9999", "Gene name K-12": "thrB",
                "Locus name K-12": "thrB", "Solubility(%)": "32", "yield_new(uM)": "2.3",
                "yield_new(ug/ml)": "78", "Gene product description": "test", "Cell location": "Cytoplasmic",
            })
        outcome = import_esol_tables(self.database, quant)
        self.assertEqual(outcome, {"mapped_records": 1, "unmapped_records": 0, "measurements": 3})
        self.database.close()

        exact = experimental_evidence_metric(
            SequenceRecord("query", "ACDEFGHIKL"), [], str(self.database_path)
        )
        self.assertEqual(exact.value["status"], "exact_sequence")
        self.assertEqual(exact.value["exact_measurement_count"], 3)

        pfam_metric = MetricResult(
            "pfam_domain_analysis", "Pfam", {"accepted_hits": [{"accession": "PF00001.9"}]},
            None, "test", "test", "test",
        )
        family = experimental_evidence_metric(
            SequenceRecord("novel", "VVVVAAAADD"), [pfam_metric], str(self.database_path)
        )
        self.assertEqual(family.value["status"], "family_context")
        self.assertEqual(family.value["exact_measurement_count"], 0)
        self.assertEqual(family.value["family_measurement_count"], 3)

    def test_generic_long_form_import(self):
        source = self.root / "measurements.csv"
        source.write_text(
            "source_record_id,sequence,property_type,value,unit,assay_system,expression_host,pfam_accessions,condition_buffer\n"
            "paper-1,ACDEFGHIKL,specific_activity,4.2,U/mg,purified enzyme assay,E. coli,PF00001,HEPES\n",
            encoding="utf-8",
        )
        result = import_measurements_csv(
            self.database, source, source_id="paper", title="Paper", url="https://example.test",
            license_text="user supplied", citation="Example et al.",
        )
        self.assertEqual(result["measurements_imported"], 1)
        self.assertEqual(database_stats(self.database)["measurements"], 1)

    def test_brenda_sabio_and_proteingym_local_importers(self):
        self._seed_uniprot()
        brenda = self.root / "brenda.json.zip"
        brenda_payload = json.dumps({
            "release": "2026.1", "version": "2.0.0", "data": {
                "1.1.1.1": {
                    "name": "test enzyme",
                    "proteins": {"1": [{"source": "uniprot", "accessions": ["P00001"]}]},
                    "turnover_number": [{"value": 12.5, "proteins": ["1"], "substrate": "X"}],
                }
            },
        })
        with zipfile.ZipFile(brenda, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("brenda_2026_1.json", brenda_payload)
        brenda_result = import_brenda_json(self.database, brenda)
        self.assertEqual(brenda_result["measurements_imported"], 1)

        sabio = self.root / "sabio.tsv"
        sabio.write_text(
            "EntryID\tUniprotID\tECNumber\tParameter Type\tParameter Start Value\tParameter Unit\n"
            "K1\tP00001\t1.1.1.1\tKm\t0.25\tmM\n", encoding="utf-8",
        )
        sabio_result = import_sabio_tsv(self.database, sabio)
        self.assertEqual(sabio_result["measurements_imported"], 1)

        gym = self.root / "gym.csv"
        gym.write_text(
            "mutant,mutated_sequence,DMS_score,DMS_score_bin\n"
            "A1V,VVVVAAAADD,1.2,1\n", encoding="utf-8",
        )
        gym_result = import_proteingym_csv(
            self.database, gym, assay_id="TEST_DMS", citation="Test assay"
        )
        self.assertEqual(gym_result["measurements_imported"], 1)
        stats = database_stats(self.database)
        self.assertEqual(stats["measurements"], 3)
        self.assertEqual(stats["measurement_types"]["turnover_number"], 1)
        pfam_metric = MetricResult(
            "pfam_domain_analysis", "Pfam", {"accepted_hits": [{"accession": "PF00001"}]},
            None, "test", "test", "test",
        )
        family = experimental_evidence_metric(
            SequenceRecord("novel", "VVVVAAAADD"), [pfam_metric], str(self.database_path)
        )
        turnover = next(
            row for row in family.value["family_context_summaries"]
            if row["property_type"] == "turnover_number"
        )
        self.assertEqual(turnover["condition_context"]["ec_number"], "1.1.1.1")
        self.assertEqual(turnover["condition_context"]["substrate_or_ligand"], "X")
        self.assertEqual(turnover["median"], 12.5)


if __name__ == "__main__":
    unittest.main()
