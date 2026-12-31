import csv
import shutil
import sqlite3
import unittest
from itertools import product
from pathlib import Path

from protein_audit.campaign_model import apply_campaign_model, train_campaign_model
from protein_audit.campaign import CampaignConfig, add_candidate, initialize_candidate_table, rank_and_select_campaign
from workdir import work_root


class CampaignModelTests(unittest.TestCase):
    def setUp(self):
        self.root = work_root() / f"test-campaign-model-{self._testMethodName}"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def test_trains_on_supplied_splits_and_abstains_outside_campaign(self):
        root = self.root
        if True:
            source = root / "landscape.csv"
            rows = []
            residues = "ACDEG"
            for index, choices in enumerate(product(residues, repeat=3)):
                sequence = list("A" * 30)
                sequence[4], sequence[11], sequence[20] = choices
                target = (
                    1.0
                    + {"A": 0.0, "C": 0.3, "D": -0.2, "E": 0.6, "G": 0.1}[choices[0]]
                    + {"A": 0.0, "C": -0.1, "D": 0.5, "E": 0.2, "G": -0.4}[choices[1]]
                    + {"A": 0.0, "C": 0.4, "D": 0.1, "E": -0.3, "G": 0.7}[choices[2]]
                    + (0.5 if choices[0] == "E" and choices[2] == "G" else 0.0)
                )
                role = "test" if index % 5 == 0 else "train"
                validation = role == "train" and index % 7 == 0
                rows.append({
                    "sequence": "".join(sequence), "activity": target,
                    "set": role, "validation": validation,
                })
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            model_path = root / "model.json"
            model = train_campaign_model(
                source, model_path, sequence_column="sequence", outcome_column="activity",
                direction="max", context="synthetic same-assay unit test",
            )
            self.assertEqual(model["split_counts"]["test"], 25)
            self.assertGreater(model["held_out_test_metrics"]["spearman"], 0.75)
            candidate = list("A" * 30)
            candidate[4], candidate[11], candidate[20] = "E", "D", "G"
            prediction = apply_campaign_model("".join(candidate), str(model_path))
            self.assertEqual(prediction["status"], "same_campaign_sequence_model_estimate")
            self.assertIsNotNone(prediction["score"])
            outside = apply_campaign_model("A" * 31, str(model_path))
            self.assertEqual(outside["status"], "out_of_campaign_sequence_length")

            database = sqlite3.connect(":memory:")
            self.addCleanup(database.close)
            initialize_candidate_table(database)
            for number, sequence in enumerate((row["sequence"] for row in rows if row["set"] == "test"), start=1):
                prediction = apply_campaign_model(sequence, str(model_path))
                add_candidate(
                    database, sequence_number=number, sequence_id=f"candidate_{number}",
                    sequence=sequence, description="",
                    summary={
                        "protein_sol_score": 0.5, "function_confidence": "insufficient",
                        "function_status": "insufficient_evidence", "high_findings": 0,
                        "medium_findings": 0, "low_findings": 0,
                        "stability_status": "out_of_domain",
                        "calibrated_outcome_status": prediction["status"],
                        "calibrated_outcome_score": prediction.get("score"),
                    },
                )
            outcome = rank_and_select_campaign(
                database, root,
                CampaignConfig(
                    rank_profile="learned-outcome", plate_size=4,
                    diversity_identity=0.90, maximum_per_sequence_family=1,
                    sequence_outcome_model_path=str(model_path),
                ),
            )
            self.assertEqual(outcome["selected_count"], 4)
            self.assertEqual(outcome["effective_maximum_per_sequence_family"], 4)
            self.assertIn("mutations", outcome["diversity_comparison_policy"])

    def test_rejects_mixed_length_training_collection(self):
        root = self.root
        if True:
            source = root / "mixed.csv"
            with source.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=["sequence", "target"])
                writer.writeheader()
                for index in range(40):
                    writer.writerow({"sequence": "A" * (30 + index % 2), "target": index})
            with self.assertRaisesRegex(ValueError, "fixed-length variant landscape"):
                train_campaign_model(
                    source, root / "model.json", sequence_column="sequence",
                    outcome_column="target", direction="max", context="test context",
                )

    def test_trains_directly_from_plate_outcomes_and_fasta(self):
        outcomes = self.root / "plate-outcomes.csv"
        fasta = self.root / "plate-96.fasta"
        with outcomes.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sequence_id", "specific_activity"])
            writer.writeheader()
            for index in range(40):
                writer.writerow({
                    "sequence_id": f"variant_{index}",
                    "specific_activity": 1.0 + (index % 7) * 0.2,
                })
        with fasta.open("w", encoding="utf-8", newline="") as handle:
            for index in range(40):
                sequence = list("A" * 30)
                sequence[4] = "CDEFGHIK"[index % 8]
                sequence[11] = "LMNPQRST"[(index // 8) % 8]
                handle.write(f">variant_{index}\n{''.join(sequence)}\n")
        model = train_campaign_model(
            outcomes, self.root / "plate-model.json",
            sequence_column="sequence", sequence_id_column="sequence_id",
            fasta_path=fasta, outcome_column="specific_activity", direction="max",
            context="same construct, host and plate activity protocol",
        )
        self.assertEqual(model["split_counts"]["training"], 40)
        self.assertEqual(model["source"]["fasta"]["name"], "plate-96.fasta")
        self.assertEqual(model["validation_status"], "unavailable_resubstitution_only")
        self.assertIn("optimistic resubstitution", model["claim_limit"])


if __name__ == "__main__":
    unittest.main()
