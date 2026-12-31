import csv
import shutil
import sqlite3
import unittest
from pathlib import Path

from protein_audit.campaign import (
    CampaignConfig,
    add_candidate,
    initialize_candidate_table,
    rank_and_select_campaign,
)
from workdir import work_root


class FirstPlateTests(unittest.TestCase):
    def setUp(self):
        self.root = work_root() / f"test-first-plate-{self._testMethodName}"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    @staticmethod
    def _summary(score: float = 0.5, trained_score=None):
        return {
            "protein_sol_score": score,
            "trained_prescreen_status": (
                "rankable_prediction" if trained_score is not None else "not_configured"
            ),
            "trained_prescreen_score": trained_score,
            "trained_prescreen_support": "high" if trained_score is not None else None,
            "function_confidence": "insufficient",
            "function_status": "insufficient_evidence",
            "domain_architecture_status": "not_assessed",
            "high_findings": 0,
            "medium_findings": 0,
            "low_findings": 0,
        }

    def test_fixed_construct_first_plate_uses_metadata_and_mutation_space(self):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        rows = []
        residues = "CDEFGHIKLMNPQRSTVWY"
        for index in range(40):
            sequence = list("A" * 40)
            sequence[5 + index % 4] = residues[index % len(residues)]
            sequence[20 + index % 5] = residues[(index * 3) % len(residues)]
            identifier = f"variant_{index:02d}"
            add_candidate(
                database, sequence_number=index + 1, sequence_id=identifier,
                sequence="".join(sequence), description="", summary=self._summary(index / 40),
            )
            rows.append({
                "sequence_id": identifier,
                "design_plddt": 99 - index,
                "backbone_rmsd": 0.2 + index / 20,
            })
        metadata = self.root / "design-scores.csv"
        with metadata.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        outcome = rank_and_select_campaign(
            database, self.root,
            CampaignConfig(
                rank_profile="first-plate", plate_size=8,
                family_diversity_slots=2, uncertainty_slots=2,
                maximum_per_sequence_family=1,
                candidate_metadata_path=str(metadata),
                first_plate_objectives=(("design_plddt", "max"), ("backbone_rmsd", "min")),
            ),
        )
        self.assertTrue(outcome["first_plate_method"]["fixed_construct_detected"])
        self.assertIn("mutation", outcome["diversity_comparison_policy"])
        self.assertEqual(outcome["selected_count"], 8)
        self.assertEqual(outcome["effective_maximum_per_sequence_family"], 8)
        self.assertEqual(outcome["coverage_learning_selected_count"], 2)
        self.assertTrue(Path(outcome["first_plate_scorecard"]).is_file())
        with (self.root / "ranked.csv").open(encoding="utf-8", newline="") as handle:
            ranked = list(csv.DictReader(handle))
        self.assertEqual(ranked[0]["sequence_id"], "variant_00")
        self.assertEqual(float(ranked[0]["first_plate_metadata_score"]), 1.0)

    def test_unrelated_same_length_sequences_do_not_get_mutation_campaign_treatment(self):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        alphabet = "ACDEFGHIKLMNPQRSTVWY"
        for index in range(30):
            sequence = "".join(alphabet[(index * 7 + position * 11) % 20] for position in range(60))
            add_candidate(
                database, sequence_number=index + 1, sequence_id=f"de_novo_{index}",
                sequence=sequence, description="", summary=self._summary(),
            )
        outcome = rank_and_select_campaign(
            database, self.root, CampaignConfig(rank_profile="first-plate", plate_size=6)
        )
        self.assertFalse(outcome["first_plate_method"]["fixed_construct_detected"])
        self.assertIn("whole-sequence", outcome["first_plate_method"]["policy"])

    def test_mixed_mutation_families_fill_in_family_mutation_space(self):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        residues = "CDEFGHIKLMNPQRSTVWY"
        number = 0
        for family_number, parent in enumerate(("A" * 45, "V" * 45), start=1):
            for variant in range(12):
                number += 1
                sequence = list(parent)
                sequence[5 + variant % 5] = residues[variant]
                add_candidate(
                    database, sequence_number=number,
                    sequence_id=f"family_{family_number}_variant_{variant}",
                    sequence="".join(sequence), description="",
                    summary=self._summary(1.0 - variant / 20),
                )
        outcome = rank_and_select_campaign(
            database, self.root,
            CampaignConfig(
                rank_profile="first-plate", plate_size=8,
                family_diversity_slots=2, uncertainty_slots=2,
                maximum_per_sequence_family=6,
            ),
        )
        self.assertFalse(outcome["first_plate_method"]["fixed_construct_detected"])
        self.assertEqual(outcome["first_plate_method"]["detected_mutation_family_count"], 2)
        self.assertEqual(outcome["selected_count"], 8)
        self.assertIn("within", outcome["diversity_comparison_policy"])

    def test_fixed_construct_plausibility_precedes_generic_solubility_prior(self):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        for index in range(30):
            sequence = list("A" * 40)
            conservative = index % 2 == 0
            sequence[5 + index] = "S" if conservative else "W"
            add_candidate(
                database, sequence_number=index + 1, sequence_id=f"variant_{index:02d}",
                sequence="".join(sequence), description="",
                summary=self._summary(
                    score=0.1 if conservative else 0.9,
                    trained_score=0.1 if conservative else 0.9,
                ),
            )
        outcome = rank_and_select_campaign(
            database, self.root,
            CampaignConfig(rank_profile="first-plate", plate_size=1),
        )
        self.assertTrue(outcome["first_plate_method"]["fixed_construct_detected"])
        with (self.root / "ranked.csv").open(encoding="utf-8", newline="") as handle:
            ranked = list(csv.DictReader(handle))
        self.assertEqual(ranked[0]["sequence_id"], "variant_00")
        self.assertEqual(ranked[0]["trained_prescreen_score"], "0.1")

    def test_expression_goal_prioritizes_supported_solubility_prescreen(self):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        for index in range(30):
            sequence = list("A" * 40)
            conservative = index % 2 == 0
            sequence[5 + index] = "S" if conservative else "W"
            add_candidate(
                database, sequence_number=index + 1, sequence_id=f"variant_{index:02d}",
                sequence="".join(sequence), description="",
                summary=self._summary(
                    score=0.1 if conservative else 0.9,
                    trained_score=0.1 if conservative else 0.9,
                ),
            )
        outcome = rank_and_select_campaign(
            database, self.root,
            CampaignConfig(
                rank_profile="first-plate", first_plate_goal="expression", plate_size=1
            ),
        )
        self.assertEqual(outcome["first_plate_plan"]["goal"], "expression")
        self.assertTrue(Path(outcome["first_plate_plan_path"]).is_file())
        summary_text = Path(outcome["first_plate_plan_summary_path"]).read_text(encoding="utf-8")
        self.assertIn("**Goal:** expression", summary_text)
        self.assertIn("## Evidence priority", summary_text)
        with (self.root / "ranked.csv").open(encoding="utf-8", newline="") as handle:
            ranked = list(csv.DictReader(handle))
        self.assertEqual(ranked[0]["sequence_id"], "variant_01")
        self.assertEqual(ranked[0]["trained_prescreen_score"], "0.9")

    def test_every_declared_goal_executes_and_records_its_evidence_order(self):
        goals = (
            "balanced", "activity", "expression", "folding-stability",
            "function-preservation", "binding",
        )
        precedences = set()
        for goal in goals:
            destination = self.root / goal
            destination.mkdir(exist_ok=True)
            database = sqlite3.connect(":memory:")
            self.addCleanup(database.close)
            initialize_candidate_table(database)
            for index, sequence in enumerate(("A" * 40, "V" * 40, "L" * 40), start=1):
                add_candidate(
                    database, sequence_number=index, sequence_id=f"{goal}_{index}",
                    sequence=sequence, description="", summary=self._summary(index / 3),
                )
            outcome = rank_and_select_campaign(
                database, destination,
                CampaignConfig(first_plate_goal=goal, plate_size=1),
            )
            plan = outcome["first_plate_plan"]
            self.assertEqual(plan["goal"], goal)
            self.assertEqual(outcome["selected_count"], 1)
            precedences.add(tuple(plan["ranking"]["evidence_precedence"]))
        self.assertEqual(len(precedences), len(goals))


if __name__ == "__main__":
    unittest.main()
