import csv
import json
import shutil
import sqlite3
import unittest

from protein_audit.calibration import build_outcome_calibration
from protein_audit.campaign import CampaignConfig, add_candidate, initialize_candidate_table, rank_and_select_campaign
from protein_audit.families import assign_sequence_families
from protein_audit.plate_outcomes import import_plate_outcomes, parse_endpoint_spec
from workdir import work_root


def _summary(score: float) -> dict[str, object]:
    return {
        "protein_sol_score": score,
        "function_confidence": "no_call",
        "function_status": "insufficient_evidence",
        "high_findings": 0,
        "medium_findings": 0,
        "low_findings": 0,
        "stability_status": "out_of_domain",
    }


class FamilyPlateTests(unittest.TestCase):
    def setUp(self):
        self.root = work_root() / f"test-family-plate-{self._testMethodName}"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def _database(self) -> sqlite3.Connection:
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        return database

    def test_related_mutants_share_sequence_family_and_unrelated_sequences_do_not(self):
        database = self._database()
        parent = "ACDEFGHIKLMNPQRSTVWY" * 3
        sequences = [
            ("parent", parent),
            ("mutant1", parent[:12] + "Y" + parent[13:]),
            ("mutant2", parent[:41] + "A" + parent[42:]),
            ("other", "Y" * 60),
        ]
        for number, (identifier, sequence) in enumerate(sequences, start=1):
            add_candidate(
                database, sequence_number=number, sequence_id=identifier,
                sequence=sequence, description="", summary=_summary(1.0 - number / 10),
            )
        stats = assign_sequence_families(database, identity_threshold=0.80)
        assignments = {
            row[0]: row[1]
            for row in database.execute(
                "SELECT sequence_id, sequence_family_id FROM sequence_family_assignments"
            )
        }
        self.assertEqual(assignments["parent"], assignments["mutant1"])
        self.assertEqual(assignments["parent"], assignments["mutant2"])
        self.assertNotEqual(assignments["parent"], assignments["other"])
        self.assertEqual(stats["family_count"], 2)

    def test_family_aware_allocator_reserves_new_family_representatives(self):
        database = self._database()
        parent = "ACDEFGHIKLMNPQRSTVWY" * 3
        rows = [
            ("a0", parent, 0.99),
            ("a1", parent[:10] + "Y" + parent[11:], 0.98),
            ("a2", parent[:30] + "A" + parent[31:], 0.97),
            ("b0", "Y" * 60, 0.70),
            ("c0", "G" * 60, 0.60),
        ]
        for number, (identifier, sequence, score) in enumerate(rows, start=1):
            add_candidate(
                database, sequence_number=number, sequence_id=identifier,
                sequence=sequence, description="", summary=_summary(score),
            )
        outcome = rank_and_select_campaign(
            database, self.root,
            CampaignConfig(
                plate_size=4, family_diversity_slots=2, family_identity=0.80,
                maximum_per_sequence_family=2, diversity_identity=1.0,
                maximum_high_findings=None,
            ),
        )
        with outcome["plate"].open(encoding="utf-8", newline="") as handle:
            plate = list(csv.DictReader(handle))
        self.assertEqual(len(plate), 4)
        self.assertEqual(sum(row["plate_role"] == "family-diversity" for row in plate), 2)
        self.assertGreaterEqual(len({row["sequence_family_id"] for row in plate}), 3)
        self.assertTrue(outcome["family_summary"].is_file())
        self.assertEqual(outcome["family_diversity_selected_count"], 2)

    def test_replicated_plate_outcomes_remain_separate_and_aggregate(self):
        summary = self.root / "summary.csv"
        with summary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sequence_id", "sequence_family_id"])
            writer.writeheader()
            writer.writerows([
                {"sequence_id": "a", "sequence_family_id": "SF-A"},
                {"sequence_id": "b", "sequence_family_id": "SF-B"},
            ])
        raw = self.root / "raw.csv"
        with raw.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["sequence_id", "replicate", "soluble_yield", "activity"]
            )
            writer.writeheader()
            writer.writerows([
                {"sequence_id": "a", "replicate": 1, "soluble_yield": 2, "activity": 10},
                {"sequence_id": "a", "replicate": 2, "soluble_yield": 4, "activity": 14},
                {"sequence_id": "b", "replicate": 1, "soluble_yield": 1, "activity": 7},
            ])
        outcome = import_plate_outcomes(
            raw, summary, self.root / "imported",
            endpoints=[parse_endpoint_spec("soluble_yield:max:mg/mL"), parse_endpoint_spec("activity:max:U/mg")],
            context="E. coli BL21; 18 C; matched purification and activity assay",
        )
        with outcome["csv"].open(encoding="utf-8", newline="") as handle:
            rows = {row["sequence_id"]: row for row in csv.DictReader(handle)}
        self.assertEqual(float(rows["a"]["soluble_yield"]), 3.0)
        self.assertEqual(int(rows["a"]["soluble_yield_replicate_count"]), 2)
        payload = json.loads(outcome["json"].read_text(encoding="utf-8"))
        self.assertEqual(set(payload["endpoints"]), {"soluble_yield", "activity"})
        self.assertEqual(payload["family_count"], 2)

    def test_outcome_calibration_reports_leave_family_out_validation(self):
        summary, outcomes = self.root / "summary.csv", self.root / "outcomes.csv"
        with summary.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(
                handle, fieldnames=["sequence_id", "sequence_family_id", "protein_sol_score"]
            )
            writer.writeheader()
            for index in range(40):
                writer.writerow({
                    "sequence_id": f"s{index}",
                    "sequence_family_id": f"SF-{index // 10}",
                    "protein_sol_score": index / 40,
                })
        with outcomes.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sequence_id", "soluble_yield"])
            writer.writeheader()
            for index in range(40):
                writer.writerow({"sequence_id": f"s{index}", "soluble_yield": index + 1})
        calibration = build_outcome_calibration(
            summary, outcomes, predictor="protein_sol_score", outcome="soluble_yield",
            direction="max", context="one matched E. coli assay",
        )
        validation = calibration["family_disjoint_validation"]
        self.assertEqual(validation["status"], "leave_sequence_family_out")
        self.assertEqual(validation["family_count"], 4)
        self.assertGreater(validation["evaluated_observation_count"], 0)


if __name__ == "__main__":
    unittest.main()
