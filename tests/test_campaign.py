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


def summary(score: float, *, high: int = 0) -> dict[str, object]:
    return {
        "review_status": "test",
        "protein_sol_score": score,
        "function_confidence": "insufficient",
        "function_status": "insufficient_evidence",
        "signal_peptide_like": False,
        "high_findings": high,
        "medium_findings": 0,
        "low_findings": 0,
    }


class CampaignTests(unittest.TestCase):
    def test_folding_first_plate_uses_release_gated_structure_score(self):
        directory = work_root() / "test-structure-aware-ranking"
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        for number, (identifier, sequence, score) in enumerate([
            ("lower", "ACDEFGHIKL", 0.15),
            ("higher", "VVVVAAAADD", 0.85),
        ], start=1):
            add_candidate(
                database, sequence_number=number, sequence_id=identifier,
                sequence=sequence, description="", summary={
                    **summary(0.5),
                    "structure_fitness_status": "rankable_prediction",
                    "structure_fitness_stability_score": score,
                    "structure_fitness_rank_score": score,
                    "structure_kind": "experimental",
                    "structure_mapped_coverage": 1.0,
                },
            )
        outcome = rank_and_select_campaign(
            database, directory,
            CampaignConfig(first_plate_goal="folding-stability", plate_size=2),
        )
        with outcome["ranked"].open(encoding="utf-8", newline="") as handle:
            ranked = list(csv.DictReader(handle))
        self.assertEqual([row["sequence_id"] for row in ranked], ["higher", "lower"])
        self.assertEqual(ranked[0]["structure_kind"], "experimental")
        self.assertEqual(ranked[0]["structure_fitness_stability_score"], "0.85")
        with outcome["plate"].open(encoding="utf-8", newline="") as handle:
            plate = list(csv.DictReader(handle))
        self.assertEqual(plate[0]["structure_kind"], "experimental")
        self.assertEqual(plate[0]["structure_fitness_stability_score"], "0.85")

    def test_mutation_stability_profile_uses_release_gated_empirical_percentile(self):
        directory = work_root() / "test-empirical-mutation-stability-ranking"
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        for number, (identifier, sequence, score) in enumerate([
            ("lower", "ACDEFGHIKL", 0.20),
            ("higher", "VVVVAAAADD", 0.85),
        ], start=1):
            add_candidate(
                database, sequence_number=number, sequence_id=identifier,
                sequence=sequence, description="", summary={
                    **summary(0.5), "variant_class": "substitution_variant",
                    "mutation_stability_status": "rankable_prediction",
                    "mutation_stabilizing_score": score,
                    "mutation_stability_effect": "uncertain",
                },
            )
        outcome = rank_and_select_campaign(
            database, directory,
            CampaignConfig(rank_profile="mutation-stability", plate_size=2),
        )
        with outcome["ranked"].open(encoding="utf-8", newline="") as handle:
            ranked = list(csv.DictReader(handle))
        self.assertEqual([row["sequence_id"] for row in ranked], ["higher", "lower"])

    def test_mutation_profile_prefers_beneficial_over_deleterious_parent_effect(self):
        directory = work_root() / "test-mutation-effect-ranking"
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        candidates = [
            ("beneficial", "ACDEFGHIKL", {
                **summary(0.40), "variant_class": "substitution_variant",
                "measured_beneficial_effect_count": 1,
                "measured_activity_log2_fold_change": 1.0,
            }),
            ("deleterious", "VVVVAAAADD", {
                **summary(0.99), "variant_class": "substitution_variant",
                "measured_deleterious_effect_count": 1,
                "measured_activity_log2_fold_change": -1.0,
            }),
        ]
        for number, (identifier, sequence, values) in enumerate(candidates, start=1):
            add_candidate(database, sequence_number=number, sequence_id=identifier,
                          sequence=sequence, description="", summary=values)
        outcome = rank_and_select_campaign(
            database, directory, CampaignConfig(rank_profile="mutation-improvement", plate_size=2)
        )
        with outcome["ranked"].open(encoding="utf-8", newline="") as handle:
            ranked = list(csv.DictReader(handle))
        self.assertEqual([row["sequence_id"] for row in ranked], ["beneficial", "deleterious"])

    def test_exact_measured_yield_precedes_sequence_only_solubility_score(self):
        directory = work_root() / "test-campaign-experimental-priority"
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        measured_low = {
            **summary(0.99), "experimental_evidence_status": "exact_sequence",
            "exact_measurement_count": 3, "exact_soluble_yield_um": 1.0,
            "exact_soluble_fraction_percent": 20.0,
        }
        measured_high = {
            **summary(0.20), "experimental_evidence_status": "exact_sequence",
            "exact_measurement_count": 3, "exact_soluble_yield_um": 9.0,
            "exact_soluble_fraction_percent": 80.0,
        }
        for number, (identifier, sequence, values) in enumerate([
            ("low", "ACDEFGHIKL", measured_low),
            ("high", "VVVVAAAADD", measured_high),
        ], start=1):
            add_candidate(database, sequence_number=number, sequence_id=identifier,
                          sequence=sequence, description="", summary=values)
        outcome = rank_and_select_campaign(database, directory, CampaignConfig(plate_size=2))
        with outcome["ranked"].open(encoding="utf-8", newline="") as handle:
            ranked = list(csv.DictReader(handle))
        self.assertEqual([row["sequence_id"] for row in ranked], ["high", "low"])

    def test_diversity_gate_short_fills_by_default(self):
        directory = work_root() / "test-campaign-diversity-shortfall"
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        for number, (identifier, sequence) in enumerate(
            [("first", "ACDEFGHIKL"), ("near", "ACDEFGHIKM")], start=1
        ):
            add_candidate(
                database,
                sequence_number=number,
                sequence_id=identifier,
                sequence=sequence,
                description="",
                summary=summary(0.90),
            )
        outcome = rank_and_select_campaign(
            database,
            directory,
            CampaignConfig(rank_profile="balanced", plate_size=2, diversity_identity=0.90),
        )
        self.assertEqual(outcome["selected_count"], 1)
        self.assertEqual(outcome["shortfall"], 1)
        self.assertEqual(outcome["diversity_relaxed_count"], 0)

    def test_rank_duplicate_gate_diversity_and_plate_layout(self):
        directory = work_root() / "test-campaign-ranking"
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        entries = [
            ("best", "ACDEFGHIKL", summary(0.95)),
            ("duplicate", "ACDEFGHIKL", summary(0.90)),
            ("near", "ACDEFGHIKM", summary(0.85)),
            ("diverse", "VVVVAAAADD", summary(0.80)),
            ("excluded", "GGGGCCCCYY", summary(1.00, high=1)),
        ]
        for number, (identifier, sequence, values) in enumerate(entries, start=1):
            add_candidate(
                database,
                sequence_number=number,
                sequence_id=identifier,
                sequence=sequence,
                description=f"description for {identifier}",
                summary=values,
            )
        outcome = rank_and_select_campaign(
            database,
            Path(directory),
            CampaignConfig(
                rank_profile="developability",
                plate_size=3,
                diversity_identity=0.90,
                relax_diversity_to_fill=True,
            ),
        )
        self.assertEqual(outcome["selected_count"], 3)
        self.assertEqual(outcome["exact_duplicate_count"], 1)
        self.assertEqual(outcome["diversity_relaxed_count"], 1)
        with outcome["plate"].open(encoding="utf-8", newline="") as handle:
            plate = list(csv.DictReader(handle))
        self.assertEqual([row["well"] for row in plate], ["A1", "A2", "A3"])
        self.assertEqual([row["sequence_id"] for row in plate], ["best", "diverse", "near"])
        self.assertEqual(plate[0]["description"], "description for best")
        with outcome["ranked"].open(encoding="utf-8", newline="") as handle:
            ranked = {row["sequence_id"]: row for row in csv.DictReader(handle)}
        self.assertEqual(ranked["duplicate"]["exact_duplicate_of"], "best")
        self.assertIn("exact sequence duplicate", ranked["duplicate"]["exclusion_reasons"])
        self.assertEqual(ranked["excluded"]["eligible_for_purchase"], "False")
        self.assertIn("high findings", ranked["excluded"]["exclusion_reasons"])

    def test_enzyme_profile_short_fills_instead_of_inventing_function_support(self):
        directory = work_root() / "test-enzyme-campaign-gates"
        shutil.rmtree(directory, ignore_errors=True)
        directory.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        supported = {
            **summary(0.70),
            "predicted_function": "reviewed enzyme hypothesis",
            "function_confidence": "high",
            "function_status": "supported_hypothesis",
            "domain_architecture_status": "consistent",
        }
        unresolved = summary(1.00)
        perturbed = {**supported, "protein_sol_score": 0.99, "functional_sites_perturbed": 1}
        for number, (identifier, sequence, values) in enumerate(
            [
                ("supported", "ACDEFGHIKL", supported),
                ("unresolved", "VVVVAAAADD", unresolved),
                ("perturbed", "GGGGCCCCYY", perturbed),
            ],
            start=1,
        ):
            add_candidate(
                database,
                sequence_number=number,
                sequence_id=identifier,
                sequence=sequence,
                description="",
                summary=values,
            )
        outcome = rank_and_select_campaign(
            database,
            directory,
            CampaignConfig(rank_profile="enzyme-preservation", plate_size=3),
        )
        self.assertEqual(outcome["selected_count"], 1)
        self.assertEqual(outcome["shortfall"], 2)
        with outcome["ranked"].open(encoding="utf-8", newline="") as handle:
            ranked = {row["sequence_id"]: row for row in csv.DictReader(handle)}
        self.assertEqual(ranked["supported"]["plate_selected"], "True")
        self.assertIn("requires a supported function", ranked["unresolved"]["exclusion_reasons"])
        self.assertIn("curated functional sites", ranked["perturbed"]["exclusion_reasons"])


if __name__ == "__main__":
    unittest.main()
