import csv
import hashlib
import json
import shutil
import sqlite3
import unittest

from protein_audit.analysis import analyze_record
from protein_audit.calibration import apply_outcome_calibration, build_outcome_calibration
from protein_audit.campaign import CampaignConfig, add_candidate, initialize_candidate_table, rank_and_select_campaign
from protein_audit.models import AuditConfig, SequenceRecord
from protein_audit.sequence_function import build_function_library, function_library_json
from protein_audit.stability import predict_miniprotein_stability, stability_features
from workdir import work_root


class StabilityAndFeedbackTests(unittest.TestCase):
    def setUp(self):
        self.root = work_root() / f"test-stability-feedback-{self._testMethodName}"
        shutil.rmtree(self.root, ignore_errors=True)
        self.root.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, self.root, ignore_errors=True)

    def test_bundled_model_predicts_in_domain_and_abstains_outside(self):
        sequence = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEF"
        self.assertEqual(len(stability_features(sequence)), 547)
        prediction = predict_miniprotein_stability(sequence)
        self.assertEqual(prediction["status"], "predicted_model_score")
        self.assertEqual(prediction["score"], 0.135494)
        outside = predict_miniprotein_stability(sequence + sequence)
        self.assertEqual(outside["status"], "out_of_domain")
        self.assertIsNone(outside["score"])

    def test_stability_delta_is_withheld_for_a_fusion_but_component_is_assessed(self):
        parent_sequence = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRSTVWYACDEF"
        parent = SequenceRecord("parent", parent_sequence)
        mutant = analyze_record(
            SequenceRecord("mutant", parent_sequence[:-1] + "W"), reference=parent
        ).metric_map()["parent_relative_mutation_effect"].value
        self.assertTrue(any(item["metric_id"] == "miniprotein_folding_stability" for item in mutant["predicted_deltas"]))

        asset = {
            "schema_version": "1.0", "reference_sequence": parent_sequence,
            "uniprot_accession": "MINI1", "function": {"name": "Miniprotein component"},
            "domains": [], "sites": [],
        }
        library = build_function_library([asset])
        fusion = analyze_record(
            SequenceRecord("fusion", parent_sequence + "GGGGS" + "MSTNPKPQRKTKRNTNRRPQ"),
            reference=parent,
            config=AuditConfig(function_library_data=function_library_json(library)),
        )
        whole = fusion.metric_map()["miniprotein_folding_stability"].value
        effect = fusion.metric_map()["parent_relative_mutation_effect"].value
        blocks = fusion.metric_map()["reference_free_construct_architecture"].value["architecture_blocks"]
        self.assertEqual(whole["status"], "out_of_domain")
        self.assertEqual(effect["predicted_deltas"], [])
        self.assertTrue(any(block["stability_assessment"]["status"] == "predicted_model_score" for block in blocks))

    def test_structure_adapter_requires_exact_sequence_hashes(self):
        parent = SequenceRecord("parent", "ACDEFGHIKL")
        candidate = SequenceRecord("candidate", "ACDEFGHIKM")
        payload = {
            "schema_version": "protein-audit-structure-mutation-results/1.0",
            "results": [{
                "sequence_id": candidate.identifier,
                "candidate_sha256": hashlib.sha256(candidate.sequence.encode("ascii")).hexdigest(),
                "reference_sha256": hashlib.sha256(parent.sequence.encode("ascii")).hexdigest(),
                "effect_value": -0.8, "unit": "kcal/mol",
                "effect_direction": "stabilizing", "model_name": "test-model",
                "model_version": "1", "structure_sha256": "a" * 64,
            }],
        }
        path = self.root / "effects.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        result = analyze_record(
            candidate, reference=parent,
            config=AuditConfig(structure_mutation_results_path=str(path)),
        )
        metric = result.metric_map()["structure_based_mutation_effect"].value
        self.assertEqual(metric["status"], "validated_precomputed_result")
        self.assertEqual(metric["effect_direction"], "stabilizing")

    def test_calibration_requires_context_and_returns_same_context_score(self):
        summary_path, outcomes_path = self.root / "summary.csv", self.root / "outcomes.csv"
        with summary_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sequence_id", "stability_score"])
            writer.writeheader()
            for index in range(40):
                writer.writerow({"sequence_id": f"s{index}", "stability_score": index / 40})
        with outcomes_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["sequence_id", "yield"])
            writer.writeheader()
            for index in range(40):
                writer.writerow({"sequence_id": f"s{index}", "yield": index * 2})
        pack = build_outcome_calibration(
            summary_path, outcomes_path, predictor="stability_score", outcome="yield",
            direction="max", context="E. coli BL21, 18 C, matched soluble-yield assay",
        )
        path = self.root / "calibration.json"
        path.write_text(json.dumps(pack), encoding="utf-8")
        applied = apply_outcome_calibration({"stability_score": 0.8}, str(path))
        self.assertEqual(applied["status"], "same_context_descriptive_estimate")
        self.assertGreater(applied["score"], 0)

    def test_plate_roles_controls_uncertainty_and_family_cap(self):
        database = sqlite3.connect(":memory:")
        self.addCleanup(database.close)
        initialize_candidate_table(database)
        rows = [
            ("control", "ACDEFGHIKL", "family-control", 0.1, 0.1),
            ("best", "VVVVAAAADD", "family-a", 0.9, 0.1),
            ("same-family", "GGGGCCCCYY", "family-a", 0.8, 0.9),
            ("uncertain", "MNPQRSTWYK", "family-b", 0.5, 0.8),
        ]
        for number, (identifier, sequence, family, score, uncertainty) in enumerate(rows, start=1):
            add_candidate(
                database, sequence_number=number, sequence_id=identifier, sequence=sequence,
                description="", summary={
                    "protein_sol_score": score, "predicted_function": family,
                    "function_confidence": "low", "function_status": "supported_hypothesis",
                    "high_findings": 0, "medium_findings": 0, "low_findings": 0,
                    "stability_status": "predicted_model_score", "stability_score": score,
                    "stability_validation_error_80": uncertainty, "stability_support": "moderate",
                },
            )
        outcome = rank_and_select_campaign(
            database, self.root,
            CampaignConfig(
                rank_profile="balanced", plate_size=3,
                control_ids=("control",), uncertainty_slots=1,
                maximum_per_family=1, maximum_high_findings=None,
            ),
        )
        with outcome["plate"].open(encoding="utf-8", newline="") as handle:
            plate = list(csv.DictReader(handle))
        self.assertEqual({row["plate_role"] for row in plate}, {"control", "ranked", "uncertainty"})
        self.assertNotIn("same-family", {row["sequence_id"] for row in plate})


if __name__ == "__main__":
    unittest.main()
