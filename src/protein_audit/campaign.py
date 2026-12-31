"""Disk-backed, explainable ranking and purchase-plate selection."""

from __future__ import annotations

import csv
import hashlib
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sequence import sequence_identity
from .families import assign_sequence_families, write_family_summary
from .first_plate import prepare_first_plate, write_first_plate_scorecard
from .plate_planner import (
    FIRST_PLATE_GOALS,
    FIRST_PLATE_PLANNING_MODES,
    build_first_plate_plan,
    write_first_plate_plan_markdown,
)

CAMPAIGN_OBJECTIVES = (
    "general-exploratory", "enzyme-activity-preservation", "ligand-binding",
    "stability", "soluble-production", "interface-design", "mutation-library",
    "de-novo-library",
)


RANK_PROFILES = (
    "first-plate",
    "balanced",
    "developability",
    "enzyme-preservation",
    "cytosolic-expression",
    "secreted-expression",
    "mutation-improvement",
    "folding-stability",
    "mutation-stability",
    "learned-outcome",
)

FUNCTION_CONFIDENCE_RANK = {
    "high": 0,
    "moderate": 1,
    "medium": 1,
    "family-level": 2,
    "reference-dependent": 2,
    "low": 3,
    "insufficient": 4,
    "no_call": 4,
}

DOMAIN_STATUS_RANK = {
    "consistent": 0,
    "transferred_only_unverified": 1,
    "interpro_only": 1,
    "review": 3,
    "not_assessed": 2,
    "": 2,
}

RANKED_FIELDS = [
    "molecular_weight_average", "theoretical_pi", "net_charge", "gravy",
    "aliphatic_index", "instability_index",
    "extinction_coefficient_reduced", "extinction_coefficient_oxidized",
    "campaign_rank", "sequence_id", "sequence_length", "sequence_scale_class",
    "analysis_strategy", "sequence_family_id", "family_representative_id",
    "campaign_source_id", "campaign_backbone_id",
    "family_identity_to_representative", "family_assignment_method", "family_size",
    "eligible_for_purchase",
    "exclusion_reasons", "evidence_tier", "rank_profile", "rank_explanation",
    "exact_duplicate_of", "plate_selected", "plate_well", "plate_role", "selection_note",
    "maximum_identity_to_selected", "protein_sol_score", "trained_prescreen_status",
    "trained_prescreen_score", "trained_prescreen_support", "trained_solubility_percent",
    "trained_solubility_error_80", "trained_thermal_stability_c", "trained_thermal_error_80",
    "trained_cross_species_thermal_stability_c", "trained_cross_species_thermal_error_80",
    "trained_ecoli_solubility_probability", "trained_ecoli_usability_probability",
    "trained_production_rank_score", "trained_small_scale_production_probability",
    "trained_large_scale_purification_probability",
    "predicted_function",
    "stability_status", "stability_score", "stability_validation_error_80", "stability_support",
    "predictive_support_status", "predictive_exploitation_heads",
    "predictive_exploration_heads", "predictive_abstained_heads",
    "calibrated_outcome_status", "calibrated_outcome_score",
    "netsolp_score", "experimental_evidence_status", "exact_measurement_count", "accession_measurement_count",
    "family_measurement_count", "exact_soluble_fraction_percent", "exact_soluble_yield_um",
    "variant_class", "protein_sol_delta", "netsolp_delta", "stability_delta",
    "mutation_stability_status", "mutation_stabilizing_score", "mutation_stability_effect",
    "mutation_fitness_status", "mutation_fitness_probability", "mutation_fitness_rank_score",
    "mutation_fitness_activity_score", "mutation_fitness_binding_score",
    "mutation_fitness_expression_score", "mutation_fitness_stability_score",
    "mutation_fitness_organismal_score", "mutation_fitness_effect",
    "structure_kind", "structure_mapped_coverage", "structure_mapped_identity",
    "structure_mean_plddt", "structure_interface_mutation_count",
    "structure_buried_mutation_count", "structure_ligand_contact_mutation_count",
    "structure_cofactor_contact_mutation_count", "structure_ion_contact_mutation_count",
    "structure_fitness_status", "structure_fitness_rank_score",
    "structure_fitness_probability", "structure_fitness_activity_score",
    "structure_fitness_binding_score", "structure_fitness_expression_score",
    "structure_fitness_stability_score",
    "evolution_fitness_status", "evolution_fitness_rank_score",
    "evolution_fitness_probability", "evolution_fitness_activity_score",
    "evolution_fitness_binding_score", "evolution_fitness_expression_score",
    "evolution_fitness_stability_score",
    "ligand_context_status", "ligand_identity", "ligand_direct_mutation_count",
    "ligand_first_shell_mutation_count", "ligand_second_shell_mutation_count",
    "ligand_catalytic_mutation_count", "ligand_context_risk_count",
    "mutation_delta_tm_c", "mutation_delta_tm_error_80",
    "mutation_delta_delta_g_kcal_mol", "mutation_delta_delta_g_error_80",
    "measured_beneficial_effect_count", "measured_deleterious_effect_count",
    "measured_activity_log2_fold_change", "measured_solubility_log2_fold_change",
    "construct_architecture_status", "component_count", "unknown_fraction",
    "production_context", "production_fit",
    "function_confidence", "function_status", "domain_architecture_status",
    "interpro_match_count", "binding_hypothesis_count", "rescue_suggestion_count",
    "functional_sites_perturbed", "signal_peptide_like", "high_findings",
    "medium_findings", "low_findings", "medium_findings_per_100aa",
    "low_findings_per_100aa", "review_status",
    "first_plate_metadata_score", "first_plate_metadata_coverage",
    "first_plate_consensus_score", "first_plate_mutation_distance", "first_plate_stratum",
    "mutation_interaction_status", "mutation_contacting_pair_count",
    "mutation_buried_contacting_pair_count", "mutation_min_pair_distance_angstrom",
    "mutation_mean_pair_distance_angstrom", "mutation_contacting_volume_increase_angstrom3",
    "mutation_contacting_charge_change", "mutation_additivity_assumption_violated",
]

PLATE_FIELDS = [
    "molecular_weight_average", "theoretical_pi", "net_charge", "gravy",
    "aliphatic_index", "instability_index",
    "extinction_coefficient_reduced", "extinction_coefficient_oxidized",
    "plate_number", "well", "selection_order", "campaign_rank", "plate_role", "sequence_id", "description",
    "sequence", "sequence_length", "sequence_scale_class", "analysis_strategy",
    "campaign_source_id", "campaign_backbone_id",
    "sequence_family_id", "family_representative_id", "family_identity_to_representative",
    "family_assignment_method", "family_size",
    "predicted_function", "function_confidence",
    "protein_sol_score", "trained_prescreen_status", "trained_prescreen_score",
    "trained_prescreen_support", "trained_solubility_percent", "trained_solubility_error_80",
    "trained_thermal_stability_c", "trained_thermal_error_80",
    "trained_cross_species_thermal_stability_c", "trained_cross_species_thermal_error_80",
    "trained_ecoli_solubility_probability", "trained_ecoli_usability_probability",
    "trained_production_rank_score", "trained_small_scale_production_probability",
    "trained_large_scale_purification_probability",
    "netsolp_score", "stability_status", "stability_score",
    "stability_validation_error_80", "stability_support", "calibrated_outcome_status",
    "predictive_support_status", "predictive_exploitation_heads",
    "predictive_exploration_heads", "predictive_abstained_heads",
    "calibrated_outcome_score", "experimental_evidence_status", "accession_measurement_count",
    "exact_soluble_fraction_percent", "exact_soluble_yield_um",
    "variant_class", "protein_sol_delta", "netsolp_delta", "stability_delta",
    "mutation_stability_status", "mutation_stabilizing_score", "mutation_stability_effect",
    "mutation_fitness_status", "mutation_fitness_probability", "mutation_fitness_rank_score",
    "mutation_fitness_activity_score", "mutation_fitness_binding_score",
    "mutation_fitness_expression_score", "mutation_fitness_stability_score",
    "mutation_fitness_organismal_score", "mutation_fitness_effect",
    "structure_kind", "structure_mapped_coverage", "structure_mapped_identity",
    "structure_mean_plddt", "structure_interface_mutation_count",
    "structure_buried_mutation_count", "structure_ligand_contact_mutation_count",
    "structure_cofactor_contact_mutation_count", "structure_ion_contact_mutation_count",
    "structure_fitness_status", "structure_fitness_rank_score",
    "structure_fitness_probability", "structure_fitness_activity_score",
    "structure_fitness_binding_score", "structure_fitness_expression_score",
    "structure_fitness_stability_score",
    "evolution_fitness_status", "evolution_fitness_rank_score",
    "evolution_fitness_probability", "evolution_fitness_activity_score",
    "evolution_fitness_binding_score", "evolution_fitness_expression_score",
    "evolution_fitness_stability_score",
    "ligand_context_status", "ligand_identity", "ligand_direct_mutation_count",
    "ligand_first_shell_mutation_count", "ligand_second_shell_mutation_count",
    "ligand_catalytic_mutation_count", "ligand_context_risk_count",
    "mutation_delta_tm_c", "mutation_delta_tm_error_80",
    "mutation_delta_delta_g_kcal_mol", "mutation_delta_delta_g_error_80",
    "measured_beneficial_effect_count", "measured_deleterious_effect_count",
    "measured_activity_log2_fold_change", "measured_solubility_log2_fold_change",
    "construct_architecture_status", "component_count", "unknown_fraction",
    "production_context", "production_fit", "signal_peptide_like", "high_findings", "medium_findings",
    "low_findings", "maximum_identity_to_selected", "selection_note",
    "purchase_rationale",
    "first_plate_metadata_score", "first_plate_metadata_coverage",
    "first_plate_consensus_score", "first_plate_mutation_distance", "first_plate_stratum",
]


@dataclass(frozen=True)
class CampaignConfig:
    """Explicit campaign objective and purchase-panel constraints."""

    rank_profile: str = "first-plate"
    portfolio_policy: str = "balanced"
    campaign_objective: str = "general-exploratory"
    plate_size: int = 96
    plate_count: int = 1
    diversity_identity: float = 0.90
    relax_diversity_to_fill: bool = False
    minimum_length: int | None = None
    maximum_length: int | None = None
    maximum_high_findings: int | None = 0
    maximum_medium_findings: int | None = None
    require_function_evidence: bool = False
    require_domain_evidence: bool = False
    require_signal: bool | None = None
    production_context: str = "unspecified"
    control_ids: tuple[str, ...] = ()
    uncertainty_slots: int = 0
    family_diversity_slots: int = 0
    family_identity: float = 0.50
    family_candidate_limit: int = 200
    maximum_per_sequence_family: int | None = None
    maximum_per_family: int | None = None
    maximum_per_backbone: int | None = None
    maximum_per_source: int | None = None
    minimum_per_backbone: int = 0
    outcome_calibration_path: str | None = None
    sequence_outcome_model_path: str | None = None
    candidate_metadata_path: str | None = None
    candidate_metadata_id_column: str = "sequence_id"
    first_plate_objectives: tuple[tuple[str, str], ...] = ()
    first_plate_goal: str = "balanced"
    first_plate_planning: str = "adaptive"
    first_plate_family_slots_overridden: bool = False
    first_plate_coverage_slots_overridden: bool = False
    first_plate_family_cap_overridden: bool = False

    def __post_init__(self) -> None:
        if self.rank_profile not in RANK_PROFILES:
            raise ValueError("unknown rank profile: " + self.rank_profile)
        if self.portfolio_policy not in {
            "pure-exploitation", "balanced", "exploration-heavy"
        }:
            raise ValueError("unknown portfolio policy: " + self.portfolio_policy)
        if self.campaign_objective not in CAMPAIGN_OBJECTIVES:
            raise ValueError("unknown campaign objective: " + self.campaign_objective)
        if self.first_plate_goal not in FIRST_PLATE_GOALS:
            raise ValueError("unknown first-plate goal: " + self.first_plate_goal)
        if self.first_plate_planning not in FIRST_PLATE_PLANNING_MODES:
            raise ValueError("unknown first-plate planning mode: " + self.first_plate_planning)
        if self.rank_profile != "first-plate" and self.first_plate_goal != "balanced":
            raise ValueError("first-plate goal is only used by the first-plate rank profile")
        if (
            self.rank_profile == "learned-outcome"
            and not self.outcome_calibration_path
            and not self.sequence_outcome_model_path
        ):
            raise ValueError(
                "learned-outcome requires an outcome calibration pack or same-campaign sequence model"
            )
        if self.outcome_calibration_path and self.sequence_outcome_model_path:
            raise ValueError(
                "configure either descriptive outcome calibration or a same-campaign sequence model, not both"
            )
        if bool(self.candidate_metadata_path) != bool(self.first_plate_objectives):
            raise ValueError(
                "candidate metadata and at least one first-plate objective must be configured together"
            )
        if self.first_plate_objectives and self.rank_profile != "first-plate":
            raise ValueError("candidate design objectives are only used by the first-plate profile")
        objective_names = [name for name, _ in self.first_plate_objectives]
        if len(set(objective_names)) != len(objective_names):
            raise ValueError("first-plate objective columns must be unique")
        if any(direction not in {"max", "min"} for _, direction in self.first_plate_objectives):
            raise ValueError("first-plate objective direction must be max or min")
        if self.production_context not in {
            "unspecified", "ecoli-cytosolic", "ecoli-periplasmic", "secreted", "membrane"
        }:
            raise ValueError("unknown production context: " + self.production_context)
        if not 1 <= self.plate_size <= 96:
            raise ValueError("plate size must be between 1 and 96")
        if self.plate_count < 1:
            raise ValueError("plate count must be positive")
        if len(set(self.control_ids)) != len(self.control_ids):
            raise ValueError("control identifiers must be unique")
        total_capacity = self.plate_size * self.plate_count
        if not 0 <= self.uncertainty_slots <= total_capacity:
            raise ValueError("uncertainty slots must be between zero and total plate capacity")
        if not 0 <= self.family_diversity_slots <= total_capacity:
            raise ValueError("family diversity slots must be between zero and total plate capacity")
        if len(self.control_ids) + self.uncertainty_slots + self.family_diversity_slots > total_capacity:
            raise ValueError("controls, uncertainty and family diversity slots cannot exceed total plate capacity")
        if not 0.0 <= self.family_identity <= 1.0:
            raise ValueError("family identity must be between zero and one")
        if self.family_candidate_limit < 1:
            raise ValueError("family candidate limit must be positive")
        if self.maximum_per_sequence_family is not None and self.maximum_per_sequence_family < 1:
            raise ValueError("maximum per sequence family must be positive")
        if self.maximum_per_family is not None and self.maximum_per_family < 1:
            raise ValueError("maximum per family must be positive")
        if self.maximum_per_backbone is not None and self.maximum_per_backbone < 1:
            raise ValueError("maximum per backbone must be positive")
        if self.maximum_per_source is not None and self.maximum_per_source < 1:
            raise ValueError("maximum per source must be positive")
        if self.minimum_per_backbone < 0:
            raise ValueError("minimum per backbone cannot be negative")
        if not 0.0 <= self.diversity_identity <= 1.0:
            raise ValueError("diversity identity must be between 0 and 1")
        if self.minimum_length is not None and self.minimum_length < 1:
            raise ValueError("minimum length must be positive")
        if self.maximum_length is not None and self.maximum_length < 1:
            raise ValueError("maximum length must be positive")
        if (
            self.minimum_length is not None
            and self.maximum_length is not None
            and self.minimum_length > self.maximum_length
        ):
            raise ValueError("minimum length cannot exceed maximum length")
        for label, value in (
            ("maximum high findings", self.maximum_high_findings),
            ("maximum medium findings", self.maximum_medium_findings),
        ):
            if value is not None and value < 0:
                raise ValueError(f"{label} cannot be negative")


def initialize_candidate_table(database: sqlite3.Connection) -> None:
    database.execute(
        """
        CREATE TABLE candidates (
            sequence_id TEXT PRIMARY KEY,
            sequence_number INTEGER NOT NULL,
            sequence TEXT NOT NULL,
            description TEXT NOT NULL,
            sequence_sha256 TEXT NOT NULL,
            sequence_length INTEGER NOT NULL,
            campaign_source_id TEXT,
            campaign_backbone_id TEXT,
            review_status TEXT,
            protein_sol_score REAL,
            trained_prescreen_status TEXT,
            trained_prescreen_score REAL,
            trained_prescreen_support TEXT,
            trained_solubility_percent REAL,
            trained_solubility_error_80 REAL,
            trained_thermal_stability_c REAL,
            trained_thermal_error_80 REAL,
            trained_cross_species_thermal_stability_c REAL,
            trained_cross_species_thermal_error_80 REAL,
            trained_ecoli_solubility_probability REAL,
            trained_ecoli_usability_probability REAL,
            trained_production_rank_score REAL,
            trained_small_scale_production_probability REAL,
            trained_large_scale_purification_probability REAL,
            netsolp_score REAL,
            stability_status TEXT,
            stability_score REAL,
            stability_validation_error_80 REAL,
            stability_support TEXT,
            experimental_evidence_status TEXT NOT NULL,
            exact_measurement_count INTEGER NOT NULL DEFAULT 0,
            accession_measurement_count INTEGER NOT NULL DEFAULT 0,
            family_measurement_count INTEGER NOT NULL DEFAULT 0,
            exact_soluble_fraction_percent REAL,
            exact_soluble_yield_um REAL,
            predicted_function TEXT,
            function_confidence TEXT,
            function_status TEXT,
            domain_architecture_status TEXT,
            interpro_match_count INTEGER NOT NULL DEFAULT 0,
            binding_hypothesis_count INTEGER NOT NULL DEFAULT 0,
            rescue_suggestion_count INTEGER NOT NULL DEFAULT 0,
            functional_sites_perturbed INTEGER NOT NULL DEFAULT 0,
            signal_peptide_like INTEGER,
            high_findings INTEGER NOT NULL DEFAULT 0,
            medium_findings INTEGER NOT NULL DEFAULT 0,
            low_findings INTEGER NOT NULL DEFAULT 0,
            function_rank INTEGER NOT NULL,
            domain_rank INTEGER NOT NULL,
            medium_density REAL NOT NULL,
            low_density REAL NOT NULL
            ,variant_class TEXT,
            protein_sol_delta REAL,
            netsolp_delta REAL,
            stability_delta REAL,
            mutation_stability_status TEXT,
            mutation_stabilizing_score REAL,
            mutation_stability_effect TEXT,
            mutation_fitness_status TEXT,
            mutation_fitness_probability REAL,
            mutation_fitness_rank_score REAL,
            mutation_fitness_activity_score REAL,
            mutation_fitness_binding_score REAL,
            mutation_fitness_expression_score REAL,
            mutation_fitness_stability_score REAL,
            mutation_fitness_organismal_score REAL,
            mutation_fitness_effect TEXT,
            structure_kind TEXT,
            structure_mapped_coverage REAL,
            structure_mapped_identity REAL,
            structure_mean_plddt REAL,
            structure_interface_mutation_count INTEGER NOT NULL DEFAULT 0,
            structure_buried_mutation_count INTEGER NOT NULL DEFAULT 0,
            structure_ligand_contact_mutation_count INTEGER NOT NULL DEFAULT 0,
            structure_cofactor_contact_mutation_count INTEGER NOT NULL DEFAULT 0,
            structure_ion_contact_mutation_count INTEGER NOT NULL DEFAULT 0,
            structure_fitness_status TEXT,
            structure_fitness_rank_score REAL,
            structure_fitness_probability REAL,
            structure_fitness_activity_score REAL,
            structure_fitness_binding_score REAL,
            structure_fitness_expression_score REAL,
            structure_fitness_stability_score REAL,
            evolution_fitness_status TEXT,
            evolution_fitness_rank_score REAL,
            evolution_fitness_probability REAL,
            evolution_fitness_activity_score REAL,
            evolution_fitness_binding_score REAL,
            evolution_fitness_expression_score REAL,
            evolution_fitness_stability_score REAL,
            ligand_context_status TEXT,
            ligand_identity TEXT,
            ligand_direct_mutation_count INTEGER NOT NULL DEFAULT 0,
            ligand_first_shell_mutation_count INTEGER NOT NULL DEFAULT 0,
            ligand_second_shell_mutation_count INTEGER NOT NULL DEFAULT 0,
            ligand_catalytic_mutation_count INTEGER NOT NULL DEFAULT 0,
            ligand_context_risk_count INTEGER NOT NULL DEFAULT 0,
            mutation_delta_tm_c REAL,
            mutation_delta_tm_error_80 REAL,
            mutation_delta_delta_g_kcal_mol REAL,
            mutation_delta_delta_g_error_80 REAL,
            measured_beneficial_effect_count INTEGER NOT NULL DEFAULT 0,
            measured_deleterious_effect_count INTEGER NOT NULL DEFAULT 0,
            measured_activity_log2_fold_change REAL,
            measured_solubility_log2_fold_change REAL,
            construct_architecture_status TEXT,
            component_count INTEGER NOT NULL DEFAULT 0,
            unknown_fraction REAL
            ,calibrated_outcome_status TEXT,
            calibrated_outcome_score REAL,
            predictive_support_status TEXT,
            predictive_exploitation_heads INTEGER NOT NULL DEFAULT 0,
            predictive_exploration_heads INTEGER NOT NULL DEFAULT 0,
            predictive_abstained_heads INTEGER NOT NULL DEFAULT 0,
            summary_json TEXT NOT NULL
        )
        """
    )
    database.execute("CREATE INDEX candidate_sequence_hash ON candidates(sequence_sha256)")


def add_candidate(
    database: sqlite3.Connection,
    *,
    sequence_number: int,
    sequence_id: str,
    sequence: str,
    description: str,
    summary: dict[str, Any],
) -> None:
    length = len(sequence)
    confidence = str(summary.get("function_confidence") or "no_call")
    domain_status = str(summary.get("domain_architecture_status") or "not_assessed")
    signal = summary.get("signal_peptide_like")
    values = (
            sequence_id,
            sequence_number,
            sequence,
            description,
            hashlib.sha256(sequence.encode("ascii")).hexdigest(),
            length,
            summary.get("campaign_source_id"),
            summary.get("campaign_backbone_id"),
            summary.get("review_status"),
            summary.get("protein_sol_score"),
            summary.get("trained_prescreen_status"),
            summary.get("trained_prescreen_score"),
            summary.get("trained_prescreen_support"),
            summary.get("trained_solubility_percent"),
            summary.get("trained_solubility_error_80"),
            summary.get("trained_thermal_stability_c"),
            summary.get("trained_thermal_error_80"),
            summary.get("trained_cross_species_thermal_stability_c"),
            summary.get("trained_cross_species_thermal_error_80"),
            summary.get("trained_ecoli_solubility_probability"),
            summary.get("trained_ecoli_usability_probability"),
            summary.get("trained_production_rank_score"),
            summary.get("trained_small_scale_production_probability"),
            summary.get("trained_large_scale_purification_probability"),
            summary.get("netsolp_score"),
            summary.get("stability_status"),
            summary.get("stability_score"),
            summary.get("stability_validation_error_80"),
            summary.get("stability_support"),
            str(summary.get("experimental_evidence_status") or "not_configured"),
            int(summary.get("exact_measurement_count") or 0),
            int(summary.get("accession_measurement_count") or 0),
            int(summary.get("family_measurement_count") or 0),
            summary.get("exact_soluble_fraction_percent"),
            summary.get("exact_soluble_yield_um"),
            summary.get("predicted_function"),
            confidence,
            summary.get("function_status"),
            domain_status,
            int(summary.get("interpro_match_count") or 0),
            int(summary.get("binding_hypothesis_count") or 0),
            int(summary.get("rescue_suggestion_count") or 0),
            int(summary.get("functional_sites_perturbed") or 0),
            None if signal is None else int(bool(signal)),
            int(summary.get("high_findings") or 0),
            int(summary.get("medium_findings") or 0),
            int(summary.get("low_findings") or 0),
            FUNCTION_CONFIDENCE_RANK.get(confidence, 4),
            DOMAIN_STATUS_RANK.get(domain_status, 2),
            round(100.0 * int(summary.get("medium_findings") or 0) / max(length, 1), 6),
            round(100.0 * int(summary.get("low_findings") or 0) / max(length, 1), 6),
            summary.get("variant_class"),
            summary.get("protein_sol_delta"),
            summary.get("netsolp_delta"),
            summary.get("stability_delta"),
            summary.get("mutation_stability_status"),
            summary.get("mutation_stabilizing_score"),
            summary.get("mutation_stability_effect"),
            summary.get("mutation_fitness_status"),
            summary.get("mutation_fitness_probability"),
            summary.get("mutation_fitness_rank_score"),
            summary.get("mutation_fitness_activity_score"),
            summary.get("mutation_fitness_binding_score"),
            summary.get("mutation_fitness_expression_score"),
            summary.get("mutation_fitness_stability_score"),
            summary.get("mutation_fitness_organismal_score"),
            summary.get("mutation_fitness_effect"),
            summary.get("structure_kind"),
            summary.get("structure_mapped_coverage"),
            summary.get("structure_mapped_identity"),
            summary.get("structure_mean_plddt"),
            int(summary.get("structure_interface_mutation_count") or 0),
            int(summary.get("structure_buried_mutation_count") or 0),
            int(summary.get("structure_ligand_contact_mutation_count") or 0),
            int(summary.get("structure_cofactor_contact_mutation_count") or 0),
            int(summary.get("structure_ion_contact_mutation_count") or 0),
            summary.get("structure_fitness_status"),
            summary.get("structure_fitness_rank_score"),
            summary.get("structure_fitness_probability"),
            summary.get("structure_fitness_activity_score"),
            summary.get("structure_fitness_binding_score"),
            summary.get("structure_fitness_expression_score"),
            summary.get("structure_fitness_stability_score"),
            summary.get("evolution_fitness_status"),
            summary.get("evolution_fitness_rank_score"),
            summary.get("evolution_fitness_probability"),
            summary.get("evolution_fitness_activity_score"),
            summary.get("evolution_fitness_binding_score"),
            summary.get("evolution_fitness_expression_score"),
            summary.get("evolution_fitness_stability_score"),
            summary.get("ligand_context_status"),
            summary.get("ligand_identity"),
            int(summary.get("ligand_direct_mutation_count") or 0),
            int(summary.get("ligand_first_shell_mutation_count") or 0),
            int(summary.get("ligand_second_shell_mutation_count") or 0),
            int(summary.get("ligand_catalytic_mutation_count") or 0),
            int(summary.get("ligand_context_risk_count") or 0),
            summary.get("mutation_delta_tm_c"),
            summary.get("mutation_delta_tm_error_80"),
            summary.get("mutation_delta_delta_g_kcal_mol"),
            summary.get("mutation_delta_delta_g_error_80"),
            int(summary.get("measured_beneficial_effect_count") or 0),
            int(summary.get("measured_deleterious_effect_count") or 0),
            summary.get("measured_activity_log2_fold_change"),
            summary.get("measured_solubility_log2_fold_change"),
            summary.get("construct_architecture_status"),
            int(summary.get("component_count") or 0),
            summary.get("unknown_fraction"),
            summary.get("calibrated_outcome_status"),
            summary.get("calibrated_outcome_score"),
            summary.get("predictive_support_status"),
            int(summary.get("predictive_exploitation_heads") or 0),
            int(summary.get("predictive_exploration_heads") or 0),
            int(summary.get("predictive_abstained_heads") or 0),
            json.dumps(summary, sort_keys=True, ensure_ascii=False),
    )
    placeholders = ", ".join("?" for _ in values)
    database.execute(f"INSERT INTO candidates VALUES ({placeholders})", values)


def _order_clause(
    profile: str,
    production_context: str = "unspecified",
    first_plate_goal: str = "balanced",
    mutation_direction: str = "conserve",
) -> str:
    """Build the ranking ORDER BY for one profile.

    ``mutation_direction`` inverts the mutation-evidence block.  The default
    prefers candidates predicted to tolerate their substitutions, which is right
    for a damage-tolerance library.  An improvement library -- one whose measured
    winners moved away from the parent -- inverts every conservation-derived
    signal, and only a measured plate can tell the two apart. See
    ``plate_policy.estimate_ranking_direction``.
    """

    if mutation_direction not in {"conserve", "diversify"}:
        raise ValueError("mutation_direction must be conserve or diversify")
    mutation_order = "DESC" if mutation_direction == "conserve" else "ASC"
    # Measured outcomes for this campaign always outrank any prediction.
    measured_block = (
        "measured_deleterious_effect_count ASC, measured_beneficial_effect_count DESC, "
        "measured_activity_log2_fold_change IS NULL ASC, measured_activity_log2_fold_change DESC, "
        "measured_solubility_log2_fold_change IS NULL ASC, measured_solubility_log2_fold_change DESC, "
        "CASE WHEN exact_soluble_yield_um IS NOT NULL OR exact_soluble_fraction_percent IS NOT NULL THEN 0 ELSE 1 END ASC, "
        "exact_soluble_yield_um IS NULL ASC, exact_soluble_yield_um DESC, "
        "exact_soluble_fraction_percent IS NULL ASC, exact_soluble_fraction_percent DESC, "
    )
    # Generic cross-protein soluble-production priors. They are on-endpoint for a
    # solubility or expression campaign and off-endpoint for everything else.
    solubility_prescreen_block = (
        "netsolp_score IS NULL ASC, netsolp_score DESC, "
        "trained_production_rank_score IS NULL ASC, trained_production_rank_score DESC, "
        "trained_large_scale_purification_probability IS NULL ASC, trained_large_scale_purification_probability DESC, "
        "trained_small_scale_production_probability IS NULL ASC, trained_small_scale_production_probability DESC, "
        "trained_prescreen_score IS NULL ASC, trained_prescreen_score DESC, "
    )
    # Within-library mutation plausibility. Applicable whenever the campaign has a
    # parent to compare against, which is the usual cold-start case.
    mutation_evidence_block = (
        f"mutation_fitness_rank_score IS NULL ASC, mutation_fitness_rank_score {mutation_order}, "
        f"structure_fitness_rank_score IS NULL ASC, structure_fitness_rank_score {mutation_order}, "
        f"evolution_fitness_rank_score IS NULL ASC, evolution_fitness_rank_score {mutation_order}, "
    )
    tail_block = (
        "medium_density ASC, low_density ASC, "
        "protein_sol_score IS NULL ASC, protein_sol_score DESC, sequence_id ASC"
    )
    # Applied consistently with the first-plate profile below: assay-specific
    # mutation plausibility outranks generic cross-protein solubility priors
    # unless soluble production is itself the endpoint being ranked for.
    soluble_production_endpoint = profile in {
        "developability", "cytosolic-expression", "secreted-expression"
    }
    common_end = measured_block + (
        solubility_prescreen_block + mutation_evidence_block
        if soluble_production_endpoint
        else mutation_evidence_block + solubility_prescreen_block
    ) + tail_block
    production_prefix = (
        "COALESCE(signal_peptide_like, 0) ASC, "
        if production_context == "ecoli-cytosolic"
        else "COALESCE(signal_peptide_like, 0) DESC, "
        if production_context in {"ecoli-periplasmic", "secreted"}
        else ""
    )
    if profile == "first-plate":
        safety = "high_findings ASC, functional_sites_perturbed ASC, "
        # The goal-specific chains below each rank their own measured endpoint.
        # The balanced default previously ranked none, so a campaign that had
        # started collecting results ignored them on the default profile.
        measured_effects = (
            "measured_deleterious_effect_count ASC, measured_beneficial_effect_count DESC, "
            "measured_activity_log2_fold_change IS NULL ASC, measured_activity_log2_fold_change DESC, "
            "measured_solubility_log2_fold_change IS NULL ASC, measured_solubility_log2_fold_change DESC, "
        )
        metadata = (
            "first_plate_metadata_score IS NULL ASC, first_plate_metadata_score DESC, "
            "first_plate_metadata_coverage DESC, "
        )
        exact_solubility = (
            "CASE WHEN exact_soluble_yield_um IS NOT NULL OR exact_soluble_fraction_percent IS NOT NULL THEN 0 ELSE 1 END ASC, "
            "exact_soluble_yield_um IS NULL ASC, exact_soluble_yield_um DESC, "
            "exact_soluble_fraction_percent IS NULL ASC, exact_soluble_fraction_percent DESC, "
        )
        solubility_prescreens = (
            "netsolp_score IS NULL ASC, netsolp_score DESC, "
            "trained_production_rank_score IS NULL ASC, trained_production_rank_score DESC, "
            "trained_large_scale_purification_probability IS NULL ASC, trained_large_scale_purification_probability DESC, "
            "trained_small_scale_production_probability IS NULL ASC, trained_small_scale_production_probability DESC, "
            "trained_prescreen_score IS NULL ASC, trained_prescreen_score DESC, "
            "protein_sol_score IS NULL ASC, protein_sol_score DESC, "
        )
        mutation_context = (
            "stability_score IS NULL ASC, stability_score DESC, "
            f"mutation_fitness_rank_score IS NULL ASC, mutation_fitness_rank_score {mutation_order}, "
            f"structure_fitness_rank_score IS NULL ASC, structure_fitness_rank_score {mutation_order}, "
            f"evolution_fitness_rank_score IS NULL ASC, evolution_fitness_rank_score {mutation_order}, "
            "first_plate_consensus_score IS NULL ASC, first_plate_consensus_score DESC, "
        )
        ending = "medium_density ASC, low_density ASC, sequence_id ASC"
        if first_plate_goal == "activity":
            return production_prefix + safety + (
                "measured_deleterious_effect_count ASC, measured_beneficial_effect_count DESC, "
                "measured_activity_log2_fold_change IS NULL ASC, measured_activity_log2_fold_change DESC, "
                "mutation_fitness_activity_score IS NULL ASC, mutation_fitness_activity_score DESC, "
                "structure_fitness_activity_score IS NULL ASC, structure_fitness_activity_score DESC, "
                "evolution_fitness_activity_score IS NULL ASC, evolution_fitness_activity_score DESC, "
            ) + metadata + mutation_context + solubility_prescreens + "domain_rank ASC, " + ending
        if first_plate_goal == "expression":
            return production_prefix + safety + exact_solubility + solubility_prescreens + (
                "mutation_fitness_expression_score IS NULL ASC, mutation_fitness_expression_score DESC, "
                "structure_fitness_expression_score IS NULL ASC, structure_fitness_expression_score DESC, "
                "evolution_fitness_expression_score IS NULL ASC, evolution_fitness_expression_score DESC, "
            ) + metadata + mutation_context + "domain_rank ASC, " + ending
        if first_plate_goal == "folding-stability":
            return production_prefix + safety + (
                "stability_score IS NULL ASC, stability_score DESC, "
                "mutation_stabilizing_score IS NULL ASC, mutation_stabilizing_score DESC, "
                "mutation_fitness_stability_score IS NULL ASC, mutation_fitness_stability_score DESC, "
                "structure_fitness_stability_score IS NULL ASC, structure_fitness_stability_score DESC, "
                "evolution_fitness_stability_score IS NULL ASC, evolution_fitness_stability_score DESC, "
            ) + metadata + "first_plate_consensus_score IS NULL ASC, first_plate_consensus_score DESC, " + solubility_prescreens + "domain_rank ASC, " + ending
        if first_plate_goal == "function-preservation":
            return production_prefix + safety + (
                "function_rank ASC, domain_rank ASC, rescue_suggestion_count ASC, "
                "structure_cofactor_contact_mutation_count ASC, "
                "structure_fitness_rank_score IS NULL ASC, structure_fitness_rank_score DESC, "
            ) + metadata + mutation_context + solubility_prescreens + ending
        if first_plate_goal == "binding":
            return production_prefix + safety + (
                "ligand_catalytic_mutation_count ASC, ligand_direct_mutation_count ASC, "
                "ligand_first_shell_mutation_count ASC, ligand_context_risk_count ASC, "
                "binding_hypothesis_count DESC, function_rank ASC, domain_rank ASC, rescue_suggestion_count ASC, "
                "structure_cofactor_contact_mutation_count ASC, structure_ion_contact_mutation_count ASC, "
                "mutation_fitness_binding_score IS NULL ASC, mutation_fitness_binding_score DESC, "
                "structure_fitness_binding_score IS NULL ASC, structure_fitness_binding_score DESC, "
                "evolution_fitness_binding_score IS NULL ASC, evolution_fitness_binding_score DESC, "
            ) + metadata + mutation_context + solubility_prescreens + ending
        # Applicable assay-specific stability and within-library mutation
        # plausibility must outrank generic cross-protein solubility priors.
        return (
            production_prefix + safety + measured_effects + metadata + exact_solubility
            + mutation_context + solubility_prescreens + "domain_rank ASC, " + ending
        )
    if profile == "developability":
        return production_prefix + "high_findings ASC, " + common_end
    if profile == "cytosolic-expression":
        return production_prefix + "COALESCE(signal_peptide_like, 0) ASC, high_findings ASC, " + common_end
    if profile == "secreted-expression":
        return production_prefix + "COALESCE(signal_peptide_like, 0) DESC, high_findings ASC, " + common_end
    if profile == "enzyme-preservation":
        return production_prefix + (
            "function_rank ASC, functional_sites_perturbed ASC, domain_rank ASC, "
            "rescue_suggestion_count ASC, high_findings ASC, " + common_end
        )
    if profile == "mutation-improvement":
        return production_prefix + (
            "measured_deleterious_effect_count ASC, measured_beneficial_effect_count DESC, "
            "measured_activity_log2_fold_change IS NULL ASC, measured_activity_log2_fold_change DESC, "
            "measured_solubility_log2_fold_change IS NULL ASC, measured_solubility_log2_fold_change DESC, "
            "mutation_fitness_activity_score IS NULL ASC, mutation_fitness_activity_score DESC, "
            "mutation_fitness_rank_score IS NULL ASC, mutation_fitness_rank_score DESC, "
            "structure_fitness_activity_score IS NULL ASC, structure_fitness_activity_score DESC, "
            "structure_fitness_rank_score IS NULL ASC, structure_fitness_rank_score DESC, "
            "mutation_stabilizing_score IS NULL ASC, mutation_stabilizing_score DESC, "
            "netsolp_delta IS NULL ASC, netsolp_delta DESC, "
            "protein_sol_delta IS NULL ASC, protein_sol_delta DESC, "
            "functional_sites_perturbed ASC, high_findings ASC, " + common_end
        )
    if profile == "folding-stability":
        return (
            "stability_status = 'predicted_model_score' DESC, "
            "stability_score IS NULL ASC, stability_score DESC, "
            "stability_validation_error_80 IS NULL ASC, stability_validation_error_80 ASC, "
            "high_findings ASC, " + common_end
        )
    if profile == "mutation-stability":
        return (
            "measured_deleterious_effect_count ASC, measured_beneficial_effect_count DESC, "
            "mutation_stabilizing_score IS NULL ASC, mutation_stabilizing_score DESC, "
            "structure_fitness_stability_score IS NULL ASC, structure_fitness_stability_score DESC, "
            "stability_delta IS NULL ASC, stability_delta DESC, "
            "stability_validation_error_80 IS NULL ASC, stability_validation_error_80 ASC, "
            "functional_sites_perturbed ASC, high_findings ASC, " + common_end
        )
    if profile == "learned-outcome":
        return (
            "calibrated_outcome_status IN ('same_context_descriptive_estimate', "
            "'same_campaign_sequence_model_estimate') DESC, "
            "calibrated_outcome_score IS NULL ASC, calibrated_outcome_score DESC, "
            "high_findings ASC, " + common_end
        )
    return production_prefix + (
        "high_findings ASC, functional_sites_perturbed ASC, function_rank ASC, "
        "domain_rank ASC, rescue_suggestion_count ASC, " + common_end
    )


def _objective_evidence_summary(
    database: sqlite3.Connection, objective: str
) -> dict[str, Any]:
    """Declare which independent evidence families may affect this objective."""

    active_by_objective = {
        "general-exploratory": {"soluble_production", "stability", "mutation_tolerance", "structure", "function"},
        "enzyme-activity-preservation": {"activity", "function", "structure", "ligand_context", "soluble_production"},
        "ligand-binding": {"binding", "ligand_context", "function", "structure", "soluble_production"},
        "stability": {"stability", "mutation_tolerance", "structure", "soluble_production"},
        "soluble-production": {"soluble_production", "stability"},
        "interface-design": {"structure", "function", "ligand_context", "soluble_production"},
        "mutation-library": {"mutation_tolerance", "structure", "stability", "function", "soluble_production"},
        "de-novo-library": {"soluble_production", "stability", "function"},
    }
    definitions = {
        "soluble_production": ("trained_production_rank_score", "trained_prescreen_status"),
        "stability": ("stability_score", "stability_status"),
        "mutation_tolerance": ("mutation_fitness_rank_score", "mutation_fitness_status"),
        "structure": ("structure_fitness_rank_score", "structure_fitness_status"),
        "activity": ("structure_fitness_activity_score", "structure_fitness_status"),
        "binding": ("structure_fitness_binding_score", "structure_fitness_status"),
        "function": ("predicted_function", "function_status"),
        "ligand_context": ("ligand_context_status", "ligand_context_status"),
    }
    total = int(database.execute("SELECT COUNT(*) FROM candidates").fetchone()[0])
    active = active_by_objective[objective]
    evidence: dict[str, Any] = {}
    for name, (value_column, status_column) in definitions.items():
        value_count, status_count = database.execute(
            f"SELECT COUNT({value_column}), COUNT({status_column}) FROM candidates"
        ).fetchone()
        if name in active and value_count:
            state = "active_in_ranking"
        elif name in active and status_count:
            state = "abstained_or_blocked_by_release_gate"
        elif name in active:
            state = "unavailable"
        elif value_count:
            state = "informational_only"
        else:
            state = "unavailable"
        evidence[name] = {
            "state": state,
            "candidate_coverage": int(value_count),
            "candidate_count": total,
            "coverage_fraction": round(int(value_count) / max(total, 1), 6),
            "missing_values_are_not_automatic_exclusions": True,
        }
    return {
        "objective": objective,
        "evidence": evidence,
        "policy": "only validated objective-relevant heads may influence ordering; unavailable or gated evidence abstains",
    }


def _production_fit(row: sqlite3.Row, context: str) -> str:
    signal = row["signal_peptide_like"]
    if context == "unspecified":
        return "not assessed"
    if context == "membrane":
        return "unresolved: no validated topology predictor configured"
    if signal is None:
        return "unresolved: signal evidence missing"
    expects_signal = context in {"ecoli-periplasmic", "secreted"}
    return "compatible" if bool(signal) == expects_signal else "route mismatch"


def _exclusion_reasons(row: sqlite3.Row, config: CampaignConfig) -> list[str]:
    reasons: list[str] = []
    length = int(row["sequence_length"])
    if config.minimum_length is not None and length < config.minimum_length:
        reasons.append(f"length {length} < minimum {config.minimum_length}")
    if config.maximum_length is not None and length > config.maximum_length:
        reasons.append(f"length {length} > maximum {config.maximum_length}")
    if (
        config.maximum_high_findings is not None
        and int(row["high_findings"]) > config.maximum_high_findings
    ):
        reasons.append(
            f"high findings {row['high_findings']} > {config.maximum_high_findings}"
        )
    if (
        config.maximum_medium_findings is not None
        and int(row["medium_findings"]) > config.maximum_medium_findings
    ):
        reasons.append(
            f"medium findings {row['medium_findings']} > {config.maximum_medium_findings}"
        )
    has_function = row["function_status"] in {
        "supported_hypothesis", "family_level_only", "reference_context_only"
    }
    if config.require_function_evidence and not has_function:
        reasons.append("required function/domain evidence is missing")
    has_domain = bool(row["interpro_match_count"]) or row["domain_architecture_status"] in {
        "consistent", "interpro_only", "transferred_only_unverified"
    }
    if config.require_domain_evidence and not has_domain:
        reasons.append("required domain evidence is missing")
    if config.require_signal is not None:
        observed_signal = bool(row["signal_peptide_like"])
        if observed_signal != config.require_signal:
            reasons.append(
                "signal-peptide-like evidence required"
                if config.require_signal
                else "signal-peptide-like evidence is disallowed"
            )
    if config.rank_profile == "enzyme-preservation":
        if not has_function:
            reasons.append("enzyme-preservation requires a supported function or family hypothesis")
        if int(row["functional_sites_perturbed"]):
            reasons.append("one or more curated functional sites are perturbed")
        if row["domain_architecture_status"] == "review":
            reasons.append("domain architecture requires review")
    if config.rank_profile == "folding-stability" and row["stability_status"] != "predicted_model_score":
        reasons.append("folding-stability endpoint is outside the validated 43--50 residue model domain")
    if (
        config.rank_profile == "mutation-stability"
        and row["mutation_stabilizing_score"] is None and row["stability_delta"] is None
    ):
        reasons.append("mutation-stability requires an applicable parent-relative stability model")
    if config.rank_profile == "learned-outcome" and row["calibrated_outcome_status"] not in {
        "same_context_descriptive_estimate", "same_campaign_sequence_model_estimate"
    }:
        reasons.append(
            "learned-outcome requires an applicable same-context calibration or same-campaign model"
        )
    return reasons


def _evidence_tier(row: sqlite3.Row) -> str:
    if int(row["exact_measurement_count"]):
        return "exact-sequence-experimental"
    confidence = str(row["function_confidence"] or "insufficient")
    status = str(row["function_status"] or "insufficient_evidence")
    if status == "supported_hypothesis" and confidence in {"high", "moderate"}:
        return "target-supported"
    if status == "supported_hypothesis":
        return "target-related-low-confidence"
    if status in {"family_level_only", "reference_context_only"}:
        return "family-or-reference-context"
    return "unresolved-not-negative"


def _rank_explanation(row: sqlite3.Row, profile: str, eligible: bool) -> str:
    if int(row["exact_measurement_count"]):
        reported = []
        if row["exact_soluble_yield_um"] is not None:
            reported.append(f"soluble yield {float(row['exact_soluble_yield_um']):g} uM")
        if row["exact_soluble_fraction_percent"] is not None:
            reported.append(f"reported soluble fraction {float(row['exact_soluble_fraction_percent']):g}%")
        solubility = (
            f"{int(row['exact_measurement_count'])} exact-sequence measurements"
            + (f" ({'; '.join(reported)})" if reported else "")
        )
    elif row["netsolp_score"] is not None:
        solubility = f"NetSolP E. coli probability {float(row['netsolp_score']):.3f}"
    elif row["trained_production_rank_score"] is not None:
        solubility = (
            f"three-stage production rank {float(row['trained_production_rank_score']):.3f} "
            "(percentile consensus, not probability)"
        )
    elif row["trained_prescreen_score"] is not None:
        solubility = (
            f"trained soluble-expression percentile {float(row['trained_prescreen_score']):.3f} "
            f"({row['trained_prescreen_support']} support)"
        )
    elif row["protein_sol_score"] is not None:
        solubility = f"supporting Protein-Sol score {float(row['protein_sol_score']):.3f}"
    else:
        solubility = "soluble-expression evidence missing"
    stability = (
        f"miniprotein stability score {float(row['stability_score']):.3f} +/- {float(row['stability_validation_error_80']):.3f} (validation-set 80th-percentile absolute error; not coverage)"
        if row["stability_score"] is not None and row["stability_validation_error_80"] is not None
        else "miniprotein stability model out of domain"
    )
    function = str(row["function_confidence"] or "insufficient")
    signal = "signal-like" if row["signal_peptide_like"] else "not signal-like"
    effect = (
        f"parent-relative evidence {int(row['measured_beneficial_effect_count'])} beneficial/"
        f"{int(row['measured_deleterious_effect_count'])} deleterious"
        if int(row["measured_beneficial_effect_count"]) or int(row["measured_deleterious_effect_count"])
        else (
            f"FireProtDB mutation-stabilizing percentile {float(row['mutation_stabilizing_score']):.3f} "
            f"({row['mutation_stability_effect'] or 'uncertain'})"
            if row["mutation_stabilizing_score"] is not None
            else (
                f"mutation-tolerance rank {float(row['mutation_fitness_rank_score']):.3f}"
                if row["mutation_fitness_rank_score"] is not None
                else f"variant class {row['variant_class'] or 'reference-free'}"
            )
        )
    )
    state = "eligible" if eligible else "not eligible"
    structure = (
        f"structure-aware mutation rank {float(row['structure_fitness_rank_score']):.3f}"
        if row["structure_fitness_rank_score"] is not None
        else (
            f"structure mapped ({float(row['structure_mapped_coverage']):.1%} coverage; model abstained)"
            if row["structure_mapped_coverage"] is not None else "structure-aware mutation evidence unavailable"
        )
    )
    first_plate = ""
    if profile == "first-plate":
        design_score = row["first_plate_metadata_score"]
        consensus_score = row["first_plate_consensus_score"]
        first_plate = (
            f" first-plate design percentile {float(design_score):.3f};"
            if design_score is not None else " first-plate design score not supplied;"
        )
        if consensus_score is not None:
            first_plate += (
                f" consensus substitution plausibility {float(consensus_score):.1f} at "
                f"{int(row['first_plate_mutation_distance'])} mutations;"
            )
    return (
        f"{state} under {profile}; evidence {_evidence_tier(row)} ({function}); "
        f"{solubility}; {stability}; {effect}; {structure};{first_plate} {row['high_findings']} high findings; "
        f"{float(row['medium_density']):.2f} medium findings/100 aa; {signal}."
    )


def _well(selection_order: int, plate_size: int = 96) -> str:
    index = (selection_order - 1) % plate_size
    return f"{'ABCDEFGH'[index // 12]}{(index % 12) + 1}"


def _plate_number(selection_order: int, plate_size: int) -> int:
    return (selection_order - 1) // plate_size + 1


def _ranked_well(selection_order: int, plate_size: int, plate_count: int) -> str:
    well = _well(selection_order, plate_size)
    return well if plate_count == 1 else f"P{_plate_number(selection_order, plate_size)}:{well}"


def _scale_route(length: int) -> dict[str, str]:
    if length < 40:
        return {
            "sequence_scale_class": "peptide_or_very_small_protein",
            "analysis_strategy": "whole_sequence_peptide_triage",
        }
    if length <= 100:
        return {
            "sequence_scale_class": "miniprotein_sized",
            "analysis_strategy": "whole_sequence_miniprotein_triage",
        }
    if length <= 400:
        return {
            "sequence_scale_class": "single_domain_sized",
            "analysis_strategy": "whole_sequence_plus_domain_evidence",
        }
    if length <= 1500:
        return {
            "sequence_scale_class": "multi_domain_sized",
            "analysis_strategy": "construct_and_domain_routing",
        }
    return {
        "sequence_scale_class": "very_large_protein",
        "analysis_strategy": "bounded_whole_sequence_plus_component_routing",
    }


# Physicochemical characterisation, carried through to the purchase files.
# Read from the stored summary rather than typed columns, for the same reason
# the multi-site interaction geometry is: the candidate insert is positional, so
# every typed column would have to stay aligned with its CREATE TABLE by hand.
PHYSICOCHEMICAL_FIELDS = (
    "molecular_weight_average", "theoretical_pi", "net_charge", "gravy",
    "aliphatic_index", "instability_index",
    "extinction_coefficient_reduced", "extinction_coefficient_oxidized",
)


def _physicochemical(summary: dict[str, Any]) -> dict[str, Any]:
    """The characterisation fields, from an already-parsed stored summary."""
    return {field: summary.get(field) for field in PHYSICOCHEMICAL_FIELDS}


def _selection_payload(
    row: sqlite3.Row,
    config: CampaignConfig,
    *,
    selection_order: int,
    campaign_rank: int,
    plate_role: str,
    maximum_identity: float,
    note: str,
) -> dict[str, Any]:
    """Build one supplier/audit row from a ranked candidate."""
    stored = json.loads(row["summary_json"]) if row["summary_json"] else {}
    return {
        **_physicochemical(stored),
        "well": _well(selection_order, config.plate_size),
        "selection_order": selection_order,
        "campaign_rank": campaign_rank,
        "plate_role": plate_role,
        "sequence_id": row["sequence_id"],
        "description": row["description"],
        "sequence": row["sequence"],
        "sequence_length": row["sequence_length"],
        "campaign_source_id": row["campaign_source_id"],
        "campaign_backbone_id": row["campaign_backbone_id"],
        "predicted_function": row["predicted_function"],
        "function_confidence": row["function_confidence"],
        "protein_sol_score": row["protein_sol_score"],
        "trained_prescreen_status": row["trained_prescreen_status"],
        "trained_prescreen_score": row["trained_prescreen_score"],
        "trained_prescreen_support": row["trained_prescreen_support"],
        "trained_solubility_percent": row["trained_solubility_percent"],
        "trained_solubility_error_80": row["trained_solubility_error_80"],
        "trained_thermal_stability_c": row["trained_thermal_stability_c"],
        "trained_thermal_error_80": row["trained_thermal_error_80"],
        "trained_cross_species_thermal_stability_c": row["trained_cross_species_thermal_stability_c"],
        "trained_cross_species_thermal_error_80": row["trained_cross_species_thermal_error_80"],
        "trained_ecoli_solubility_probability": row["trained_ecoli_solubility_probability"],
        "trained_ecoli_usability_probability": row["trained_ecoli_usability_probability"],
        "trained_production_rank_score": row["trained_production_rank_score"],
        "trained_small_scale_production_probability": row["trained_small_scale_production_probability"],
        "trained_large_scale_purification_probability": row["trained_large_scale_purification_probability"],
        "netsolp_score": row["netsolp_score"],
        "stability_status": row["stability_status"],
        "stability_score": row["stability_score"],
        "stability_validation_error_80": row["stability_validation_error_80"],
        "stability_support": row["stability_support"],
        "calibrated_outcome_status": row["calibrated_outcome_status"],
        "calibrated_outcome_score": row["calibrated_outcome_score"],
        "experimental_evidence_status": row["experimental_evidence_status"],
        "accession_measurement_count": row["accession_measurement_count"],
        "exact_soluble_fraction_percent": row["exact_soluble_fraction_percent"],
        "exact_soluble_yield_um": row["exact_soluble_yield_um"],
        "variant_class": row["variant_class"],
        "protein_sol_delta": row["protein_sol_delta"],
        "netsolp_delta": row["netsolp_delta"],
        "stability_delta": row["stability_delta"],
        "mutation_stability_status": row["mutation_stability_status"],
        "mutation_stabilizing_score": row["mutation_stabilizing_score"],
        "mutation_stability_effect": row["mutation_stability_effect"],
        "mutation_fitness_status": row["mutation_fitness_status"],
        "mutation_fitness_probability": row["mutation_fitness_probability"],
        "mutation_fitness_rank_score": row["mutation_fitness_rank_score"],
        "mutation_fitness_activity_score": row["mutation_fitness_activity_score"],
        "mutation_fitness_binding_score": row["mutation_fitness_binding_score"],
        "mutation_fitness_expression_score": row["mutation_fitness_expression_score"],
        "mutation_fitness_stability_score": row["mutation_fitness_stability_score"],
        "mutation_fitness_organismal_score": row["mutation_fitness_organismal_score"],
        "mutation_fitness_effect": row["mutation_fitness_effect"],
        "structure_kind": row["structure_kind"],
        "structure_mapped_coverage": row["structure_mapped_coverage"],
        "structure_mapped_identity": row["structure_mapped_identity"],
        "structure_mean_plddt": row["structure_mean_plddt"],
        "structure_interface_mutation_count": row["structure_interface_mutation_count"],
        "structure_buried_mutation_count": row["structure_buried_mutation_count"],
        "structure_ligand_contact_mutation_count": row["structure_ligand_contact_mutation_count"],
        "structure_cofactor_contact_mutation_count": row["structure_cofactor_contact_mutation_count"],
        "structure_ion_contact_mutation_count": row["structure_ion_contact_mutation_count"],
        "structure_fitness_status": row["structure_fitness_status"],
        "structure_fitness_rank_score": row["structure_fitness_rank_score"],
        "structure_fitness_probability": row["structure_fitness_probability"],
        "structure_fitness_activity_score": row["structure_fitness_activity_score"],
        "structure_fitness_binding_score": row["structure_fitness_binding_score"],
        "structure_fitness_expression_score": row["structure_fitness_expression_score"],
        "structure_fitness_stability_score": row["structure_fitness_stability_score"],
        "evolution_fitness_status": row["evolution_fitness_status"],
        "evolution_fitness_rank_score": row["evolution_fitness_rank_score"],
        "evolution_fitness_probability": row["evolution_fitness_probability"],
        "evolution_fitness_activity_score": row["evolution_fitness_activity_score"],
        "evolution_fitness_binding_score": row["evolution_fitness_binding_score"],
        "evolution_fitness_expression_score": row["evolution_fitness_expression_score"],
        "evolution_fitness_stability_score": row["evolution_fitness_stability_score"],
        "ligand_context_status": row["ligand_context_status"],
        "ligand_identity": row["ligand_identity"],
        "ligand_direct_mutation_count": row["ligand_direct_mutation_count"],
        "ligand_first_shell_mutation_count": row["ligand_first_shell_mutation_count"],
        "ligand_second_shell_mutation_count": row["ligand_second_shell_mutation_count"],
        "ligand_catalytic_mutation_count": row["ligand_catalytic_mutation_count"],
        "ligand_context_risk_count": row["ligand_context_risk_count"],
        "predictive_support_status": row["predictive_support_status"],
        "predictive_exploitation_heads": row["predictive_exploitation_heads"],
        "predictive_exploration_heads": row["predictive_exploration_heads"],
        "predictive_abstained_heads": row["predictive_abstained_heads"],
        "mutation_delta_tm_c": row["mutation_delta_tm_c"],
        "mutation_delta_tm_error_80": row["mutation_delta_tm_error_80"],
        "mutation_delta_delta_g_kcal_mol": row["mutation_delta_delta_g_kcal_mol"],
        "mutation_delta_delta_g_error_80": row["mutation_delta_delta_g_error_80"],
        "measured_beneficial_effect_count": row["measured_beneficial_effect_count"],
        "measured_deleterious_effect_count": row["measured_deleterious_effect_count"],
        "measured_activity_log2_fold_change": row["measured_activity_log2_fold_change"],
        "measured_solubility_log2_fold_change": row["measured_solubility_log2_fold_change"],
        "construct_architecture_status": row["construct_architecture_status"],
        "component_count": row["component_count"],
        "unknown_fraction": row["unknown_fraction"],
        "production_context": config.production_context,
        "production_fit": _production_fit(row, config.production_context),
        "signal_peptide_like": row["signal_peptide_like"],
        "high_findings": row["high_findings"],
        "medium_findings": row["medium_findings"],
        "low_findings": row["low_findings"],
        "maximum_identity_to_selected": round(maximum_identity, 6),
        "selection_note": note,
        "purchase_rationale": _rank_explanation(row, config.rank_profile, True),
    }


def _identity_if_redundant(left: str, right: str, threshold: float) -> float:
    longest = max(len(left), len(right), 1)
    if min(len(left), len(right)) / longest < threshold:
        return 0.0
    return sequence_identity(left, right)


def _mutation_space_similarity(left: str, right: str, reference: str) -> float:
    """Compare variant designs by shared changes rather than invariant scaffold."""
    if left == right:
        return 1.0
    if len(left) != len(reference) or len(right) != len(reference):
        return 0.0
    left_changes = {
        (index, residue) for index, (residue, original) in enumerate(zip(left, reference, strict=True))
        if residue != original
    }
    right_changes = {
        (index, residue) for index, (residue, original) in enumerate(zip(right, reference, strict=True))
        if residue != original
    }
    union = left_changes | right_changes
    return len(left_changes & right_changes) / len(union) if union else 1.0


def _wrap_fasta(sequence: str, width: int = 80) -> str:
    return "\n".join(sequence[index : index + width] for index in range(0, len(sequence), width))


def rank_and_select_campaign(
    database: sqlite3.Connection,
    destination: Path,
    config: CampaignConfig,
    *,
    reference_sequence: str | None = None,
    evolution_profile_supplied: bool | None = None,
) -> dict[str, Any]:
    """Rank all candidates and select a diversity-aware purchase plate.

    ``evolution_profile_supplied`` only reaches the first-plate advisories. The
    profile itself is configured on ``AuditConfig`` and consumed during analysis,
    so the campaign never sees it; passing the answer in is what lets the plan
    say a profile is missing instead of staying silent. ``None`` means the caller
    did not say, which is what a caller predating this argument means.
    """
    database.row_factory = sqlite3.Row
    family_stats = assign_sequence_families(
        database,
        identity_threshold=config.family_identity,
        candidate_limit=config.family_candidate_limit,
    )
    first_plate_method: dict[str, Any] | None = None
    if config.rank_profile == "first-plate":
        first_plate_method = prepare_first_plate(
            database,
            metadata_path=config.candidate_metadata_path,
            objectives=config.first_plate_objectives,
            metadata_id_column=config.candidate_metadata_id_column,
        )
    control_ids = set(config.control_ids)
    total_capacity = config.plate_size * config.plate_count
    first_plate_plan: dict[str, Any] | None = None
    effective_family_diversity_slots = config.family_diversity_slots
    effective_uncertainty_slots = config.uncertainty_slots
    effective_sequence_family_cap = config.maximum_per_sequence_family
    if first_plate_method is not None:
        candidate_count = int(database.execute("SELECT COUNT(*) FROM candidates").fetchone()[0])
        first_plate_plan = build_first_plate_plan(
            candidate_count=candidate_count,
            total_capacity=total_capacity,
            control_count=len(control_ids),
            goal=config.first_plate_goal,
            planning_mode=config.first_plate_planning,
            family_clustering=family_stats,
            first_plate_method=first_plate_method,
            requested_family_slots=config.family_diversity_slots,
            requested_coverage_slots=config.uncertainty_slots,
            family_slots_overridden=(
                config.first_plate_family_slots_overridden
                or config.family_diversity_slots > 0
            ),
            coverage_slots_overridden=(
                config.first_plate_coverage_slots_overridden
                or config.uncertainty_slots > 0
            ),
            requested_family_cap=config.maximum_per_sequence_family,
            family_cap_overridden=(
                config.first_plate_family_cap_overridden
                or config.maximum_per_sequence_family is not None
            ),
            reference_supplied=reference_sequence is not None,
            evolution_profile_supplied=evolution_profile_supplied,
        )
        allocation = first_plate_plan["allocation"]
        effective_family_diversity_slots = int(allocation["family_diversity_slots"])
        effective_uncertainty_slots = int(allocation["coverage_learning_slots"])
        effective_sequence_family_cap = first_plate_plan["family_cap"][
            "maximum_per_sequence_family"
        ]
    variant_diversity_reference = reference_sequence
    first_plate_family_references: dict[str, str] = {}
    if variant_diversity_reference is None and config.sequence_outcome_model_path:
        payload = json.loads(Path(config.sequence_outcome_model_path).read_text(encoding="utf-8-sig"))
        candidate_reference = str(payload.get("consensus_sequence") or "")
        if candidate_reference:
            variant_diversity_reference = candidate_reference
    elif variant_diversity_reference is None and first_plate_method and first_plate_method.get("fixed_construct_detected"):
        variant_diversity_reference = str(first_plate_method["consensus_sequence"])
    elif variant_diversity_reference is None and first_plate_method:
        first_plate_family_references = {
            str(key): str(value)
            for key, value in first_plate_method.get("family_consensus_sequences", {}).items()
        }

    def diversity_similarity(
        left: str, left_family: str, right: str, right_family: str
    ) -> float:
        if variant_diversity_reference is not None:
            return _mutation_space_similarity(left, right, variant_diversity_reference)
        if left_family == right_family and left_family in first_plate_family_references:
            return _mutation_space_similarity(
                left, right, first_plate_family_references[left_family]
            )
        return _identity_if_redundant(left, right, config.diversity_identity)
    database.execute(
        """
        CREATE TABLE ranking (
            campaign_rank INTEGER PRIMARY KEY,
            sequence_id TEXT UNIQUE NOT NULL,
            eligible INTEGER NOT NULL,
            exclusion_reasons TEXT NOT NULL,
            evidence_tier TEXT NOT NULL,
            rank_explanation TEXT NOT NULL,
            exact_duplicate_of TEXT,
            plate_selected INTEGER NOT NULL DEFAULT 0,
            plate_well TEXT,
            plate_role TEXT,
            selection_note TEXT,
            maximum_identity_to_selected REAL
        )
        """
    )
    database.execute(
        "CREATE TABLE sequence_representatives (sequence_sha256 TEXT PRIMARY KEY, sequence TEXT NOT NULL, sequence_id TEXT NOT NULL)"
    )
    database.execute(
        "CREATE TABLE deferred_diversity (campaign_rank INTEGER PRIMARY KEY, sequence_id TEXT NOT NULL, maximum_identity REAL, nearest_id TEXT)"
    )
    ordered = database.execute(
        "SELECT * FROM (SELECT c.*, f.sequence_family_id, f.family_representative_id, "
        "f.family_identity_to_representative, f.family_assignment_method, f.family_size "
        "FROM candidates c JOIN sequence_family_assignments f USING (sequence_id)) ORDER BY "
        + _order_clause(
            config.rank_profile, config.production_context, config.first_plate_goal
        )
    )
    selected: list[tuple[str, str, str]] = []
    selection_rows: list[dict[str, Any]] = []
    selected_ids: set[str] = set()
    selected_family_counts: dict[str, int] = {}
    selected_sequence_family_counts: dict[str, int] = {}
    selected_backbone_counts: dict[str, int] = {}
    selected_source_counts: dict[str, int] = {}

    def portfolio_group_allowed(row: sqlite3.Row) -> bool:
        backbone = str(row["campaign_backbone_id"] or "")
        source = str(row["campaign_source_id"] or "")
        if (
            backbone and config.maximum_per_backbone is not None
            and selected_backbone_counts.get(backbone, 0) >= config.maximum_per_backbone
        ):
            return False
        if (
            source and config.maximum_per_source is not None
            and selected_source_counts.get(source, 0) >= config.maximum_per_source
        ):
            return False
        return True

    def record_portfolio_group(row: sqlite3.Row) -> None:
        backbone = str(row["campaign_backbone_id"] or "")
        source = str(row["campaign_source_id"] or "")
        if backbone:
            selected_backbone_counts[backbone] = selected_backbone_counts.get(backbone, 0) + 1
        if source:
            selected_source_counts[source] = selected_source_counts.get(source, 0) + 1
    if variant_diversity_reference is not None and effective_sequence_family_cap is not None:
        # A single-family mutation campaign must still be able to fill its requested plate.
        effective_sequence_family_cap = max(effective_sequence_family_cap, total_capacity)
    declared_backbones = [
        str(row[0]) for row in database.execute(
            "SELECT DISTINCT campaign_backbone_id FROM candidates WHERE campaign_backbone_id IS NOT NULL AND campaign_backbone_id <> '' ORDER BY campaign_backbone_id"
        )
    ]
    requested_backbone_slots = min(
        max(0, total_capacity - len(control_ids) - effective_uncertainty_slots - effective_family_diversity_slots),
        len(declared_backbones) * config.minimum_per_backbone,
    )
    regular_target = max(
        0,
        total_capacity - len(control_ids) - effective_uncertainty_slots
        - effective_family_diversity_slots - requested_backbone_slots,
    )
    regular_selected = 0
    exact_duplicate_count = 0
    eligible_count = 0
    for campaign_rank, row in enumerate(ordered, start=1):
        representative = database.execute(
            "SELECT sequence, sequence_id FROM sequence_representatives WHERE sequence_sha256 = ?",
            (row["sequence_sha256"],),
        ).fetchone()
        duplicate_of: str | None = None
        if representative:
            if representative["sequence"] != row["sequence"]:
                raise RuntimeError("SHA-256 collision encountered while checking exact duplicates")
            duplicate_of = str(representative["sequence_id"])
            exact_duplicate_count += 1
        else:
            database.execute(
                "INSERT INTO sequence_representatives VALUES (?, ?, ?)",
                (row["sequence_sha256"], row["sequence"], row["sequence_id"]),
            )
        reasons = _exclusion_reasons(row, config)
        if duplicate_of is not None:
            reasons.append(f"exact sequence duplicate of {duplicate_of}")
        eligible = not reasons and duplicate_of is None
        eligible_count += int(eligible)
        database.execute(
            "INSERT INTO ranking VALUES (?, ?, ?, ?, ?, ?, ?, 0, NULL, NULL, NULL, NULL)",
            (
                campaign_rank,
                row["sequence_id"],
                int(eligible),
                "; ".join(reasons),
                _evidence_tier(row),
                _rank_explanation(row, config.rank_profile, eligible),
                duplicate_of,
            ),
        )
        is_control = str(row["sequence_id"]) in control_ids
        if not eligible or len(selected) >= total_capacity:
            continue
        if not is_control and regular_selected >= regular_target:
            continue
        family = str(row["predicted_function"] or "")
        sequence_family = str(row["sequence_family_id"])
        if (
            not is_control and family and config.maximum_per_family is not None
            and selected_family_counts.get(family, 0) >= config.maximum_per_family
        ):
            continue
        if (
            not is_control and effective_sequence_family_cap is not None
            and selected_sequence_family_counts.get(sequence_family, 0)
            >= effective_sequence_family_cap
        ):
            continue
        if not is_control and not portfolio_group_allowed(row):
            continue
        identities = [
            (
                diversity_similarity(
                    row["sequence"], sequence_family, sequence, selected_family
                ),
                identifier,
            )
            for identifier, sequence, selected_family in selected
        ]
        maximum_identity, nearest_id = max(identities, default=(0.0, ""))
        if is_control or maximum_identity < config.diversity_identity:
            selection_order = len(selected) + 1
            well = _well(selection_order, config.plate_size)
            selected.append((str(row["sequence_id"]), str(row["sequence"]), sequence_family))
            selected_ids.add(str(row["sequence_id"]))
            if family:
                selected_family_counts[family] = selected_family_counts.get(family, 0) + 1
            selected_sequence_family_counts[sequence_family] = (
                selected_sequence_family_counts.get(sequence_family, 0) + 1
            )
            if not is_control:
                record_portfolio_group(row)
            if not is_control:
                regular_selected += 1
            plate_role = "control" if is_control else "ranked"
            selection_rows.append({
                **_physicochemical(
                    json.loads(row["summary_json"]) if row["summary_json"] else {}
                ),
                "well": well,
                "selection_order": selection_order,
                "campaign_rank": campaign_rank,
                "plate_role": plate_role,
                "sequence_id": row["sequence_id"],
                "description": row["description"],
                "sequence": row["sequence"],
                "sequence_length": row["sequence_length"],
                "campaign_source_id": row["campaign_source_id"],
                "campaign_backbone_id": row["campaign_backbone_id"],
                "predicted_function": row["predicted_function"],
                "function_confidence": row["function_confidence"],
                "protein_sol_score": row["protein_sol_score"],
                "trained_prescreen_status": row["trained_prescreen_status"],
                "trained_prescreen_score": row["trained_prescreen_score"],
                "trained_prescreen_support": row["trained_prescreen_support"],
                "trained_solubility_percent": row["trained_solubility_percent"],
                "trained_solubility_error_80": row["trained_solubility_error_80"],
                "trained_thermal_stability_c": row["trained_thermal_stability_c"],
                "trained_thermal_error_80": row["trained_thermal_error_80"],
                "trained_cross_species_thermal_stability_c": row["trained_cross_species_thermal_stability_c"],
                "trained_cross_species_thermal_error_80": row["trained_cross_species_thermal_error_80"],
                "trained_ecoli_solubility_probability": row["trained_ecoli_solubility_probability"],
                "trained_ecoli_usability_probability": row["trained_ecoli_usability_probability"],
                "trained_production_rank_score": row["trained_production_rank_score"],
                "trained_small_scale_production_probability": row["trained_small_scale_production_probability"],
                "trained_large_scale_purification_probability": row["trained_large_scale_purification_probability"],
                "netsolp_score": row["netsolp_score"],
                "stability_status": row["stability_status"],
                "stability_score": row["stability_score"],
                "stability_validation_error_80": row["stability_validation_error_80"],
                "stability_support": row["stability_support"],
                "calibrated_outcome_status": row["calibrated_outcome_status"],
                "calibrated_outcome_score": row["calibrated_outcome_score"],
                "experimental_evidence_status": row["experimental_evidence_status"],
                "accession_measurement_count": row["accession_measurement_count"],
                "exact_soluble_fraction_percent": row["exact_soluble_fraction_percent"],
                "exact_soluble_yield_um": row["exact_soluble_yield_um"],
                "variant_class": row["variant_class"],
                "protein_sol_delta": row["protein_sol_delta"],
                "netsolp_delta": row["netsolp_delta"],
                "stability_delta": row["stability_delta"],
                "mutation_stability_status": row["mutation_stability_status"],
                "mutation_stabilizing_score": row["mutation_stabilizing_score"],
                "mutation_stability_effect": row["mutation_stability_effect"],
                "mutation_fitness_status": row["mutation_fitness_status"],
                "mutation_fitness_probability": row["mutation_fitness_probability"],
                "mutation_fitness_rank_score": row["mutation_fitness_rank_score"],
                "mutation_fitness_activity_score": row["mutation_fitness_activity_score"],
                "mutation_fitness_binding_score": row["mutation_fitness_binding_score"],
                "mutation_fitness_expression_score": row["mutation_fitness_expression_score"],
                "mutation_fitness_stability_score": row["mutation_fitness_stability_score"],
                "mutation_fitness_organismal_score": row["mutation_fitness_organismal_score"],
                "mutation_fitness_effect": row["mutation_fitness_effect"],
                "structure_kind": row["structure_kind"],
                "structure_mapped_coverage": row["structure_mapped_coverage"],
                "structure_mapped_identity": row["structure_mapped_identity"],
                "structure_mean_plddt": row["structure_mean_plddt"],
                "structure_interface_mutation_count": row["structure_interface_mutation_count"],
                "structure_buried_mutation_count": row["structure_buried_mutation_count"],
                "structure_ligand_contact_mutation_count": row["structure_ligand_contact_mutation_count"],
                "structure_cofactor_contact_mutation_count": row["structure_cofactor_contact_mutation_count"],
                "structure_ion_contact_mutation_count": row["structure_ion_contact_mutation_count"],
                "structure_fitness_status": row["structure_fitness_status"],
                "structure_fitness_rank_score": row["structure_fitness_rank_score"],
                "structure_fitness_probability": row["structure_fitness_probability"],
                "structure_fitness_activity_score": row["structure_fitness_activity_score"],
                "structure_fitness_binding_score": row["structure_fitness_binding_score"],
                "structure_fitness_expression_score": row["structure_fitness_expression_score"],
                "structure_fitness_stability_score": row["structure_fitness_stability_score"],
                "evolution_fitness_status": row["evolution_fitness_status"],
                "evolution_fitness_rank_score": row["evolution_fitness_rank_score"],
                "evolution_fitness_probability": row["evolution_fitness_probability"],
                "evolution_fitness_activity_score": row["evolution_fitness_activity_score"],
                "evolution_fitness_binding_score": row["evolution_fitness_binding_score"],
                "evolution_fitness_expression_score": row["evolution_fitness_expression_score"],
                "evolution_fitness_stability_score": row["evolution_fitness_stability_score"],
                "ligand_context_status": row["ligand_context_status"],
                "ligand_identity": row["ligand_identity"],
                "ligand_direct_mutation_count": row["ligand_direct_mutation_count"],
                "ligand_first_shell_mutation_count": row["ligand_first_shell_mutation_count"],
                "ligand_second_shell_mutation_count": row["ligand_second_shell_mutation_count"],
                "ligand_catalytic_mutation_count": row["ligand_catalytic_mutation_count"],
                "ligand_context_risk_count": row["ligand_context_risk_count"],
                "predictive_support_status": row["predictive_support_status"],
                "predictive_exploitation_heads": row["predictive_exploitation_heads"],
                "predictive_exploration_heads": row["predictive_exploration_heads"],
                "predictive_abstained_heads": row["predictive_abstained_heads"],
                "mutation_delta_tm_c": row["mutation_delta_tm_c"],
                "mutation_delta_tm_error_80": row["mutation_delta_tm_error_80"],
                "mutation_delta_delta_g_kcal_mol": row["mutation_delta_delta_g_kcal_mol"],
                "mutation_delta_delta_g_error_80": row["mutation_delta_delta_g_error_80"],
                "measured_beneficial_effect_count": row["measured_beneficial_effect_count"],
                "measured_deleterious_effect_count": row["measured_deleterious_effect_count"],
                "measured_activity_log2_fold_change": row["measured_activity_log2_fold_change"],
                "measured_solubility_log2_fold_change": row["measured_solubility_log2_fold_change"],
                "construct_architecture_status": row["construct_architecture_status"],
                "component_count": row["component_count"],
                "unknown_fraction": row["unknown_fraction"],
                "production_context": config.production_context,
                "production_fit": _production_fit(row, config.production_context),
                "signal_peptide_like": row["signal_peptide_like"],
                "high_findings": row["high_findings"],
                "medium_findings": row["medium_findings"],
                "low_findings": row["low_findings"],
                "maximum_identity_to_selected": round(maximum_identity, 6),
                "selection_note": "user-specified control" if is_control else "ranked and diversity-qualified",
                "purchase_rationale": _rank_explanation(row, config.rank_profile, True),
            })
            database.execute(
                "UPDATE ranking SET plate_selected = 1, plate_well = ?, plate_role = ?, selection_note = ?, maximum_identity_to_selected = ? WHERE campaign_rank = ?",
                (_ranked_well(selection_order, config.plate_size, config.plate_count), plate_role, "user-specified control" if is_control else "ranked and diversity-qualified", maximum_identity, campaign_rank),
            )
        else:
            database.execute(
                "INSERT INTO deferred_diversity VALUES (?, ?, ?, ?)",
                (campaign_rank, row["sequence_id"], maximum_identity, nearest_id),
            )

    backbone_diversity_selected_count = 0
    if requested_backbone_slots and len(selected) < total_capacity:
        for backbone in declared_backbones:
            needed = max(0, config.minimum_per_backbone - selected_backbone_counts.get(backbone, 0))
            if not needed:
                continue
            candidates = database.execute(
                """
                SELECT r.campaign_rank, c.*, f.sequence_family_id,
                       f.family_representative_id, f.family_identity_to_representative,
                       f.family_assignment_method, f.family_size
                FROM ranking r JOIN candidates c USING (sequence_id)
                JOIN sequence_family_assignments f USING (sequence_id)
                WHERE r.eligible = 1 AND r.plate_selected = 0 AND c.campaign_backbone_id = ?
                ORDER BY r.campaign_rank
                """,
                (backbone,),
            )
            for candidate in candidates:
                if needed <= 0 or len(selected) >= total_capacity:
                    break
                family = str(candidate["predicted_function"] or "")
                sequence_family = str(candidate["sequence_family_id"])
                if (
                    family and config.maximum_per_family is not None
                    and selected_family_counts.get(family, 0) >= config.maximum_per_family
                ):
                    continue
                if (
                    effective_sequence_family_cap is not None
                    and selected_sequence_family_counts.get(sequence_family, 0)
                    >= effective_sequence_family_cap
                ):
                    continue
                if not portfolio_group_allowed(candidate):
                    continue
                maximum_identity, _ = max(
                    (
                        diversity_similarity(candidate["sequence"], sequence_family, sequence, selected_family),
                        identifier,
                    )
                    for identifier, sequence, selected_family in selected
                ) if selected else (0.0, "")
                if maximum_identity >= config.diversity_identity:
                    continue
                selection_order = len(selected) + 1
                selected.append((str(candidate["sequence_id"]), str(candidate["sequence"]), sequence_family))
                selected_ids.add(str(candidate["sequence_id"]))
                selected_sequence_family_counts[sequence_family] = selected_sequence_family_counts.get(sequence_family, 0) + 1
                if family:
                    selected_family_counts[family] = selected_family_counts.get(family, 0) + 1
                record_portfolio_group(candidate)
                needed -= 1
                backbone_diversity_selected_count += 1
                note = f"retained to satisfy configured representation for distinct backbone {backbone}"
                selection_rows.append(_selection_payload(
                    candidate, config, selection_order=selection_order,
                    campaign_rank=int(candidate["campaign_rank"]), plate_role="backbone-diversity",
                    maximum_identity=maximum_identity, note=note,
                ))
                database.execute(
                    "UPDATE ranking SET plate_selected = 1, plate_well = ?, plate_role = ?, selection_note = ?, maximum_identity_to_selected = ? WHERE campaign_rank = ?",
                    (_ranked_well(selection_order, config.plate_size, config.plate_count), "backbone-diversity", note, maximum_identity, candidate["campaign_rank"]),
                )

    family_diversity_selected_count = 0
    if effective_family_diversity_slots and len(selected) < total_capacity:
        family_rows = database.execute(
            """
            SELECT r.campaign_rank, c.*, f.sequence_family_id,
                   f.family_representative_id, f.family_identity_to_representative,
                   f.family_assignment_method, f.family_size
            FROM ranking r
            JOIN candidates c USING (sequence_id)
            JOIN sequence_family_assignments f USING (sequence_id)
            WHERE r.eligible = 1 AND r.plate_selected = 0
            ORDER BY r.campaign_rank
            """
        )
        for candidate in family_rows:
            if (
                family_diversity_selected_count >= effective_family_diversity_slots
                or len(selected) >= total_capacity
            ):
                break
            sequence_family = str(candidate["sequence_family_id"])
            if selected_sequence_family_counts.get(sequence_family, 0):
                continue
            predicted_family = str(candidate["predicted_function"] or "")
            if (
                predicted_family and config.maximum_per_family is not None
                and selected_family_counts.get(predicted_family, 0) >= config.maximum_per_family
            ):
                continue
            if (
                effective_sequence_family_cap is not None
                and selected_sequence_family_counts.get(sequence_family, 0)
                >= effective_sequence_family_cap
            ):
                continue
            if not portfolio_group_allowed(candidate):
                continue
            identities = [
                (
                    diversity_similarity(
                        candidate["sequence"], sequence_family, sequence, selected_family
                    ),
                    identifier,
                )
                for identifier, sequence, selected_family in selected
            ]
            maximum_identity, _ = max(identities, default=(0.0, ""))
            if maximum_identity >= config.diversity_identity:
                continue
            selection_order = len(selected) + 1
            selected.append((
                str(candidate["sequence_id"]), str(candidate["sequence"]), sequence_family
            ))
            selected_ids.add(str(candidate["sequence_id"]))
            selected_sequence_family_counts[sequence_family] = 1
            record_portfolio_group(candidate)
            if predicted_family:
                selected_family_counts[predicted_family] = (
                    selected_family_counts.get(predicted_family, 0) + 1
                )
            family_diversity_selected_count += 1
            note = "best-ranked representative from a sequence family not yet represented on the plate"
            selection_rows.append(_selection_payload(
                candidate, config, selection_order=selection_order,
                campaign_rank=int(candidate["campaign_rank"]),
                plate_role="family-diversity", maximum_identity=maximum_identity,
                note=note,
            ))
            database.execute(
                """
                UPDATE ranking SET plate_selected = 1, plate_well = ?, plate_role = ?,
                    selection_note = ?, maximum_identity_to_selected = ?
                WHERE campaign_rank = ?
                """,
                (
                    _ranked_well(selection_order, config.plate_size, config.plate_count),
                    "family-diversity", note, maximum_identity, candidate["campaign_rank"],
                ),
            )

    uncertainty_selected_count = 0
    new_coverage_strata_selected_count = 0
    if effective_uncertainty_slots and len(selected) < total_capacity:
        uncertain_rows = list(database.execute(
            """
            SELECT r.campaign_rank, c.*, f.sequence_family_id,
                   f.family_representative_id, f.family_identity_to_representative,
                   f.family_assignment_method, f.family_size FROM ranking r
            JOIN candidates c USING (sequence_id)
            JOIN sequence_family_assignments f USING (sequence_id)
            WHERE r.eligible = 1 AND r.plate_selected = 0
            ORDER BY c.stability_validation_error_80 IS NULL ASC,
                     c.predictive_exploration_heads DESC,
                     c.predictive_abstained_heads ASC,
                     c.stability_validation_error_80 DESC,
                     CASE c.stability_support WHEN 'low' THEN 0 WHEN 'moderate' THEN 1 ELSE 2 END,
                     c.function_rank DESC, c.unknown_fraction DESC,
                     r.campaign_rank
            """
        ))
        new_coverage_stratum_ids: set[str] = set()
        if config.rank_profile == "first-plate":
            represented = {
                str(row[0]) for row in database.execute(
                    """
                    SELECT DISTINCT c.first_plate_stratum FROM ranking r
                    JOIN candidates c USING (sequence_id)
                    WHERE r.plate_selected = 1 AND c.first_plate_stratum IS NOT NULL
                    """
                )
            }
            new_strata: list[sqlite3.Row] = []
            remaining: list[sqlite3.Row] = []
            for candidate in uncertain_rows:
                stratum = str(candidate["first_plate_stratum"] or "")
                if stratum and stratum not in represented:
                    new_strata.append(candidate)
                    represented.add(stratum)
                    new_coverage_stratum_ids.add(str(candidate["sequence_id"]))
                else:
                    remaining.append(candidate)
            uncertain_rows = new_strata + remaining
        for uncertain in uncertain_rows:
            if uncertainty_selected_count >= effective_uncertainty_slots or len(selected) >= total_capacity:
                break
            family = str(uncertain["predicted_function"] or "")
            sequence_family = str(uncertain["sequence_family_id"])
            if (
                family and config.maximum_per_family is not None
                and selected_family_counts.get(family, 0) >= config.maximum_per_family
            ):
                continue
            if (
                effective_sequence_family_cap is not None
                and selected_sequence_family_counts.get(sequence_family, 0)
                >= effective_sequence_family_cap
            ):
                continue
            if not portfolio_group_allowed(uncertain):
                continue
            identities = [
                (
                    diversity_similarity(
                        uncertain["sequence"], sequence_family, sequence, selected_family
                    ),
                    identifier,
                )
                for identifier, sequence, selected_family in selected
            ]
            maximum_identity, _ = max(identities, default=(0.0, ""))
            if maximum_identity >= config.diversity_identity:
                continue
            selection_order = len(selected) + 1
            well = _well(selection_order, config.plate_size)
            selected.append((
                str(uncertain["sequence_id"]), str(uncertain["sequence"]), sequence_family
            ))
            selected_ids.add(str(uncertain["sequence_id"]))
            if family:
                selected_family_counts[family] = selected_family_counts.get(family, 0) + 1
            selected_sequence_family_counts[sequence_family] = (
                selected_sequence_family_counts.get(sequence_family, 0) + 1
            )
            record_portfolio_group(uncertain)
            uncertainty_selected_count += 1
            is_new_coverage_stratum = str(uncertain["sequence_id"]) in new_coverage_stratum_ids
            new_coverage_strata_selected_count += int(is_new_coverage_stratum)
            note = (
                "first-plate coverage-learning slot; adds an evidence/design/mutation stratum"
                if config.rank_profile == "first-plate" and is_new_coverage_stratum
                else "first-plate coverage-learning slot; diversity-qualified sample within a represented stratum"
                if config.rank_profile == "first-plate"
                else "model-uncertainty learning slot; diversity-qualified"
                if int(uncertain["predictive_exploration_heads"] or 0) > 0
                else "model-uncertainty learning slot; diversity-qualified"
                if uncertain["stability_validation_error_80"] is not None
                else "evidence-gap learning slot; diversity-qualified"
            )
            uncertainty_role = "coverage-learning" if config.rank_profile == "first-plate" else "uncertainty"
            selection_rows.append(_selection_payload(
                uncertain, config, selection_order=selection_order,
                campaign_rank=int(uncertain["campaign_rank"]),
                plate_role=uncertainty_role, maximum_identity=maximum_identity,
                note=note,
            ))
            database.execute(
                "UPDATE ranking SET plate_selected = 1, plate_well = ?, plate_role = ?, selection_note = ?, maximum_identity_to_selected = ? WHERE campaign_rank = ?",
                (_ranked_well(selection_order, config.plate_size, config.plate_count), uncertainty_role, note, maximum_identity, uncertain["campaign_rank"]),
            )

    ranked_backfill_count = 0
    if len(selected) < total_capacity:
        backfill_rows = database.execute(
            """
            SELECT r.campaign_rank, c.*, f.sequence_family_id,
                   f.family_representative_id, f.family_identity_to_representative,
                   f.family_assignment_method, f.family_size
            FROM ranking r
            JOIN candidates c USING (sequence_id)
            JOIN sequence_family_assignments f USING (sequence_id)
            WHERE r.eligible = 1 AND r.plate_selected = 0
            ORDER BY r.campaign_rank
            """
        )
        for candidate in backfill_rows:
            if len(selected) >= total_capacity:
                break
            predicted_family = str(candidate["predicted_function"] or "")
            sequence_family = str(candidate["sequence_family_id"])
            if (
                predicted_family and config.maximum_per_family is not None
                and selected_family_counts.get(predicted_family, 0) >= config.maximum_per_family
            ):
                continue
            if (
                effective_sequence_family_cap is not None
                and selected_sequence_family_counts.get(sequence_family, 0)
                >= effective_sequence_family_cap
            ):
                continue
            if not portfolio_group_allowed(candidate):
                continue
            identities = [
                (
                    diversity_similarity(
                        candidate["sequence"], sequence_family, sequence, selected_family
                    ),
                    identifier,
                )
                for identifier, sequence, selected_family in selected
            ]
            maximum_identity, _ = max(identities, default=(0.0, ""))
            if maximum_identity >= config.diversity_identity:
                continue
            selection_order = len(selected) + 1
            selected.append((
                str(candidate["sequence_id"]), str(candidate["sequence"]), sequence_family
            ))
            selected_ids.add(str(candidate["sequence_id"]))
            selected_sequence_family_counts[sequence_family] = (
                selected_sequence_family_counts.get(sequence_family, 0) + 1
            )
            record_portfolio_group(candidate)
            if predicted_family:
                selected_family_counts[predicted_family] = (
                    selected_family_counts.get(predicted_family, 0) + 1
                )
            ranked_backfill_count += 1
            note = "ranked backfill after reserved role shortfall; all diversity and family caps retained"
            selection_rows.append(_selection_payload(
                candidate, config, selection_order=selection_order,
                campaign_rank=int(candidate["campaign_rank"]), plate_role="ranked-backfill",
                maximum_identity=maximum_identity, note=note,
            ))
            database.execute(
                """
                UPDATE ranking SET plate_selected = 1, plate_well = ?, plate_role = ?,
                    selection_note = ?, maximum_identity_to_selected = ?
                WHERE campaign_rank = ?
                """,
                (
                    _ranked_well(selection_order, config.plate_size, config.plate_count),
                    "ranked-backfill", note, maximum_identity, candidate["campaign_rank"],
                ),
            )

    diversity_relaxed_count = 0
    if config.relax_diversity_to_fill and len(selected) < total_capacity:
        for deferred in database.execute(
            """
            SELECT d.*, c.*, f.sequence_family_id,
                   f.family_representative_id, f.family_identity_to_representative,
                   f.family_assignment_method, f.family_size FROM deferred_diversity d
            JOIN candidates c ON c.sequence_id = d.sequence_id
            JOIN sequence_family_assignments f ON f.sequence_id = d.sequence_id
            ORDER BY d.campaign_rank
            """
        ):
            if len(selected) >= total_capacity:
                break
            predicted_family = str(deferred["predicted_function"] or "")
            sequence_family = str(deferred["sequence_family_id"])
            if (
                predicted_family and config.maximum_per_family is not None
                and selected_family_counts.get(predicted_family, 0) >= config.maximum_per_family
            ):
                continue
            if (
                effective_sequence_family_cap is not None
                and selected_sequence_family_counts.get(sequence_family, 0)
                >= effective_sequence_family_cap
            ):
                continue
            if not portfolio_group_allowed(deferred):
                continue
            selection_order = len(selected) + 1
            well = _well(selection_order, config.plate_size)
            selected.append((
                str(deferred["sequence_id"]), str(deferred["sequence"]), sequence_family
            ))
            if predicted_family:
                selected_family_counts[predicted_family] = (
                    selected_family_counts.get(predicted_family, 0) + 1
                )
            selected_sequence_family_counts[sequence_family] = (
                selected_sequence_family_counts.get(sequence_family, 0) + 1
            )
            record_portfolio_group(deferred)
            diversity_relaxed_count += 1
            note = (
                f"diversity threshold relaxed to fill plate; nearest selected sequence "
                f"{deferred['nearest_id']} at {float(deferred['maximum_identity']):.1%} identity"
            )
            selection_rows.append(_selection_payload(
                deferred, config, selection_order=selection_order,
                campaign_rank=int(deferred["campaign_rank"]), plate_role="ranked",
                maximum_identity=float(deferred["maximum_identity"]), note=note,
            ))
            database.execute(
                "UPDATE ranking SET plate_selected = 1, plate_well = ?, plate_role = ?, selection_note = ?, maximum_identity_to_selected = ? WHERE campaign_rank = ?",
                (_ranked_well(selection_order, config.plate_size, config.plate_count), "ranked", note, deferred["maximum_identity"], deferred["campaign_rank"]),
            )
    database.commit()

    ranked_path = destination / "ranked.csv"
    with ranked_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RANKED_FIELDS)
        writer.writeheader()
        query = database.execute(
            """
            SELECT r.*, c.*, f.sequence_family_id, f.family_representative_id,
                   f.family_identity_to_representative, f.family_assignment_method,
                   f.family_size
            FROM ranking r JOIN candidates c USING (sequence_id)
            JOIN sequence_family_assignments f USING (sequence_id)
            ORDER BY r.campaign_rank
            """
        )
        for row in query:
            scale_route = _scale_route(int(row["sequence_length"]))
            # Multi-site interaction geometry is carried in the stored summary
            # rather than a typed column, so the positional candidate insert stays
            # aligned with its CREATE TABLE.
            stored_summary = json.loads(row["summary_json"])
            interaction = {
                field: stored_summary.get(field)
                for field in (
                    "mutation_interaction_status", "mutation_contacting_pair_count",
                    "mutation_buried_contacting_pair_count", "mutation_min_pair_distance_angstrom",
                    "mutation_mean_pair_distance_angstrom",
                    "mutation_contacting_volume_increase_angstrom3",
                    "mutation_contacting_charge_change", "mutation_additivity_assumption_violated",
                )
            }
            writer.writerow({
                **_physicochemical(stored_summary),
                "campaign_rank": row["campaign_rank"],
                "sequence_id": row["sequence_id"],
                "sequence_length": row["sequence_length"],
                "campaign_source_id": row["campaign_source_id"],
                "campaign_backbone_id": row["campaign_backbone_id"],
                **interaction,
                **scale_route,
                "sequence_family_id": row["sequence_family_id"],
                "family_representative_id": row["family_representative_id"],
                "family_identity_to_representative": row["family_identity_to_representative"],
                "family_assignment_method": row["family_assignment_method"],
                "family_size": row["family_size"],
                "eligible_for_purchase": bool(row["eligible"]),
                "exclusion_reasons": row["exclusion_reasons"],
                "evidence_tier": row["evidence_tier"],
                "rank_profile": config.rank_profile,
                "rank_explanation": row["rank_explanation"],
                "exact_duplicate_of": row["exact_duplicate_of"],
                "plate_selected": bool(row["plate_selected"]),
                "plate_well": row["plate_well"],
                "plate_role": row["plate_role"],
                "selection_note": row["selection_note"],
                "maximum_identity_to_selected": row["maximum_identity_to_selected"],
                "protein_sol_score": row["protein_sol_score"],
                "trained_prescreen_status": row["trained_prescreen_status"],
                "trained_prescreen_score": row["trained_prescreen_score"],
                "trained_prescreen_support": row["trained_prescreen_support"],
                "trained_solubility_percent": row["trained_solubility_percent"],
                "trained_solubility_error_80": row["trained_solubility_error_80"],
                "trained_thermal_stability_c": row["trained_thermal_stability_c"],
                "trained_thermal_error_80": row["trained_thermal_error_80"],
                "trained_cross_species_thermal_stability_c": row["trained_cross_species_thermal_stability_c"],
                "trained_cross_species_thermal_error_80": row["trained_cross_species_thermal_error_80"],
                "trained_ecoli_solubility_probability": row["trained_ecoli_solubility_probability"],
                "trained_ecoli_usability_probability": row["trained_ecoli_usability_probability"],
                "trained_production_rank_score": row["trained_production_rank_score"],
                "trained_small_scale_production_probability": row["trained_small_scale_production_probability"],
                "trained_large_scale_purification_probability": row["trained_large_scale_purification_probability"],
                "netsolp_score": row["netsolp_score"],
                "stability_status": row["stability_status"],
                "stability_score": row["stability_score"],
                "stability_validation_error_80": row["stability_validation_error_80"],
                "stability_support": row["stability_support"],
                "calibrated_outcome_status": row["calibrated_outcome_status"],
                "calibrated_outcome_score": row["calibrated_outcome_score"],
                "experimental_evidence_status": row["experimental_evidence_status"],
                "exact_measurement_count": row["exact_measurement_count"],
                "accession_measurement_count": row["accession_measurement_count"],
                "family_measurement_count": row["family_measurement_count"],
                "exact_soluble_fraction_percent": row["exact_soluble_fraction_percent"],
                "exact_soluble_yield_um": row["exact_soluble_yield_um"],
                "variant_class": row["variant_class"],
                "protein_sol_delta": row["protein_sol_delta"],
                "netsolp_delta": row["netsolp_delta"],
                "stability_delta": row["stability_delta"],
                "mutation_stability_status": row["mutation_stability_status"],
                "mutation_stabilizing_score": row["mutation_stabilizing_score"],
                "mutation_stability_effect": row["mutation_stability_effect"],
                "mutation_fitness_status": row["mutation_fitness_status"],
                "mutation_fitness_probability": row["mutation_fitness_probability"],
                "mutation_fitness_rank_score": row["mutation_fitness_rank_score"],
                "mutation_fitness_activity_score": row["mutation_fitness_activity_score"],
                "mutation_fitness_binding_score": row["mutation_fitness_binding_score"],
                "mutation_fitness_expression_score": row["mutation_fitness_expression_score"],
                "mutation_fitness_stability_score": row["mutation_fitness_stability_score"],
                "mutation_fitness_organismal_score": row["mutation_fitness_organismal_score"],
                "mutation_fitness_effect": row["mutation_fitness_effect"],
                "structure_kind": row["structure_kind"],
                "structure_mapped_coverage": row["structure_mapped_coverage"],
                "structure_mapped_identity": row["structure_mapped_identity"],
                "structure_mean_plddt": row["structure_mean_plddt"],
                "structure_interface_mutation_count": row["structure_interface_mutation_count"],
                "structure_buried_mutation_count": row["structure_buried_mutation_count"],
                "structure_ligand_contact_mutation_count": row["structure_ligand_contact_mutation_count"],
                "structure_cofactor_contact_mutation_count": row["structure_cofactor_contact_mutation_count"],
                "structure_ion_contact_mutation_count": row["structure_ion_contact_mutation_count"],
                "structure_fitness_status": row["structure_fitness_status"],
                "structure_fitness_rank_score": row["structure_fitness_rank_score"],
                "structure_fitness_probability": row["structure_fitness_probability"],
                "structure_fitness_activity_score": row["structure_fitness_activity_score"],
                "structure_fitness_binding_score": row["structure_fitness_binding_score"],
                "structure_fitness_expression_score": row["structure_fitness_expression_score"],
                "structure_fitness_stability_score": row["structure_fitness_stability_score"],
                "evolution_fitness_status": row["evolution_fitness_status"],
                "evolution_fitness_rank_score": row["evolution_fitness_rank_score"],
                "evolution_fitness_probability": row["evolution_fitness_probability"],
                "evolution_fitness_activity_score": row["evolution_fitness_activity_score"],
                "evolution_fitness_binding_score": row["evolution_fitness_binding_score"],
                "evolution_fitness_expression_score": row["evolution_fitness_expression_score"],
                "evolution_fitness_stability_score": row["evolution_fitness_stability_score"],
                "ligand_context_status": row["ligand_context_status"],
                "ligand_identity": row["ligand_identity"],
                "ligand_direct_mutation_count": row["ligand_direct_mutation_count"],
                "ligand_first_shell_mutation_count": row["ligand_first_shell_mutation_count"],
                "ligand_second_shell_mutation_count": row["ligand_second_shell_mutation_count"],
                "ligand_catalytic_mutation_count": row["ligand_catalytic_mutation_count"],
                "ligand_context_risk_count": row["ligand_context_risk_count"],
                "predictive_support_status": row["predictive_support_status"],
                "predictive_exploitation_heads": row["predictive_exploitation_heads"],
                "predictive_exploration_heads": row["predictive_exploration_heads"],
                "predictive_abstained_heads": row["predictive_abstained_heads"],
                "mutation_delta_tm_c": row["mutation_delta_tm_c"],
                "mutation_delta_tm_error_80": row["mutation_delta_tm_error_80"],
                "mutation_delta_delta_g_kcal_mol": row["mutation_delta_delta_g_kcal_mol"],
                "mutation_delta_delta_g_error_80": row["mutation_delta_delta_g_error_80"],
                "measured_beneficial_effect_count": row["measured_beneficial_effect_count"],
                "measured_deleterious_effect_count": row["measured_deleterious_effect_count"],
                "measured_activity_log2_fold_change": row["measured_activity_log2_fold_change"],
                "measured_solubility_log2_fold_change": row["measured_solubility_log2_fold_change"],
                "construct_architecture_status": row["construct_architecture_status"],
                "component_count": row["component_count"],
                "unknown_fraction": row["unknown_fraction"],
                "production_context": config.production_context,
                "production_fit": _production_fit(row, config.production_context),
                "predicted_function": row["predicted_function"],
                "function_confidence": row["function_confidence"],
                "function_status": row["function_status"],
                "domain_architecture_status": row["domain_architecture_status"],
                "interpro_match_count": row["interpro_match_count"],
                "binding_hypothesis_count": row["binding_hypothesis_count"],
                "rescue_suggestion_count": row["rescue_suggestion_count"],
                "functional_sites_perturbed": row["functional_sites_perturbed"],
                "signal_peptide_like": None if row["signal_peptide_like"] is None else bool(row["signal_peptide_like"]),
                "high_findings": row["high_findings"],
                "medium_findings": row["medium_findings"],
                "low_findings": row["low_findings"],
                "medium_findings_per_100aa": row["medium_density"],
                "low_findings_per_100aa": row["low_density"],
                "review_status": row["review_status"],
                "first_plate_metadata_score": row["first_plate_metadata_score"] if first_plate_method else None,
                "first_plate_metadata_coverage": row["first_plate_metadata_coverage"] if first_plate_method else None,
                "first_plate_consensus_score": row["first_plate_consensus_score"] if first_plate_method else None,
                "first_plate_mutation_distance": row["first_plate_mutation_distance"] if first_plate_method else None,
                "first_plate_stratum": row["first_plate_stratum"] if first_plate_method else None,
            })

    for item in selection_rows:
        item["plate_number"] = _plate_number(int(item["selection_order"]), config.plate_size)
        item.update(_scale_route(int(item["sequence_length"])))
        family = database.execute(
            "SELECT * FROM sequence_family_assignments WHERE sequence_id = ?",
            (item["sequence_id"],),
        ).fetchone()
        item.update({
            "sequence_family_id": family["sequence_family_id"],
            "family_representative_id": family["family_representative_id"],
            "family_identity_to_representative": family["family_identity_to_representative"],
            "family_assignment_method": family["family_assignment_method"],
            "family_size": family["family_size"],
        })
        if first_plate_method:
            score = database.execute(
                """
                SELECT first_plate_metadata_score, first_plate_metadata_coverage,
                       first_plate_consensus_score, first_plate_mutation_distance,
                       first_plate_stratum FROM candidates WHERE sequence_id = ?
                """,
                (item["sequence_id"],),
            ).fetchone()
            first_plate_values = {
                "first_plate_metadata_score": score[0],
                "first_plate_metadata_coverage": score[1],
                "first_plate_consensus_score": score[2],
                "first_plate_mutation_distance": score[3],
                "first_plate_stratum": score[4],
            }
        else:
            first_plate_values = {
                "first_plate_metadata_score": None,
                "first_plate_metadata_coverage": None,
                "first_plate_consensus_score": None,
                "first_plate_mutation_distance": None,
                "first_plate_stratum": None,
            }
        item.update(first_plate_values)
    plate_path = destination / "plate-96.csv"
    with plate_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=PLATE_FIELDS)
        writer.writeheader()
        writer.writerows(selection_rows)
    fasta_path = destination / "plate-96.fasta"
    fasta_path.write_text(
        "".join(
            f">{item['sequence_id']} plate={item['plate_number']} well={item['well']} campaign_rank={item['campaign_rank']}\n"
            f"{_wrap_fasta(str(item['sequence']))}\n"
            for item in selection_rows
        ),
        encoding="utf-8",
        newline="",
    )
    plates_dir = destination / "plates"
    plates_dir.mkdir(exist_ok=True)
    plate_outputs: list[dict[str, str | int]] = []
    for plate_number in range(1, config.plate_count + 1):
        rows = [item for item in selection_rows if item["plate_number"] == plate_number]
        plate_csv = plates_dir / f"plate-{plate_number:03d}.csv"
        with plate_csv.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=PLATE_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        plate_fasta = plates_dir / f"plate-{plate_number:03d}.fasta"
        plate_fasta.write_text(
            "".join(
                f">{item['sequence_id']} plate={plate_number} well={item['well']} campaign_rank={item['campaign_rank']}\n"
                f"{_wrap_fasta(str(item['sequence']))}\n"
                for item in rows
            ),
            encoding="utf-8", newline="",
        )
        plate_outputs.append({
            "plate_number": plate_number,
            "selected_count": len(rows),
            "csv": str(plate_csv.relative_to(destination)),
            "fasta": str(plate_fasta.relative_to(destination)),
        })
    family_summary_path = destination / "sequence-families.csv"
    write_family_summary(database, family_summary_path)
    first_plate_scorecard_path: Path | None = None
    if first_plate_method is not None:
        first_plate_scorecard_path = destination / "first-plate-scorecard.csv"
        write_first_plate_scorecard(database, first_plate_scorecard_path)
    first_plate_plan_path: Path | None = None
    first_plate_plan_summary_path: Path | None = None
    if first_plate_plan is not None:
        first_plate_plan["realized"] = {
            "selected_count": len(selection_rows),
            "control_count": sum(row["plate_role"] == "control" for row in selection_rows),
            "exploitation_count": sum(row["plate_role"] == "ranked" for row in selection_rows),
            "family_diversity_count": family_diversity_selected_count,
            "backbone_diversity_count": backbone_diversity_selected_count,
            "coverage_learning_count": uncertainty_selected_count,
            "ranked_backfill_count": ranked_backfill_count,
            "new_coverage_strata_count": new_coverage_strata_selected_count,
            "shortfall": max(0, total_capacity - len(selection_rows)),
        }
        first_plate_plan_path = destination / "first-plate-plan.json"
        first_plate_plan_path.write_text(
            json.dumps(first_plate_plan, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="",
        )
        first_plate_plan_summary_path = destination / "first-plate-plan.md"
        write_first_plate_plan_markdown(first_plate_plan, first_plate_plan_summary_path)
    public_first_plate_method = None
    if first_plate_method is not None:
        public_first_plate_method = {
            key: value for key, value in first_plate_method.items()
            if key not in {"consensus_sequence", "family_consensus_sequences"}
        }
        consensus = first_plate_method.get("consensus_sequence")
        public_first_plate_method["consensus_sha256"] = (
            hashlib.sha256(str(consensus).encode("ascii")).hexdigest()
            if consensus else None
        )
        public_first_plate_method["family_consensus_sha256"] = {
            family: hashlib.sha256(sequence.encode("ascii")).hexdigest()
            for family, sequence in first_plate_method.get("family_consensus_sequences", {}).items()
        }
    return {
        "ranked": ranked_path,
        "plate": plate_path,
        "plate_fasta": fasta_path,
        "plates": plate_outputs,
        "family_summary": family_summary_path,
        "first_plate_scorecard": first_plate_scorecard_path,
        "first_plate_plan_path": first_plate_plan_path,
        "first_plate_plan_summary_path": first_plate_plan_summary_path,
        "first_plate_plan": first_plate_plan,
        "first_plate_method": public_first_plate_method,
        "family_clustering": family_stats,
        "eligible_count": eligible_count,
        "selected_count": len(selection_rows),
        "exact_duplicate_count": exact_duplicate_count,
        "diversity_relaxed_count": diversity_relaxed_count,
        "uncertainty_selected_count": uncertainty_selected_count,
        "coverage_learning_selected_count": (
            uncertainty_selected_count if config.rank_profile == "first-plate" else 0
        ),
        "new_coverage_strata_selected_count": new_coverage_strata_selected_count,
        "family_diversity_selected_count": family_diversity_selected_count,
        "backbone_diversity_selected_count": backbone_diversity_selected_count,
        "requested_backbone_representation_slots": requested_backbone_slots,
        "ranked_backfill_count": ranked_backfill_count,
        "selected_by_backbone": dict(sorted(selected_backbone_counts.items())),
        "selected_by_source": dict(sorted(selected_source_counts.items())),
        "objective_evidence": _objective_evidence_summary(
            database, config.campaign_objective
        ),
        "effective_maximum_per_sequence_family": effective_sequence_family_cap,
        "effective_family_diversity_slots": effective_family_diversity_slots,
        "effective_coverage_learning_slots": effective_uncertainty_slots,
        "portfolio_policy": config.portfolio_policy,
        "requested_control_count": len(control_ids),
        "selected_control_count": sum(row["plate_role"] == "control" for row in selection_rows),
        "missing_or_ineligible_control_ids": sorted(control_ids - selected_ids),
        "requested_count": total_capacity,
        "shortfall": max(0, total_capacity - len(selection_rows)),
        "diversity_comparison_policy": (
            "Jaccard similarity of mutations relative to the same-campaign model consensus; "
            "invariant scaffold identity does not suppress distinct variant designs"
            if config.sequence_outcome_model_path else
            "Jaccard similarity of mutations relative to an automatically detected first-plate library consensus; "
            "invariant scaffold identity does not suppress distinct variant designs"
            if variant_diversity_reference is not None else
            "mutation-set Jaccard within automatically detected related first-plate sequence families; "
            "whole-sequence diversity remains in force between families"
            if first_plate_family_references else
            "exact for identical, equal-length and bounded global alignments; exact for embedded "
            "components; deterministic bounded MinHash estimate for oversized unequal pairs"
        ),
    }
