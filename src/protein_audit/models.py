"""Versioned data models used by the scientific core and every interface."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


SCHEMA_VERSION = "1.18"


@dataclass(frozen=True)
class SequenceRecord:
    identifier: str
    sequence: str
    description: str = ""


@dataclass(frozen=True)
class MetricResult:
    metric_id: str
    label: str
    value: Any
    unit: str | None
    method: str
    applicability: str
    evidence_level: str
    citation_keys: tuple[str, ...] = ()
    notes: str | None = None


@dataclass(frozen=True)
class Finding:
    rule_id: str
    category: str
    severity: str
    title: str
    description: str
    start: int | None = None
    end: int | None = None
    matched_sequence: str | None = None
    evidence_level: str = "heuristic"
    citation_keys: tuple[str, ...] = ()


@dataclass(frozen=True)
class Annotation:
    annotation_id: str
    category: str
    label: str
    description: str
    start: int
    end: int
    matched_sequence: str
    confidence: str
    evidence_level: str
    citation_keys: tuple[str, ...] = ()
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class AnalysisResult:
    record: SequenceRecord
    metrics: list[MetricResult]
    findings: list[Finding]
    annotations: list[Annotation] = field(default_factory=list)
    comparison: dict[str, Any] | None = None
    schema_version: str = SCHEMA_VERSION

    def metric_map(self) -> dict[str, MetricResult]:
        return {metric.metric_id: metric for metric in self.metrics}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class AuditConfig:
    ph: float = 7.0
    allow_ambiguous: bool = False
    hydrophobic_window: int = 9
    hydrophobic_min_count: int = 7
    low_complexity_window: int = 12
    low_complexity_entropy: float = 2.0
    homopolymer_min_run: int = 5
    netsolp_model_path: str | None = None
    miniprotein_stability_model_path: str | None = None
    developability_model_path: str | None = None
    mutation_stability_model_path: str | None = None
    mutation_fitness_model_path: str | None = None
    mutation_assay_temperature_c: float | None = None
    structure_mutation_results_path: str | None = None
    structure_fitness_model_path: str | None = None
    pfam_hmm_path: str | None = None
    pfam_metadata_path: str | None = None
    hmmscan_path: str | None = None
    interpro_tsv_path: str | None = None
    evidence_database_path: str | None = None
    function_library_path: str | None = None
    function_library_data: str | None = field(default=None, repr=False, compare=False)
    reference_bundle_path: str | None = None
    functional_annotations_path: str | None = None
    functional_annotations_data: str | None = field(default=None, repr=False, compare=False)
    structure_path: str | None = None
    structure_data: str | None = field(default=None, repr=False, compare=False)
    structure_kind: str = "auto"
    structure_chain: str | None = None
    ligand_context_path: str | None = None
    ligand_context_data: str | None = field(default=None, repr=False, compare=False)
    evolution_profile_path: str | None = None
    evolution_fitness_model_path: str | None = None

    def __post_init__(self) -> None:
        if not 0.0 <= self.ph <= 14.0:
            raise ValueError("pH must be between 0 and 14")
        if self.hydrophobic_min_count > self.hydrophobic_window:
            raise ValueError("hydrophobic_min_count cannot exceed hydrophobic_window")
        if self.low_complexity_window < 2:
            raise ValueError("low_complexity_window must be at least 2")
        if self.structure_kind not in {"auto", "experimental", "alphafold"}:
            raise ValueError("structure_kind must be auto, experimental or alphafold")
        if (
            self.mutation_assay_temperature_c is not None
            and not -20.0 <= self.mutation_assay_temperature_c <= 150.0
        ):
            raise ValueError("mutation assay temperature must be between -20 and 150 C")


@dataclass(frozen=True)
class PanelConfig:
    size: int = 24
    cluster_identity: float = 0.90
    maximum_high_findings: int | None = None
    maximum_medium_findings: int | None = None
    fixed_positions: dict[int, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.size < 1:
            raise ValueError("panel size must be positive")
        if not 0.0 <= self.cluster_identity <= 1.0:
            raise ValueError("cluster_identity must be between 0 and 1")
        for position, residue in self.fixed_positions.items():
            if position < 1 or len(residue) != 1:
                raise ValueError("fixed positions use 1-based positions and one-letter residues")


@dataclass
class PanelSelection:
    requested_size: int
    selected_ids: list[str]
    eligible_ids: list[str]
    excluded: dict[str, list[str]]
    cluster_by_id: dict[str, int]
    selection_details: dict[str, dict[str, Any]]
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
