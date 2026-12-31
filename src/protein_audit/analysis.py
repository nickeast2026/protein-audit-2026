"""Scientific analysis orchestration with no network access."""

from __future__ import annotations

from .annotations import annotate_construct, masked_low_complexity_regions
from .construct_architecture import construct_architecture_evidence
from .domain_architecture import domain_architecture_evidence
from .liabilities import scan_liabilities
from .functional import functional_evidence, load_functional_asset
from .function_summary import integrated_function_evidence
from .function_pack import load_function_asset_context
from .interpro import interpro_evidence
from .evidence_db import experimental_evidence_metric
from .metrics import calculate_metrics
from .mutation_effect import mutation_effect_evidence
from .models import AnalysisResult, AuditConfig, MetricResult, SequenceRecord
from .netsolp import netsolp_metrics
from .pfam import pfam_evidence
from .protease import protease_metrics
from .protein_sol import protein_sol_metrics
from .sequence import compare_sequences
from .scale import sequence_scale_metric
from .sequence_function import infer_sequence_function
from .signal import signal_peptide_evidence
from .stability import miniprotein_stability_metrics
from .developability import developability_metrics
from .structure import structure_evidence
from .structure_fitness import structure_mutation_metric
from .uncertainty import uncertainty_summary_metric
from .ligand_context import ligand_context_evidence
from .evolution_fitness import evolution_structure_metric


def analyze_record(
    record: SequenceRecord,
    *,
    config: AuditConfig | None = None,
    reference: SequenceRecord | None = None,
) -> AnalysisResult:
    config = config or AuditConfig()
    comparison = None
    if reference is not None:
        comparison = compare_sequences(reference.sequence, record.sequence)
        comparison["reference_id"] = reference.identifier
    structure_metrics, structure_annotations, structure_findings, structure_context = structure_evidence(
        record,
        reference,
        comparison,
        structure_path=config.structure_path,
        structure_data=config.structure_data,
        structure_kind=config.structure_kind,
        structure_chain=config.structure_chain,
    )
    structure_fitness_reference = reference
    functional_asset = load_functional_asset(
        config.functional_annotations_path,
        config.functional_annotations_data,
    )
    function_metrics, function_annotations, function_findings = functional_evidence(
        record,
        reference,
        functional_asset,
        structure_context,
    )
    pfam_metrics, pfam_annotations, pfam_findings = pfam_evidence(
        record,
        reference,
        comparison,
        pfam_hmm_path=config.pfam_hmm_path,
        pfam_metadata_path=config.pfam_metadata_path,
        hmmscan_path=config.hmmscan_path,
    )
    function_library, function_pack = load_function_asset_context(
        config.function_library_path,
        config.function_library_data,
    )
    inferred_metrics, inferred_annotations, inferred_findings = infer_sequence_function(
        record,
        function_library,
    )
    interpro_metrics, interpro_annotations = interpro_evidence(
        record,
        config.interpro_tsv_path,
    )
    if structure_context is None and function_pack and inferred_metrics:
        best = inferred_metrics[0].value.get("best_hypothesis")
        pack_asset = (function_pack.get("reference_assets") or {}).get(
            str((best or {}).get("entry_id") or "")
        )
        if (
            best
            and best.get("relationship_tier") in {"strong", "moderate"}
            and pack_asset
            and pack_asset.get("structure")
        ):
            try:
                pack_reference = SequenceRecord(
                    identifier=str(best["entry_id"]),
                    sequence=str(next(
                        entry["reference_sequence"]
                        for entry in function_library["entries"]
                        if entry["entry_id"] == best["entry_id"]
                    )),
                )
                pack_comparison = compare_sequences(pack_reference.sequence, record.sequence)
                pack_structure_metrics, pack_structure_annotations, pack_structure_findings, structure_context = structure_evidence(
                    record,
                    pack_reference,
                    pack_comparison,
                    structure_path=None,
                    structure_data=str(pack_asset["structure"]),
                    structure_kind=str(pack_asset.get("structure_kind") or "auto"),
                    structure_chain=pack_asset.get("structure_chain"),
                )
                structure_fitness_reference = pack_reference
                for metric in pack_structure_metrics:
                    if isinstance(metric.value, dict):
                        metric.value["source"] = "function_pack"
                        metric.value["source_reference_id"] = best["entry_id"]
                        metric.value["source_relationship_tier"] = best["relationship_tier"]
                structure_metrics.extend(pack_structure_metrics)
                structure_annotations.extend(pack_structure_annotations)
                structure_findings.extend(pack_structure_findings)
            except (RuntimeError, ValueError) as exc:
                inferred_metrics.append(MetricResult(
                    metric_id="function_pack_structure_status",
                    label="Function Pack structure status",
                    value={"status": "unavailable", "reason": str(exc), "entry_id": best["entry_id"]},
                    unit=None,
                    method="isolated validation of the best Function Pack reference structure",
                    applicability="optional structural context; sequence-function inference remains available",
                    evidence_level="asset validation status",
                ))
    if structure_context is not None and structure_fitness_reference is not None:
        structure_metrics.append(structure_mutation_metric(
            structure_fitness_reference.sequence,
            record.sequence,
            structure_context,
            model_path=config.structure_fitness_model_path,
        ))
        if config.evolution_profile_path:
            structure_metrics.append(evolution_structure_metric(
                structure_fitness_reference.sequence,
                record.sequence,
                structure_context,
                profile_path=config.evolution_profile_path,
                model_path=config.evolution_fitness_model_path,
            ))
    ligand_metrics, ligand_findings = ligand_context_evidence(
        record,
        structure_fitness_reference,
        structure_context,
        context_path=config.ligand_context_path,
        context_data=config.ligand_context_data,
    )
    annotations = annotate_construct(record.sequence)
    signal_metric, signal_annotations = signal_peptide_evidence(record.sequence)
    annotations.extend(signal_annotations)
    annotations.extend(structure_annotations)
    annotations.extend(function_annotations)
    annotations.extend(pfam_annotations)
    annotations.extend(inferred_annotations)
    annotations.extend(interpro_annotations)
    metrics = [sequence_scale_metric(record.sequence)]
    metrics.extend(calculate_metrics(record.sequence, ph=config.ph))
    metrics.extend(protein_sol_metrics(record.sequence))
    metrics.extend(miniprotein_stability_metrics(
        record.sequence, model_path=config.miniprotein_stability_model_path
    ))
    metrics.extend(developability_metrics(
        record.sequence, model_path=config.developability_model_path
    ))
    metrics.extend(protease_metrics(record.sequence))
    metrics.append(signal_metric)
    metrics.extend(netsolp_metrics(record.sequence, config.netsolp_model_path))
    metrics.extend(structure_metrics)
    metrics.extend(ligand_metrics)
    metrics.extend(function_metrics)
    metrics.extend(pfam_metrics)
    metrics.extend(inferred_metrics)
    metrics.extend(interpro_metrics)
    architecture_metrics, architecture_findings = domain_architecture_evidence(metrics)
    metrics.extend(architecture_metrics)
    construct_metrics, construct_annotations, construct_findings = construct_architecture_evidence(
        record, metrics, annotations, reference,
        stability_model_path=config.miniprotein_stability_model_path,
    )
    metrics.extend(construct_metrics)
    annotations.extend(construct_annotations)
    metrics.append(integrated_function_evidence(metrics))
    experimental_metric = experimental_evidence_metric(
        record, metrics, config.evidence_database_path
    )
    if experimental_metric is not None:
        metrics.append(experimental_metric)
    mutation_metrics, mutation_findings = mutation_effect_evidence(
        record, reference, comparison, metrics, config
    )
    metrics.extend(mutation_metrics)
    metrics.append(uncertainty_summary_metric(metrics))
    findings = scan_liabilities(
        record.sequence,
        config,
        masked_low_complexity=masked_low_complexity_regions(annotations),
    )
    findings.extend(structure_findings)
    findings.extend(ligand_findings)
    findings.extend(function_findings)
    findings.extend(pfam_findings)
    findings.extend(inferred_findings)
    findings.extend(architecture_findings)
    findings.extend(construct_findings)
    findings.extend(mutation_findings)
    return AnalysisResult(
        record=record,
        metrics=metrics,
        findings=sorted(findings, key=lambda item: (item.start or 0, item.rule_id, item.title)),
        annotations=sorted(annotations, key=lambda item: (item.start, item.end, item.annotation_id)),
        comparison=comparison,
    )


def analyze_records(
    records: list[SequenceRecord],
    *,
    config: AuditConfig | None = None,
    reference: SequenceRecord | None = None,
) -> list[AnalysisResult]:
    config = config or AuditConfig()
    return [analyze_record(record, config=config, reference=reference) for record in records]
