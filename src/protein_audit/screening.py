"""Memory-bounded screening for arbitrarily large unlabeled FASTA collections."""

from __future__ import annotations

import csv
import gzip
import hashlib
import json
import sqlite3
from collections import Counter, deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator

from . import __version__
from .analysis import analyze_record
from .campaign import CampaignConfig, add_candidate, initialize_candidate_table, rank_and_select_campaign
from .calibration import apply_outcome_calibration
from .campaign_model import apply_campaign_model
from .constants import CITATIONS
from .models import AuditConfig, SCHEMA_VERSION, SequenceRecord
from .mutation_fitness import (
    mutation_label_from_sequences,
    parse_proteingym_mutations,
)
from .reporting import build_summary_rows
from .sequence import SequenceValidationError, iter_fasta


SCREEN_SUMMARY_FIELDS = [
    "sequence_number", "sequence_id", "sequence_length", "sequence_scale_class",
    "analysis_strategy", "sequence_family_id", "family_representative_id",
    "campaign_source_id", "campaign_backbone_id",
    "family_identity_to_representative", "family_assignment_method", "family_size",
    "review_status",
    "molecular_weight_average", "theoretical_pi", "net_charge", "gravy",
    "aliphatic_index", "instability_index",
    "extinction_coefficient_reduced", "extinction_coefficient_oxidized",
    "protein_sol_score", "trained_prescreen_status", "trained_prescreen_score",
    "trained_prescreen_support", "trained_solubility_percent", "trained_solubility_error_80",
    "trained_thermal_stability_c", "trained_thermal_error_80",
    "trained_cross_species_thermal_stability_c", "trained_cross_species_thermal_error_80",
    "trained_ecoli_solubility_probability", "trained_ecoli_usability_probability",
    "trained_production_rank_score",
    "trained_small_scale_production_probability", "trained_large_scale_purification_probability",
    "netsolp_score", "stability_status", "stability_score",
    "stability_validation_error_80", "stability_support", "calibrated_outcome_status",
    "predictive_support_status", "predictive_exploitation_heads",
    "predictive_exploration_heads", "predictive_abstained_heads",
    "calibrated_outcome_score", "experimental_evidence_status",
    "exact_measurement_count", "accession_measurement_count", "family_measurement_count",
    "exact_soluble_fraction_percent", "exact_soluble_yield_um",
    "predicted_function", "function_confidence",
    "function_status", "domain_architecture_status", "binding_hypothesis_count",
    "rescue_suggestion_count", "functional_sites_perturbed", "interpro_match_count",
    "construct_architecture_status", "component_count", "unknown_fraction", "junction_count",
    "mutation_effect_status", "variant_class", "protein_sol_delta", "netsolp_delta", "stability_delta",
    "mutation_interaction_status", "mutation_contacting_pair_count",
    "mutation_buried_contacting_pair_count", "mutation_min_pair_distance_angstrom",
    "mutation_mean_pair_distance_angstrom", "mutation_contacting_volume_increase_angstrom3",
    "mutation_contacting_charge_change", "mutation_additivity_assumption_violated",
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
    "signal_peptide_like", "high_findings",
    "medium_findings", "low_findings",
]


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _public_config(config: AuditConfig) -> dict[str, Any]:
    values = asdict(config)
    for key in (
        "netsolp_model_path", "pfam_hmm_path", "pfam_metadata_path", "hmmscan_path",
        "interpro_tsv_path", "evidence_database_path", "function_library_path", "reference_bundle_path", "functional_annotations_path",
        "miniprotein_stability_model_path", "developability_model_path", "mutation_stability_model_path",
        "mutation_fitness_model_path",
        "structure_fitness_model_path",
        "structure_mutation_results_path",
        "structure_path",
        "ligand_context_path",
        "evolution_profile_path", "evolution_fitness_model_path",
    ):
        if values.get(key):
            values[key] = Path(str(values[key])).name
    for key in ("function_library_data", "functional_annotations_data", "structure_data", "ligand_context_data"):
        data = values.get(key)
        if data:
            encoded = str(data).encode("utf-8")
            values[key] = {"embedded_sha256": hashlib.sha256(encoded).hexdigest(), "bytes": len(encoded)}
    return values


def _public_campaign_config(config: CampaignConfig) -> dict[str, Any]:
    values = asdict(config)
    for key, configured in (
        ("outcome_calibration_path", config.outcome_calibration_path),
        ("sequence_outcome_model_path", config.sequence_outcome_model_path),
        ("candidate_metadata_path", config.candidate_metadata_path),
    ):
        if not configured:
            continue
        source = Path(configured)
        values[key] = {
            "name": source.name, "bytes": source.stat().st_size,
            "sha256": _file_sha256(source),
        }
    return values


def _analyzed_records(
    records,
    *,
    config: AuditConfig,
    reference: SequenceRecord | None,
    workers: int,
    context_resolver: Callable[[SequenceRecord], tuple[AuditConfig, SequenceRecord | None]] | None = None,
):
    """Analyze in deterministic order with bounded in-flight work."""
    if workers == 1:
        for record in records:
            local_config, local_reference = (
                context_resolver(record) if context_resolver else (config, reference)
            )
            yield record, analyze_record(
                record, config=local_config, reference=local_reference
            )
        return
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="protein-audit") as executor:
        pending: deque[tuple[SequenceRecord, Future]] = deque()
        iterator = iter(records)
        exhausted = False
        while pending or not exhausted:
            while not exhausted and len(pending) < workers * 2:
                try:
                    record = next(iterator)
                except StopIteration:
                    exhausted = True
                    break
                local_config, local_reference = (
                    context_resolver(record) if context_resolver else (config, reference)
                )
                pending.append((record, executor.submit(
                    analyze_record, record, config=local_config, reference=local_reference
                )))
            if pending:
                record, future = pending.popleft()
                yield record, future.result()


def _write_resume_state(path: Path, state: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline=""
    )
    temporary.replace(path)


def _enrich_summary_with_families(
    path: Path,
    database: sqlite3.Connection,
    fieldnames: list[str] = SCREEN_SUMMARY_FIELDS,
) -> None:
    """Stream family assignments into the already written compact summary."""
    enriched = path.with_suffix(path.suffix + ".families")
    families = database.execute(
        """
        SELECT c.sequence_id, f.sequence_family_id, f.family_representative_id,
               f.family_identity_to_representative, f.family_assignment_method,
               f.family_size
        FROM candidates c JOIN sequence_family_assignments f USING (sequence_id)
        ORDER BY c.sequence_number
        """
    )
    with path.open("r", encoding="utf-8", newline="") as source, enriched.open(
        "x", encoding="utf-8", newline=""
    ) as target:
        reader = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=fieldnames)
        writer.writeheader()
        for summary_row, family_row in zip(reader, families, strict=True):
            if summary_row["sequence_id"] != family_row["sequence_id"]:
                raise RuntimeError("summary/family sequence order mismatch")
            summary_row.update({
                "sequence_family_id": family_row["sequence_family_id"],
                "family_representative_id": family_row["family_representative_id"],
                "family_identity_to_representative": family_row["family_identity_to_representative"],
                "family_assignment_method": family_row["family_assignment_method"],
                "family_size": family_row["family_size"],
            })
            writer.writerow(summary_row)
    enriched.replace(path)


def restrict_records_to_positions(
    records: Iterable[SequenceRecord],
    reference: SequenceRecord | None,
    positions: frozenset[int],
) -> Iterator[SequenceRecord]:
    """Keep only candidates whose substitutions all fall on `positions`.

    A ranker trained on mutational tolerance selects away from a functional
    site, because a buried contacting residue is exactly where a substitution is
    most likely to break something. That is the model working correctly and it is
    not what a site-directed campaign wants to buy.

    Restricting the library is what targets a site, and it belongs here rather
    than among the campaign gates: a gate analyses every candidate before
    discarding it, and analysis is the expensive part, so filtering first makes
    the screen cost what the filtered library costs rather than what the whole
    one does.

    "All substitutions on listed positions" rather than "any", so the flag means
    "vary only these residues" - what a site-directed campaign wants. For a
    single-substitution library the two are identical.
    """

    if reference is None:
        raise ValueError("restrict_positions needs a reference sequence")
    for record in records:
        label = mutation_label_from_sequences(reference.sequence, record.sequence)
        if label is None:
            continue
        mutated = {position for position, _, _ in parse_proteingym_mutations(label)}
        if mutated and mutated <= positions:
            yield record



def screen_fasta(
    fasta_path: str | Path,
    output_dir: str | Path,
    *,
    config: AuditConfig,
    reference: SequenceRecord | None = None,
    campaign_config: CampaignConfig | None = None,
    results_format: str = "jsonl.gz",
    progress_every: int = 100,
    progress: Callable[[int, str], None] | None = None,
    workers: int = 1,
    resume: bool = False,
    checkpoint_every: int = 1000,
    context_resolver: Callable[[SequenceRecord], tuple[AuditConfig, SequenceRecord | None]] | None = None,
    restrict_positions: frozenset[int] | None = None,
    portfolio_resolver: Callable[[SequenceRecord], dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Analyze, rank and plate a campaign without retaining full results in memory."""
    if restrict_positions and reference is None:
        raise ValueError(
            "restrict_positions needs a reference sequence to compare against"
        )
    if progress_every < 0:
        raise ValueError("progress_every cannot be negative")
    if results_format not in {"jsonl", "jsonl.gz", "none"}:
        raise ValueError("results_format must be jsonl, jsonl.gz or none")
    if workers < 1:
        raise ValueError("workers must be positive")
    if checkpoint_every < 1:
        raise ValueError("checkpoint_every must be positive")
    if resume and results_format != "none":
        raise ValueError("resumable screening currently requires results_format='none'")
    campaign_config = campaign_config or CampaignConfig()
    source = Path(fasta_path)
    if not source.is_file():
        raise ValueError(f"FASTA file does not exist: {source}")
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    results_name = "results.jsonl.gz" if results_format == "jsonl.gz" else "results.jsonl"
    partial_jsonl = destination / f"{results_name}.partial"
    partial_csv = destination / "summary.csv.partial"
    identifier_db = destination / ".sequence-identifiers.partial.sqlite3"
    final_jsonl = destination / results_name
    final_csv = destination / "summary.csv"
    manifest_path = destination / "manifest.json"
    resume_state_path = destination / ".screen-resume.json"
    source_sha256 = _file_sha256(source)
    resumed = False
    state: dict[str, Any] = {}
    if resume and resume_state_path.is_file() and identifier_db.is_file():
        state = json.loads(resume_state_path.read_text(encoding="utf-8"))
        if state.get("source_sha256") != source_sha256 or state.get("source_bytes") != source.stat().st_size:
            raise ValueError("resume state does not match the current FASTA input")
        resumed = True
    else:
        for temporary in (partial_jsonl, partial_csv, identifier_db, resume_state_path):
            if temporary.exists():
                temporary.unlink()

    count = int(state.get("sequence_count", 0))
    residue_count = int(state.get("residue_count", 0))
    severity_counts: Counter[str] = Counter(state.get("finding_counts", {}))
    confidence_counts: Counter[str] = Counter(state.get("function_confidence_counts", {}))
    function_status_counts: Counter[str] = Counter(state.get("function_status_counts", {}))
    citation_keys: set[str] = set(state.get("citation_keys", []))
    campaign_outcome: dict[str, Any] | None = None
    database = sqlite3.connect(identifier_db)
    try:
        if resumed:
            database.execute("DROP TABLE IF EXISTS ranking")
            database.execute("DROP TABLE IF EXISTS sequence_representatives")
            database.execute("DROP TABLE IF EXISTS deferred_diversity")
            database.execute("DELETE FROM candidates WHERE sequence_number > ?", (count,))
            database.commit()
        else:
            initialize_candidate_table(database)
            if resume:
                _write_resume_state(resume_state_path, {
                    "schema_version": "protein-audit-screen-resume/1.0",
                    "source_sha256": source_sha256,
                    "source_bytes": source.stat().st_size,
                    "sequence_count": 0,
                    "residue_count": 0,
                    "finding_counts": {},
                    "function_confidence_counts": {},
                    "function_status_counts": {},
                    "citation_keys": [],
                })
        if results_format == "jsonl.gz":
            jsonl_context = gzip.open(partial_jsonl, "xt", encoding="utf-8", newline="")
        elif results_format == "jsonl":
            jsonl_context = partial_jsonl.open("x", encoding="utf-8", newline="")
        else:
            jsonl_context = None
        if partial_csv.exists():
            partial_csv.unlink()
        with partial_csv.open("x", encoding="utf-8", newline="") as csv_handle:
            writer = csv.DictWriter(csv_handle, fieldnames=SCREEN_SUMMARY_FIELDS)
            writer.writeheader()
            if resumed:
                for stored in database.execute(
                    "SELECT summary_json FROM candidates ORDER BY sequence_number"
                ):
                    writer.writerow(json.loads(stored[0]))
            try:
                records = iter_fasta(
                    source, allow_ambiguous=config.allow_ambiguous, check_duplicates=False
                )
                if restrict_positions:
                    records = restrict_records_to_positions(
                        records, reference, restrict_positions
                    )
                for skipped in range(count):
                    try:
                        next(records)
                    except StopIteration as exc:
                        raise ValueError(
                            "resume state contains more records than the current FASTA"
                        ) from exc
                for record, result in _analyzed_records(
                    records, config=config, reference=reference, workers=workers,
                    context_resolver=context_resolver,
                ):
                    count += 1
                    residue_count += len(record.sequence)
                    if jsonl_context is not None:
                        jsonl_context.write(json.dumps(result.to_dict(), sort_keys=True, ensure_ascii=False) + "\n")
                    summary = build_summary_rows([result], None)[0]
                    calibration = (
                        apply_campaign_model(
                            record.sequence, campaign_config.sequence_outcome_model_path
                        )
                        if campaign_config.sequence_outcome_model_path
                        else apply_outcome_calibration(
                            summary, campaign_config.outcome_calibration_path
                        )
                    )
                    summary["calibrated_outcome_status"] = calibration["status"]
                    summary["calibrated_outcome_score"] = calibration.get("score")
                    summary_row = {
                        "sequence_number": count,
                        "sequence_id": record.identifier,
                        "sequence_length": len(record.sequence),
                        **{key: summary.get(key) for key in SCREEN_SUMMARY_FIELDS if key not in {"sequence_number", "sequence_id", "sequence_length"}},
                    }
                    if portfolio_resolver is not None:
                        summary_row.update(portfolio_resolver(record))
                    try:
                        add_candidate(
                            database,
                            sequence_number=count,
                            sequence_id=record.identifier,
                            sequence=record.sequence,
                            description=record.description,
                            summary=summary_row,
                        )
                    except sqlite3.IntegrityError as exc:
                        raise SequenceValidationError(f"duplicate FASTA identifier: {record.identifier}") from exc
                    writer.writerow(summary_row)
                    for finding in result.findings:
                        severity_counts[finding.severity] += 1
                    confidence_counts[str(summary.get("function_confidence") or "no_call")] += 1
                    function_status_counts[str(summary.get("function_status") or "not_assessed")] += 1
                    for item in [*result.metrics, *result.findings, *result.annotations]:
                        citation_keys.update(item.citation_keys)
                    if count % checkpoint_every == 0:
                        database.commit()
                        if resume:
                            _write_resume_state(resume_state_path, {
                                "schema_version": "protein-audit-screen-resume/1.0",
                                "source_sha256": source_sha256,
                                "source_bytes": source.stat().st_size,
                                "sequence_count": count,
                                "residue_count": residue_count,
                                "finding_counts": dict(severity_counts),
                                "function_confidence_counts": dict(confidence_counts),
                                "function_status_counts": dict(function_status_counts),
                                "citation_keys": sorted(citation_keys),
                            })
                    if progress and progress_every and count % progress_every == 0:
                        progress(count, record.identifier)
            finally:
                if jsonl_context is not None:
                    jsonl_context.close()
        database.commit()
        campaign_outcome = rank_and_select_campaign(
            database, destination, campaign_config,
            reference_sequence=reference.sequence if reference is not None else None,
            evolution_profile_supplied=bool(config.evolution_profile_path),
        )
        _enrich_summary_with_families(partial_csv, database)
    except Exception:
        database.close()
        if not resume:
            for temporary in (
                partial_jsonl, partial_csv, identifier_db,
                destination / "ranked.csv", destination / "plate-96.csv", destination / "plate-96.fasta",
            ):
                if temporary.exists():
                    temporary.unlink()
        raise
    finally:
        try:
            database.close()
        except sqlite3.Error:
            pass
    if identifier_db.exists():
        identifier_db.unlink()
    if resume_state_path.exists():
        resume_state_path.unlink()
    if results_format != "none":
        partial_jsonl.replace(final_jsonl)
    partial_csv.replace(final_csv)
    manifest = {
        "schema_version": "protein-audit-stream-screen/1.0",
        "result_schema_version": SCHEMA_VERSION,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "package": "protein-audit",
        "package_version": __version__,
        "execution_policy": {
            "network_access": "none",
            "remote_sequence_submission": False,
            "memory_model": (
                "the Function Pack, one analyzed result and the selected plate are retained in memory; "
                "candidate ranking and duplicate checks use temporary SQLite"
            ),
            "workers": workers,
            "resumed_from_checkpoint": resumed,
            "checkpoint_every": checkpoint_every if resume else None,
        },
        "input": {
            "name": source.name,
            "bytes": source.stat().st_size,
            "sha256": _file_sha256(source),
        },
        "reference": (
            {
                "identifier": reference.identifier,
                "length": len(reference.sequence),
                "sha256": hashlib.sha256(reference.sequence.encode("ascii")).hexdigest(),
            }
            if reference else None
        ),
        "experimental_evidence_database": (
            {
                "name": Path(config.evidence_database_path).name,
                "bytes": Path(config.evidence_database_path).stat().st_size,
                "sha256": _file_sha256(Path(config.evidence_database_path)),
            }
            if config.evidence_database_path else None
        ),
        "sequence_count": count,
        "residue_count": residue_count,
        "finding_counts": dict(sorted(severity_counts.items())),
        "function_confidence_counts": dict(sorted(confidence_counts.items())),
        "function_status_counts": dict(sorted(function_status_counts.items())),
        "campaign": {
            **_public_campaign_config(campaign_config),
            **{
                key: value for key, value in (campaign_outcome or {}).items()
                if key not in {
                    "ranked", "plate", "plate_fasta", "family_summary",
                    "first_plate_scorecard", "first_plate_plan_path",
                    "first_plate_plan_summary_path",
                }
            },
            "ranking_method": (
                "profile-specific lexicographic ordering with explicit gates; optional first-plate design objectives "
                "use a within-library percentile aggregate, never a calibrated success probability"
            ),
        },
        "audit_config": _public_config(config),
        "citations": {key: CITATIONS[key] for key in sorted(citation_keys)},
        "outputs": {
            "results": final_jsonl.name if results_format != "none" else None,
            "summary": final_csv.name,
            "ranked": str((campaign_outcome or {}).get("ranked", Path("ranked.csv")).name),
            "plate": str((campaign_outcome or {}).get("plate", Path("plate-96.csv")).name),
            "plate_fasta": str((campaign_outcome or {}).get("plate_fasta", Path("plate-96.fasta")).name),
            "plates": (campaign_outcome or {}).get("plates", []),
            "family_summary": str((campaign_outcome or {}).get("family_summary", Path("sequence-families.csv")).name),
            "first_plate_scorecard": (
                str((campaign_outcome or {}).get("first_plate_scorecard").name)
                if (campaign_outcome or {}).get("first_plate_scorecard") else None
            ),
            "first_plate_plan": (
                str((campaign_outcome or {}).get("first_plate_plan_path").name)
                if (campaign_outcome or {}).get("first_plate_plan_path") else None
            ),
            "first_plate_plan_summary": (
                str((campaign_outcome or {}).get("first_plate_plan_summary_path").name)
                if (campaign_outcome or {}).get("first_plate_plan_summary_path") else None
            ),
        },
        "limitations": (
            "Ranking is goal-specific and lexicographic, not a probability of experimental success. "
            "A plate rank cannot replace expression/activity testing. Runtime scales with sequence count, "
            "sequence length, enabled predictors, Function Pack size and diversity comparisons."
        ),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="")
    return {
        "sequence_count": count,
        "residue_count": residue_count,
        "results": final_jsonl if results_format != "none" else None,
        "summary": final_csv,
        "manifest": manifest_path,
        "ranked": (campaign_outcome or {}).get("ranked"),
        "plate": (campaign_outcome or {}).get("plate"),
        "plate_fasta": (campaign_outcome or {}).get("plate_fasta"),
        "plates": (campaign_outcome or {}).get("plates", []),
        "family_summary": (campaign_outcome or {}).get("family_summary"),
        "first_plate_scorecard": (campaign_outcome or {}).get("first_plate_scorecard"),
        "first_plate_plan": (campaign_outcome or {}).get("first_plate_plan_path"),
        "first_plate_plan_summary": (
            campaign_outcome or {}
        ).get("first_plate_plan_summary_path"),
        "selected_count": (campaign_outcome or {}).get("selected_count", 0),
    }
