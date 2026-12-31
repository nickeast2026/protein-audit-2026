"""Streaming multi-source/backbone campaign manifests and provenance outputs."""

from __future__ import annotations

import csv
import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from .models import AuditConfig, SequenceRecord
from .sequence import iter_fasta


SCHEMA = "protein-audit-campaign-manifest/1.0"
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
STANDARD_PROVENANCE = (
    "sequence_id", "original_sequence_id", "source_id", "source", "backbone_id",
    "design_run", "model", "model_version", "temperature", "seed", "parent",
    "ligand_identity", "design_score", "design_confidence", "plddt", "pae",
    "interface_score", "docking_score", "ligand_contact_information",
)


@dataclass(frozen=True)
class PreparedCampaign:
    fasta: Path
    provenance: Path
    context_resolver: Callable[[SequenceRecord], tuple[AuditConfig, SequenceRecord | None]]
    portfolio_resolver: Callable[[SequenceRecord], dict[str, str]]
    audit: dict[str, Any]


def _one_reference(path: Path, allow_ambiguous: bool) -> SequenceRecord:
    iterator = iter_fasta(path, allow_ambiguous=allow_ambiguous, check_duplicates=True)
    try:
        record = next(iterator)
    except StopIteration as exc:
        raise ValueError(f"reference FASTA is empty: {path}") from exc
    try:
        next(iterator)
    except StopIteration:
        return record
    raise ValueError(f"reference FASTA must contain one record: {path}")


def _resolved(base: Path, value: Any) -> Path | None:
    if value in (None, ""):
        return None
    path = Path(str(value))
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def prepare_campaign_manifest(
    path: str | Path,
    output_dir: str | Path,
    *,
    base_config: AuditConfig,
) -> PreparedCampaign:
    """Flatten source FASTAs while retaining bounded per-source analysis contexts."""

    manifest_path = Path(path).resolve()
    payload = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    if payload.get("schema_version") != SCHEMA:
        raise ValueError(f"campaign manifest schema must be {SCHEMA}")
    sources = payload.get("sources")
    if not isinstance(sources, list) or not sources:
        raise ValueError("campaign manifest requires a non-empty sources list")
    backbones = payload.get("backbones") or {}
    if not isinstance(backbones, dict):
        raise ValueError("campaign manifest backbones must be an object")
    base = manifest_path.parent
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    flat_fasta = output / ".campaign-input.fasta"
    provenance = output / "campaign-provenance.csv"
    metadata_db_path = output / ".campaign-metadata.sqlite3"
    if metadata_db_path.exists():
        metadata_db_path.unlink()
    database = sqlite3.connect(metadata_db_path)
    database.execute(
        "CREATE TABLE metadata (source_id TEXT, original_id TEXT, payload TEXT, PRIMARY KEY(source_id, original_id))"
    )
    source_headers: dict[str, list[str]] = {}
    source_specs: list[dict[str, Any]] = []
    all_extra_fields: set[str] = set()
    try:
        for raw_source in sources:
            if not isinstance(raw_source, dict):
                raise ValueError("each campaign source must be an object")
            source_id = str(raw_source.get("id") or "").strip()
            if not _SAFE_ID.fullmatch(source_id):
                raise ValueError("source IDs may contain letters, digits, dot, underscore and hyphen")
            fasta = _resolved(base, raw_source.get("fasta"))
            if fasta is None or not fasta.is_file():
                raise ValueError(f"source {source_id} FASTA is missing")
            metadata_path = _resolved(base, raw_source.get("candidate_metadata"))
            headers: list[str] = []
            if metadata_path is not None:
                with metadata_path.open("r", encoding="utf-8-sig", newline="") as handle:
                    reader = csv.DictReader(handle)
                    headers = list(reader.fieldnames or [])
                    id_column = str(raw_source.get("metadata_id_column") or "sequence_id")
                    if id_column not in headers:
                        raise ValueError(f"metadata for {source_id} lacks {id_column}")
                    for row_number, row in enumerate(reader, start=2):
                        identifier = str(row.get(id_column) or "").strip()
                        if not identifier:
                            raise ValueError(f"empty metadata ID for {source_id} at row {row_number}")
                        try:
                            database.execute(
                                "INSERT INTO metadata VALUES (?, ?, ?)",
                                (source_id, identifier, json.dumps(row, sort_keys=True)),
                            )
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(f"duplicate metadata ID {identifier} in {source_id}") from exc
                        if row_number % 10_000 == 0:
                            database.commit()
                all_extra_fields.update(headers)
            source_headers[source_id] = headers
            source_specs.append({**raw_source, "id": source_id, "fasta_path": fasta})
        database.commit()

        contexts: dict[str, tuple[AuditConfig, SequenceRecord | None]] = {}
        seen_source_ids: set[str] = set()
        source_counts: dict[str, int] = {}
        fieldnames = list(STANDARD_PROVENANCE) + sorted(
            all_extra_fields - set(STANDARD_PROVENANCE)
        )
        with flat_fasta.open("w", encoding="utf-8", newline="\n") as fasta_handle, provenance.open(
            "w", encoding="utf-8", newline=""
        ) as provenance_handle:
            writer = csv.DictWriter(provenance_handle, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for source in source_specs:
                source_id = source["id"]
                if source_id in seen_source_ids:
                    raise ValueError(f"duplicate source ID: {source_id}")
                seen_source_ids.add(source_id)
                backbone_id = str(source.get("backbone_id") or "")
                backbone = backbones.get(backbone_id, {}) if backbone_id else {}
                if backbone_id and not isinstance(backbone, dict):
                    raise ValueError(f"backbone {backbone_id} must be an object")
                reference_path = _resolved(base, backbone.get("reference") or source.get("reference"))
                structure_path = _resolved(base, backbone.get("structure") or source.get("structure"))
                functional_path = _resolved(
                    base, backbone.get("functional_annotations") or source.get("functional_annotations")
                )
                ligand_context_path = _resolved(
                    base, backbone.get("ligand_context") or source.get("ligand_context")
                )
                evolution_profile_path = _resolved(
                    base, backbone.get("evolution_profile") or source.get("evolution_profile")
                )
                reference = (
                    _one_reference(reference_path, base_config.allow_ambiguous)
                    if reference_path is not None else None
                )
                local_config = replace(
                    base_config,
                    structure_path=str(structure_path) if structure_path else None,
                    structure_kind=str(backbone.get("structure_kind") or source.get("structure_kind") or "auto"),
                    structure_chain=backbone.get("structure_chain") or source.get("structure_chain"),
                    functional_annotations_path=str(functional_path) if functional_path else None,
                    ligand_context_path=str(ligand_context_path) if ligand_context_path else None,
                    evolution_profile_path=str(evolution_profile_path) if evolution_profile_path else None,
                )
                contexts[source_id] = (local_config, reference)
                defaults = {
                    **(payload.get("metadata_defaults") or {}),
                    **(backbone.get("metadata") or {}),
                    **(source.get("metadata") or {}),
                }
                count = 0
                for record in iter_fasta(
                    source["fasta_path"],
                    allow_ambiguous=base_config.allow_ambiguous,
                    check_duplicates=True,
                ):
                    global_id = f"{source_id}::{record.identifier}"
                    fasta_handle.write(f">{global_id} {record.description}\n")
                    for start in range(0, len(record.sequence), 80):
                        fasta_handle.write(record.sequence[start : start + 80] + "\n")
                    stored = database.execute(
                        "SELECT payload FROM metadata WHERE source_id = ? AND original_id = ?",
                        (source_id, record.identifier),
                    ).fetchone()
                    candidate = json.loads(stored[0]) if stored else {}
                    row = {
                        **defaults,
                        **candidate,
                        "sequence_id": global_id,
                        "original_sequence_id": record.identifier,
                        "source_id": source_id,
                        "source": source.get("source") or source_id,
                        "backbone_id": backbone_id,
                    }
                    writer.writerow(row)
                    count += 1
                source_counts[source_id] = count
    finally:
        database.close()
        if metadata_db_path.exists():
            metadata_db_path.unlink()

    def resolve_context(record: SequenceRecord) -> tuple[AuditConfig, SequenceRecord | None]:
        source_id, separator, _ = record.identifier.partition("::")
        if not separator or source_id not in contexts:
            raise ValueError(f"candidate lacks a valid campaign source prefix: {record.identifier}")
        return contexts[source_id]

    source_portfolio = {
        str(source["id"]): {
            "campaign_source_id": str(source["id"]),
            "campaign_backbone_id": str(source.get("backbone_id") or ""),
        }
        for source in source_specs
    }

    def resolve_portfolio(record: SequenceRecord) -> dict[str, str]:
        source_id, separator, _ = record.identifier.partition("::")
        if not separator or source_id not in source_portfolio:
            raise ValueError(f"candidate lacks a valid campaign source prefix: {record.identifier}")
        return source_portfolio[source_id]

    return PreparedCampaign(
        fasta=flat_fasta,
        provenance=provenance,
        context_resolver=resolve_context,
        portfolio_resolver=resolve_portfolio,
        audit={
            "schema_version": SCHEMA,
            "manifest": str(manifest_path),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            "source_counts": source_counts,
            "backbone_count": len(backbones),
            "source_backbones": source_portfolio,
            "provenance_fields": fieldnames,
        },
    )


def enrich_campaign_csv(path: Path, provenance_path: Path) -> None:
    """Add preserved provenance to a streamed campaign output."""

    if not path.is_file():
        return
    index_path = path.parent / f".{path.name}.provenance.sqlite3"
    if index_path.exists():
        index_path.unlink()
    database = sqlite3.connect(index_path)
    database.execute("CREATE TABLE provenance (sequence_id TEXT PRIMARY KEY, payload TEXT)")
    with provenance_path.open("r", encoding="utf-8-sig", newline="") as handle:
        provenance_reader = csv.DictReader(handle)
        provenance_fields = list(provenance_reader.fieldnames or [])
        for row in provenance_reader:
            database.execute(
                "INSERT INTO provenance VALUES (?, ?)",
                (row["sequence_id"], json.dumps(row, sort_keys=True)),
            )
    temporary = path.with_suffix(path.suffix + ".provenance")
    with path.open("r", encoding="utf-8-sig", newline="") as source, temporary.open(
        "x", encoding="utf-8", newline=""
    ) as target:
        reader = csv.DictReader(source)
        added = [field for field in provenance_fields if field not in (reader.fieldnames or [])]
        writer = csv.DictWriter(target, fieldnames=[*(reader.fieldnames or []), *added])
        writer.writeheader()
        for row in reader:
            stored = database.execute(
                "SELECT payload FROM provenance WHERE sequence_id = ?", (row["sequence_id"],)
            ).fetchone()
            if stored:
                row.update(json.loads(stored[0]))
            writer.writerow(row)
    database.close()
    index_path.unlink()
    temporary.replace(path)


def write_marginal_explanations(ranked_path: Path, output_path: Path) -> None:
    """Write selected and displaced-candidate explanations without inventing causality."""

    selected_backbones: dict[str, int] = {}
    selected_sources: dict[str, int] = {}
    with ranked_path.open("r", encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            if str(row.get("plate_selected") or "0") not in {"1", "True", "true"}:
                continue
            backbone = str(row.get("backbone_id") or "")
            source_id = str(row.get("source_id") or "")
            if backbone:
                selected_backbones[backbone] = selected_backbones.get(backbone, 0) + 1
            if source_id:
                selected_sources[source_id] = selected_sources.get(source_id, 0) + 1
    campaign: dict[str, Any] = {}
    manifest_path = ranked_path.parent / "manifest.json"
    if manifest_path.is_file():
        try:
            campaign = json.loads(manifest_path.read_text(encoding="utf-8")).get("campaign", {})
        except (OSError, json.JSONDecodeError):
            campaign = {}
    maximum_per_backbone = campaign.get("maximum_per_backbone")
    maximum_per_source = campaign.get("maximum_per_source")

    with ranked_path.open("r", encoding="utf-8-sig", newline="") as source, output_path.open(
        "w", encoding="utf-8", newline=""
    ) as target:
        reader = csv.DictReader(source)
        fields = [
            "sequence_id", "campaign_rank", "plate_selected", "plate_role",
            "why_selected", "why_rejected_or_displaced", "nearest_selected_identity",
            "backbone_id", "source_id", "predictive_support_status",
            "ligand_context_status", "functional_sites_perturbed",
        ]
        writer = csv.DictWriter(target, fieldnames=fields)
        writer.writeheader()
        for row in reader:
            selected = str(row.get("plate_selected") or "0") in {"1", "True", "true"}
            exclusion = str(row.get("exclusion_reasons") or "")
            identity = str(row.get("maximum_identity_to_selected") or "")
            why_selected = str(row.get("selection_note") or row.get("purchase_rationale") or "") if selected else ""
            if selected:
                rejected = ""
            elif exclusion:
                rejected = f"ineligible: {exclusion}"
            else:
                reasons: list[str] = []
                try:
                    similarity = float(identity)
                except (TypeError, ValueError):
                    similarity = 0.0
                if similarity >= 0.90:
                    reasons.append(
                        f"sequence redundancy with the selected portfolio (nearest selected identity {similarity:.3f})"
                    )
                backbone = str(row.get("backbone_id") or "")
                source_id = str(row.get("source_id") or "")
                if (
                    backbone and isinstance(maximum_per_backbone, int)
                    and selected_backbones.get(backbone, 0) >= maximum_per_backbone
                ):
                    reasons.append(
                        f"displaced by configured backbone cap {maximum_per_backbone} for {backbone}"
                    )
                if (
                    source_id and isinstance(maximum_per_source, int)
                    and selected_sources.get(source_id, 0) >= maximum_per_source
                ):
                    reasons.append(
                        f"displaced by configured source cap {maximum_per_source} for {source_id}"
                    )
                if int(float(row.get("predictive_abstained_heads") or 0)) > 0 and int(
                    float(row.get("predictive_exploitation_heads") or 0)
                ) == 0:
                    reasons.append("learned evidence abstained or was not exploitation-supported")
                if int(float(row.get("ligand_context_risk_count") or 0)) > 0:
                    reasons.append("declared ligand-context changes lowered objective-specific priority")
                if int(float(row.get("functional_sites_perturbed") or 0)) > 0:
                    reasons.append("declared functional-site perturbation lowered preservation priority")
                if not reasons:
                    reasons.append("lower marginal value after rank, role reservations, diversity and configured caps")
                elif not any(reason.startswith("displaced by configured") for reason in reasons):
                    reasons.append("lower marginal value after rank, reserved roles and diversity")
                rejected = "; ".join(reasons)
            writer.writerow({
                "sequence_id": row.get("sequence_id"),
                "campaign_rank": row.get("campaign_rank"),
                "plate_selected": int(selected),
                "plate_role": row.get("plate_role"),
                "why_selected": why_selected,
                "why_rejected_or_displaced": rejected,
                "nearest_selected_identity": identity,
                "backbone_id": row.get("backbone_id"),
                "source_id": row.get("source_id"),
                "predictive_support_status": row.get("predictive_support_status"),
                "ligand_context_status": row.get("ligand_context_status"),
                "functional_sites_perturbed": row.get("functional_sites_perturbed"),
            })
