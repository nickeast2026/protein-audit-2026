"""Run manifests and citation metadata for reproducible audit bundles."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from . import __version__
from .constants import CITATIONS, PKA
from .models import AnalysisResult, AuditConfig, PanelConfig


def input_digest(results: list[AnalysisResult]) -> str:
    canonical = "\n".join(
        f">{result.record.identifier}\n{result.record.sequence}"
        for result in sorted(results, key=lambda item: item.record.identifier)
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def build_manifest(
    results: list[AnalysisResult],
    audit_config: AuditConfig,
    panel_config: PanelConfig | None,
) -> dict[str, Any]:
    citation_keys = sorted(
        {
            key
            for result in results
            for item in [*result.metrics, *result.findings, *result.annotations]
            for key in item.citation_keys
        }
    )
    audit_config_values = asdict(audit_config)
    evidence_asset = None
    if audit_config.evidence_database_path:
        evidence_path = Path(audit_config.evidence_database_path)
        if evidence_path.is_file():
            digest = hashlib.sha256()
            with evidence_path.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            evidence_asset = {
                "name": evidence_path.name,
                "bytes": evidence_path.stat().st_size,
                "sha256": digest.hexdigest(),
            }
    for key in (
        "netsolp_model_path",
        "pfam_hmm_path",
        "pfam_metadata_path",
        "hmmscan_path",
        "function_library_path",
        "reference_bundle_path",
        "functional_annotations_path",
        "structure_path",
        "structure_fitness_model_path",
    ):
        if audit_config_values.get(key):
            audit_config_values[key] = Path(str(audit_config_values[key])).name
    for key in ("functional_annotations_data", "function_library_data", "structure_data"):
        data = audit_config_values.get(key)
        if data:
            encoded = str(data).encode("utf-8")
            audit_config_values[key] = {
                "embedded_sha256": hashlib.sha256(encoded).hexdigest(),
                "bytes": len(encoded),
            }
    reference_manifest = None
    comparison = next((result.comparison for result in results if result.comparison), None)
    if comparison:
        reference_sequence = str(comparison["aligned_reference"]).replace("-", "")
        reference_manifest = {
            "identifier": comparison.get("reference_id"),
            "length": len(reference_sequence),
            "sha256": hashlib.sha256(reference_sequence.encode("utf-8")).hexdigest(),
        }
    return {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "package": "protein-audit",
        "package_version": __version__,
        "schema_version": results[0].schema_version if results else "1.0",
        "execution_policy": {
            "network_access": "none",
            "remote_sequence_submission": False,
            "runtime_web_services": [],
        },
        "input_sha256": input_digest(results),
        "reference": reference_manifest,
        "experimental_evidence_database": evidence_asset,
        "sequence_count": len(results),
        "audit_config": audit_config_values,
        "panel_config": asdict(panel_config) if panel_config else None,
        "scientific_constants": {"pka_table": PKA},
        "citations": {key: CITATIONS[key] for key in citation_keys},
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
        },
    }
