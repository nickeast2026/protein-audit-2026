"""Build and load compact, inspectable local reference bundles."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from . import __version__
from .functional import functional_evidence, load_functional_asset
from .models import SequenceRecord
from .sequence import parse_fasta
from .structure import build_structure_context


REFERENCE_BUNDLE_SCHEMA = "protein-audit-reference/1.0"


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


@dataclass(frozen=True)
class LoadedReferenceBundle:
    reference: SequenceRecord
    functional_annotations_data: str | None
    structure_data: str | None
    structure_kind: str
    structure_chain: str | None
    metadata: dict[str, Any]


def build_reference_bundle(
    reference_fasta_text: str,
    *,
    functional_annotations_text: str | None = None,
    structure_text: str | None = None,
    structure_kind: str = "auto",
    structure_chain: str | None = None,
    source_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Validate reference assets and return one portable JSON document."""
    if structure_kind not in {"auto", "experimental", "alphafold"}:
        raise ValueError("structure_kind must be auto, experimental or alphafold")
    records = parse_fasta(reference_fasta_text, allow_ambiguous=False)
    if len(records) != 1:
        raise ValueError("reference FASTA must contain exactly one record")
    reference = records[0]
    functional = load_functional_asset(None, functional_annotations_text) if functional_annotations_text else None
    structure_context = None
    if structure_text:
        structure_context = build_structure_context(
            structure_text,
            reference.sequence,
            requested_chain=structure_chain,
            structure_kind=structure_kind,
        )
    if functional is not None:
        # Mapping the reference to itself validates sequence identity, site
        # positions and expected residues without making functional claims.
        functional_evidence(reference, reference, functional, structure_context)

    reference_value = {
        "identifier": reference.identifier,
        "description": reference.description,
        "sequence": reference.sequence,
    }
    structure_value = None
    if structure_text:
        structure_format = "mmcif" if "_atom_site." in structure_text else "pdb"
        structure_value = {
            "format": structure_format,
            "kind": structure_context["kind"],
            "chain": structure_context["chain"],
            "content": structure_text,
            "validation": {
                "mapped_coverage": structure_context["mapped_coverage"],
                "mapped_identity": structure_context["mapped_identity"],
                "ligand_count": len(structure_context.get("ligands", [])),
            },
        }
    sources = {key: Path(value).name for key, value in (source_names or {}).items() if value}
    integrity = {
        "reference_sha256": _sha256(_canonical_json(reference_value)),
        "functional_annotations_sha256": (
            _sha256(_canonical_json(functional)) if functional is not None else None
        ),
        "structure_sha256": _sha256(structure_text) if structure_text else None,
    }
    return {
        "schema_version": REFERENCE_BUNDLE_SCHEMA,
        "created_by": {"package": "protein-audit", "version": __version__},
        "reference": reference_value,
        "functional_annotations": functional,
        "structure": structure_value,
        "sources": sources,
        "integrity": integrity,
    }


def reference_bundle_json(bundle: dict[str, Any]) -> str:
    return json.dumps(bundle, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def load_reference_bundle_text(text: str) -> LoadedReferenceBundle:
    try:
        bundle = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid reference bundle JSON: {exc}") from exc
    if bundle.get("schema_version") != REFERENCE_BUNDLE_SCHEMA:
        raise ValueError(f"reference bundle must use schema_version {REFERENCE_BUNDLE_SCHEMA}")
    reference_value = bundle.get("reference")
    if not isinstance(reference_value, dict):
        raise ValueError("reference bundle is missing its reference record")
    fasta = f">{reference_value.get('identifier', '')} {reference_value.get('description', '')}\n{reference_value.get('sequence', '')}\n"
    records = parse_fasta(fasta, allow_ambiguous=False)
    if len(records) != 1:
        raise ValueError("reference bundle must contain exactly one reference record")
    reference = records[0]

    functional = bundle.get("functional_annotations")
    structure = bundle.get("structure")
    integrity = bundle.get("integrity")
    if not isinstance(integrity, dict):
        raise ValueError("reference bundle is missing integrity hashes")
    expected_reference_hash = _sha256(_canonical_json(reference_value))
    if integrity.get("reference_sha256") != expected_reference_hash:
        raise ValueError("reference bundle reference hash does not match its contents")
    functional_text = None
    if functional is not None:
        if integrity.get("functional_annotations_sha256") != _sha256(_canonical_json(functional)):
            raise ValueError("reference bundle functional annotation hash does not match its contents")
        functional_text = json.dumps(functional, ensure_ascii=False)
        load_functional_asset(None, functional_text)
    structure_text = None
    structure_kind = "auto"
    structure_chain = None
    structure_context = None
    if structure is not None:
        if not isinstance(structure, dict) or structure.get("format") not in {"pdb", "mmcif"}:
            raise ValueError("reference bundle structure must be PDB or mmCIF format")
        structure_text = structure.get("content")
        if not isinstance(structure_text, str) or not structure_text:
            raise ValueError("reference bundle structure content is missing")
        if integrity.get("structure_sha256") != _sha256(structure_text):
            raise ValueError("reference bundle structure hash does not match its contents")
        structure_kind = str(structure.get("kind") or "auto")
        structure_chain = str(structure["chain"]) if structure.get("chain") is not None else None
        structure_context = build_structure_context(
            structure_text,
            reference.sequence,
            requested_chain=structure_chain,
            structure_kind=structure_kind,
        )
    if functional_text is not None:
        functional_evidence(
            reference,
            reference,
            load_functional_asset(None, functional_text),
            structure_context,
        )
    return LoadedReferenceBundle(
        reference=reference,
        functional_annotations_data=functional_text,
        structure_data=structure_text,
        structure_kind=structure_kind,
        structure_chain=structure_chain,
        metadata={
            "created_by": bundle.get("created_by"),
            "sources": bundle.get("sources", {}),
            "integrity": integrity,
        },
    )


def load_reference_bundle(path: str | Path) -> LoadedReferenceBundle:
    return load_reference_bundle_text(Path(path).read_text(encoding="utf-8-sig"))
