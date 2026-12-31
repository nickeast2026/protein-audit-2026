"""Map locally supplied, manually curated M-CSA records through a PDB structure."""

from __future__ import annotations

import csv
import io
import re
from copy import deepcopy
from typing import Any

from .structure import AA3_TO_1, build_structure_context


REQUIRED_COLUMNS = {
    "M-CSA ID", "Uniprot IDs", "PDB", "EC", "residue/reactant/product/cofactor",
    "PDB code", "chain/kegg compound", "resid/chebi id", "role", "role type", "role group",
}


def parse_mcsa_curated_csv(text: str) -> list[dict[str, str]]:
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    fields = set(reader.fieldnames or [])
    missing = sorted(REQUIRED_COLUMNS - fields)
    if missing:
        raise ValueError(f"M-CSA curated CSV is missing columns: {', '.join(missing)}")
    return [
        {key: str(value or "").strip() for key, value in row.items() if key is not None}
        for row in reader
    ]


def _residue_number(raw: str) -> int | None:
    match = re.match(r"^-?(\d+)", raw.strip())
    return int(match.group(0)) if match else None


def enrich_functional_asset_with_mcsa(
    functional_asset: dict[str, Any],
    structure_text: str,
    mcsa_csv_text: str,
    *,
    pdb_id: str,
    structure_chain: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Add M-CSA catalytic sites only when curated PDB residues map to the reference."""
    accession = str(functional_asset.get("uniprot_accession") or "")
    sequence = str(functional_asset.get("reference_sequence") or "")
    if not accession or not sequence:
        raise ValueError("M-CSA enrichment requires functional annotations with UniProt accession and sequence")
    normalized_pdb = pdb_id.lower()
    rows = [
        row for row in parse_mcsa_curated_csv(mcsa_csv_text)
        if accession in {item for item in re.split(r"[;,\s]+", row["Uniprot IDs"]) if item}
        and row["PDB"].lower() == normalized_pdb
    ]
    if not rows:
        return deepcopy(functional_asset), {
            "uniprot_accession": accession,
            "pdb_id": normalized_pdb,
            "matching_rows": 0,
            "sites_added": 0,
            "mapped_residues": 0,
            "unmapped_residues": [],
        }
    context = build_structure_context(
        structure_text,
        sequence,
        requested_chain=structure_chain,
        structure_kind="experimental",
    )
    selected_chain = str(context["chain"])
    pdb_to_reference: dict[tuple[str, int], int] = {}
    for reference_position, details in context["reference_position_context"].items():
        pdb_to_reference[(selected_chain, int(details["pdb_residue_number"]))] = int(reference_position)

    enriched = deepcopy(functional_asset)
    enriched.setdefault("sites", [])
    existing_ids = {str(site.get("site_id")) for site in enriched["sites"]}
    grouped: dict[str, dict[tuple[str, int, str], dict[str, Any]]] = {}
    unmapped: list[str] = []
    matching_residue_rows = [row for row in rows if row["residue/reactant/product/cofactor"] == "residue"]
    for row in matching_residue_rows:
        number = _residue_number(row["resid/chebi id"])
        residue_name = row["PDB code"].upper()
        chain = row["chain/kegg compound"] or selected_chain
        expected = AA3_TO_1.get(residue_name)
        reference_position = pdb_to_reference.get((chain, number)) if number is not None else None
        if reference_position is None or expected is None or sequence[reference_position - 1] != expected:
            unmapped.append(f"{row['M-CSA ID']}:{residue_name}{row['resid/chebi id']}:{chain}")
            continue
        key = (chain, number, expected)
        residue = grouped.setdefault(row["M-CSA ID"], {}).setdefault(
            key,
            {
                "position": reference_position,
                "residue": expected,
                "roles": [],
                "pdb_chain": chain,
                "pdb_residue_number": number,
            },
        )
        role = row.get("role")
        if role and role not in residue["roles"]:
            residue["roles"].append(role)

    entries = {row["M-CSA ID"]: row for row in rows}
    sites_added = 0
    mapped_residues = 0
    for mcsa_id, residues_by_key in sorted(grouped.items()):
        site_id = f"mcsa_{mcsa_id.lower()}"
        if site_id in existing_ids:
            continue
        entry_rows = [row for row in rows if row["M-CSA ID"] == mcsa_id]
        cofactors = sorted(
            {
                row["role"]
                for row in entry_rows
                if row["residue/reactant/product/cofactor"] == "cofactor" and row.get("role")
            }
        )
        reactants = sorted(
            {
                row["role"]
                for row in entry_rows
                if row["residue/reactant/product/cofactor"] == "reactant" and row.get("role")
            }
        )
        entry = entries[mcsa_id]
        residues = sorted(residues_by_key.values(), key=lambda item: item["position"])
        mapped_residues += len(residues)
        enriched["sites"].append(
            {
                "site_id": site_id,
                "label": f"M-CSA {mcsa_id} catalytic machinery",
                "site_type": "catalytic_site",
                "cofactor": ", ".join(cofactors) or None,
                "substrate": ", ".join(reactants) or None,
                "source": f"M-CSA {mcsa_id}; UniProt {accession}; PDB {normalized_pdb}",
                "evidence": "manually curated M-CSA residue mapped through supplied PDB coordinates",
                "confidence": "high",
                "ec": entry.get("EC") or None,
                "residues": [
                    {
                        "position": item["position"],
                        "residue": item["residue"],
                        "role": "; ".join(item["roles"]) or "M-CSA curated catalytic residue",
                        "pdb_chain": item["pdb_chain"],
                        "pdb_residue_number": item["pdb_residue_number"],
                    }
                    for item in residues
                ],
            }
        )
        sites_added += 1
    function = enriched.setdefault("function", {})
    ec_numbers = list(function.get("ec_numbers") or [])
    for value in sorted({row["EC"] for row in rows if row.get("EC")}):
        if value not in ec_numbers:
            ec_numbers.append(value)
    function["ec_numbers"] = ec_numbers
    if not isinstance(enriched.get("source"), dict):
        enriched["source"] = {"original": enriched.get("source")}
    enriched.setdefault("source", {})["mcsa"] = {
        "database": "M-CSA",
        "uniprot_accession": accession,
        "pdb_id": normalized_pdb,
        "license": "CC BY 4.0",
        "mapped_through_supplied_structure": True,
    }
    return enriched, {
        "uniprot_accession": accession,
        "pdb_id": normalized_pdb,
        "matching_rows": len(rows),
        "sites_added": sites_added,
        "mapped_residues": mapped_residues,
        "unmapped_residues": sorted(set(unmapped)),
        "selected_structure_chain": selected_chain,
    }
