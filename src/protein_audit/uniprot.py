"""Convert a locally exported UniProtKB JSON entry into the compact asset schema."""

from __future__ import annotations

import json
import re
from typing import Any


SITE_TYPES = {
    "active site": "active_site",
    "binding site": "binding_site",
    "metal binding": "metal_binding",
    "nucleotide binding": "nucleotide_binding",
    "site": "functional_site",
}


def _position(location: dict[str, Any], key: str) -> int | None:
    value = location.get(key, {}).get("value")
    return int(value) if value is not None else None


def _protein_name(entry: dict[str, Any]) -> str | None:
    description = entry.get("proteinDescription", {})
    recommended = description.get("recommendedName", {})
    value = recommended.get("fullName", {}).get("value")
    if value:
        return str(value)
    submission = description.get("submissionNames", [])
    return str(submission[0].get("fullName", {}).get("value")) if submission else None


def convert_uniprot_json(entry: dict[str, Any]) -> dict[str, Any]:
    accession = entry.get("primaryAccession")
    sequence = entry.get("sequence", {}).get("value")
    if not accession or not sequence:
        raise ValueError("UniProt JSON must contain primaryAccession and sequence.value")
    function_texts: list[str] = []
    catalytic_activities: list[str] = []
    cofactors: list[str] = []
    for comment in entry.get("comments", []):
        comment_type = str(comment.get("commentType", "")).upper()
        if comment_type == "FUNCTION":
            function_texts.extend(
                str(item["value"]) for item in comment.get("texts", []) if item.get("value")
            )
        elif comment_type == "CATALYTIC ACTIVITY":
            reaction = comment.get("reaction", {})
            if reaction.get("name"):
                catalytic_activities.append(str(reaction["name"]))
        elif comment_type == "COFACTOR":
            cofactors.extend(
                str(item["name"]) for item in comment.get("cofactors", []) if item.get("name")
            )
    domains: list[dict[str, Any]] = []
    sites: list[dict[str, Any]] = []
    for index, feature in enumerate(entry.get("features", []), start=1):
        feature_type = str(feature.get("type", "")).lower()
        start = _position(feature.get("location", {}), "start")
        end = _position(feature.get("location", {}), "end")
        if start is None or end is None or start < 1 or end > len(sequence):
            continue
        description = str(feature.get("description") or feature.get("type") or "UniProt feature")
        evidence = [str(item.get("evidenceCode")) for item in feature.get("evidences", []) if item.get("evidenceCode")]
        if feature_type == "domain":
            domains.append(
                {
                    "accession": feature.get("featureId"),
                    "name": description,
                    "source": f"UniProtKB {accession}",
                    "start": start,
                    "end": end,
                    "confidence": "high" if entry.get("entryType") == "UniProtKB reviewed (Swiss-Prot)" else "medium",
                    "evidence_codes": evidence,
                }
            )
        elif feature_type in SITE_TYPES and end - start <= 9:
            ligand_match = re.search(r"(?:binding|for)\s+([^.;]+)", description, flags=re.IGNORECASE)
            sites.append(
                {
                    "site_id": feature.get("featureId") or f"uniprot_{feature_type.replace(' ', '_')}_{index}",
                    "label": description,
                    "site_type": SITE_TYPES[feature_type],
                    "ligand": ligand_match.group(1).strip() if ligand_match else None,
                    "source": f"UniProtKB {accession}",
                    "evidence": ", ".join(evidence) or "UniProt annotation",
                    "confidence": "high" if entry.get("entryType") == "UniProtKB reviewed (Swiss-Prot)" else "medium",
                    "residues": [
                        {"position": position, "residue": sequence[position - 1], "role": description}
                        for position in range(start, end + 1)
                    ],
                }
            )
    return {
        "schema_version": "1.0",
        "reference_sequence": sequence,
        "uniprot_accession": accession,
        "function": {
            "name": _protein_name(entry),
            "description": " ".join(function_texts) or None,
            "catalytic_activities": catalytic_activities,
            "cofactors": cofactors,
            "entry_type": entry.get("entryType"),
        },
        "domains": domains,
        "sites": sites,
        "source": {
            "database": "UniProtKB",
            "accession": accession,
            "converted_from_local_json": True,
        },
    }


def convert_uniprot_json_text(text: str) -> str:
    try:
        entry = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid UniProt JSON: {exc}") from exc
    return json.dumps(convert_uniprot_json(entry), indent=2, sort_keys=True) + "\n"
