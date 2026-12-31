"""Map local, evidence-tagged reference annotations onto design candidates."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import Annotation, Finding, MetricResult, SequenceRecord
from .sequence import reference_position_map


CONSERVATIVE_GROUPS = tuple(map(frozenset, ("AVLIM", "FYW", "ST", "NQ", "DE", "KR", "G", "P", "C", "H")))
CRITICAL_SITE_TYPES = {"active_site", "catalytic", "catalytic_site"}


def load_functional_asset(path: str | None, data: str | None) -> dict[str, Any] | None:
    if not path and not data:
        return None
    text = data if data is not None else Path(str(path)).read_text(encoding="utf-8")
    try:
        asset = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid functional annotation JSON: {exc}") from exc
    if asset.get("schema_version") != "1.0":
        raise ValueError("functional annotation JSON must use schema_version 1.0")
    if not isinstance(asset.get("sites", []), list) or not isinstance(asset.get("domains", []), list):
        raise ValueError("functional annotation domains and sites must be arrays")
    return asset


def _substitution_state(expected: str, observed: str | None) -> str:
    if observed is None:
        return "deleted_or_unmapped"
    if observed == expected:
        return "preserved"
    if any(expected in group and observed in group for group in CONSERVATIVE_GROUPS):
        return "conservative_substitution"
    return "nonconservative_substitution"


def functional_evidence(
    record: SequenceRecord,
    reference: SequenceRecord | None,
    asset: dict[str, Any] | None,
    structure_context: dict[str, Any] | None = None,
) -> tuple[list[MetricResult], list[Annotation], list[Finding]]:
    if asset is None:
        return [], [], []
    if reference is None:
        raise ValueError("functional annotations require --reference so positions can be mapped without guessing")
    expected_sequence = asset.get("reference_sequence")
    if expected_sequence and expected_sequence != reference.sequence:
        raise ValueError("functional annotation reference_sequence does not match the supplied reference FASTA")
    position_map = reference_position_map(reference.sequence, record.sequence)
    annotations: list[Annotation] = []
    findings: list[Finding] = []
    mapped_domains: list[dict[str, Any]] = []
    for domain in asset.get("domains", []):
        start = int(domain["start"])
        end = int(domain["end"])
        mapped_positions = [position_map[pos] for pos in range(start, end + 1) if position_map.get(pos)]
        if not mapped_positions:
            continue
        query_start, query_end = min(mapped_positions), max(mapped_positions)
        details = {
            "source": domain.get("source", "local annotation"),
            "accession": domain.get("accession"),
            "reference_start": start,
            "reference_end": end,
            "mapped_fraction": round(len(mapped_positions) / (end - start + 1), 6),
            "score": domain.get("score"),
            "threshold": domain.get("threshold"),
        }
        mapped_domains.append({"name": domain["name"], "start": query_start, "end": query_end, **details})
        annotations.append(
            Annotation(
                annotation_id="function.reference_domain",
                category="functional domain",
                label=domain["name"],
                description=(
                    f"Reference {details['source']} domain mapped from residues {start}-{end}; "
                    f"{details['mapped_fraction']:.1%} of positions map to this candidate."
                ),
                start=query_start,
                end=query_end,
                matched_sequence=record.sequence[query_start - 1:query_end],
                confidence=str(domain.get("confidence", "medium")),
                evidence_level="reference annotation transfer",
                details=details,
            )
        )
    mapped_sites: list[dict[str, Any]] = []
    for site in asset.get("sites", []):
        residues = site.get("residues", [])
        if not residues:
            raise ValueError(f"functional site {site.get('site_id', '<unknown>')} has no residues")
        site_positions: list[int] = []
        residue_states: list[dict[str, Any]] = []
        for expected_item in residues:
            ref_position = int(expected_item["position"])
            expected = str(expected_item["residue"]).upper()
            if reference.sequence[ref_position - 1] != expected:
                raise ValueError(
                    f"functional site {site.get('site_id')} expects {expected}{ref_position}, "
                    "which does not match the reference FASTA"
                )
            query_position = position_map.get(ref_position)
            observed = record.sequence[query_position - 1] if query_position else None
            state = _substitution_state(expected, observed)
            structural = (
                structure_context.get("reference_position_context", {}).get(ref_position)
                if structure_context else None
            )
            residue_states.append(
                {
                    "reference_position": ref_position,
                    "query_position": query_position,
                    "expected_residue": expected,
                    "observed_residue": observed,
                    "role": expected_item.get("role"),
                    "state": state,
                    "structural_context": structural,
                }
            )
            if query_position:
                site_positions.append(query_position)
        altered = [item for item in residue_states if item["state"] != "preserved"]
        overall = (
            "preserved"
            if not altered
            else altered[0]["state"]
            if len(altered) == 1
            else "multiple_residues_differ"
        )
        site_result = {
            "site_id": site["site_id"],
            "label": site["label"],
            "site_type": site.get("site_type", "functional_site"),
            "ligand": site.get("ligand"),
            "cofactor": site.get("cofactor"),
            "substrate": site.get("substrate"),
            "source": site.get("source", "local annotation"),
            "evidence": site.get("evidence", "user supplied"),
            "state": overall,
            "residues": residue_states,
        }
        mapped_sites.append(site_result)
        if site_positions:
            query_start, query_end = min(site_positions), max(site_positions)
            description = f"{site['label']} is {overall.replace('_', ' ')} relative to the annotated reference."
            annotations.append(
                Annotation(
                    annotation_id="function.reference_site",
                    category=site.get("site_type", "functional site").replace("_", " "),
                    label=site["label"],
                    description=description,
                    start=query_start,
                    end=query_end,
                    matched_sequence=record.sequence[query_start - 1:query_end],
                    confidence=str(site.get("confidence", "medium")),
                    evidence_level="reference site transfer",
                    details=site_result,
                )
            )
        for altered_item in altered:
            severity = "high" if site.get("site_type") in CRITICAL_SITE_TYPES else "medium"
            findings.append(
                Finding(
                    rule_id="function.annotated_site_perturbed",
                    category="functional_integrity",
                    severity=severity,
                    title=f"Annotated {site.get('site_type', 'functional site').replace('_', ' ')} changed",
                    description=(
                        f"{site['label']}: expected {altered_item['expected_residue']} at reference position "
                        f"{altered_item['reference_position']}, observed {altered_item['observed_residue'] or 'deletion'}. "
                        "This identifies a perturbation, not a measured loss of function."
                    ),
                    start=altered_item["query_position"],
                    end=altered_item["query_position"],
                    matched_sequence=altered_item["observed_residue"],
                    evidence_level="reference site transfer",
                )
            )
    function_summary = asset.get("function", {})
    mcsa_present = any(str(site.get("source", "")).startswith("M-CSA") for site in mapped_sites)
    metric = MetricResult(
        metric_id="functional_reference_mapping",
        label="Reference function and site integrity",
        value={
            "reference_id": reference.identifier,
            "uniprot_accession": asset.get("uniprot_accession"),
            "function": function_summary,
            "domains": mapped_domains,
            "sites": mapped_sites,
            "site_summary": {
                "total": len(mapped_sites),
                "preserved": sum(item["state"] == "preserved" for item in mapped_sites),
                "perturbed": sum(item["state"] != "preserved" for item in mapped_sites),
            },
        },
        unit=None,
        method="global reference/candidate alignment with explicit residue-by-residue site transfer",
        applicability="only the supplied, evidence-tagged reference annotation; does not discover function de novo",
        evidence_level="local curated/user-supplied reference annotation",
        citation_keys=("mcsa2018", "mcsa_download") if mcsa_present else (),
        notes="Conservative substitutions remain flagged; preservation does not prove retained activity or binding.",
    )
    return [metric], annotations, findings
