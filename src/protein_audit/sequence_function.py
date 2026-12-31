"""Storage-light function hypotheses from a curated local sequence library."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .functional import CONSERVATIVE_GROUPS, load_functional_asset
from .models import Annotation, Finding, MetricResult, SequenceRecord
from .sequence import align_reference_to_region, validate_sequence


FUNCTION_LIBRARY_SCHEMA = "protein-audit-function-library/1.0"
MAX_LIBRARY_ENTRIES = 10_000
INDEX_K = 3
ALIGNMENT_SHORTLIST_SIZE = 50
CRITICAL_SITE_TYPES = {"active_site", "catalytic", "catalytic_site"}
BINDING_SITE_TYPES = {
    "binding_site", "cofactor_binding", "metal_binding", "nucleotide_binding",
    "substrate_binding", "ligand_binding",
}


def _state(expected: str, observed: str | None) -> str:
    if observed is None:
        return "deleted_or_unmapped"
    if observed == expected:
        return "preserved"
    if any(expected in group and observed in group for group in CONSERVATIVE_GROUPS):
        return "conservative_substitution"
    return "nonconservative_substitution"


def _relationship(reference: str, query: str) -> dict[str, float]:
    relationship = align_reference_to_region(reference, query)
    return {
        "aligned_identity": float(relationship["aligned_identity"]),
        "reference_coverage": float(relationship["reference_coverage"]),
        "query_coverage": float(relationship["query_coverage"]),
        "query_start": int(relationship["query_start"] or 1),
        "query_end": int(relationship["query_end"] or len(query)),
        "position_map": relationship["position_map"],
    }


def _relationship_tier(stats: dict[str, float]) -> str | None:
    identity = stats["aligned_identity"]
    reference_coverage = stats["reference_coverage"]
    if identity >= 0.70 and reference_coverage >= 0.80:
        return "strong"
    if identity >= 0.40 and reference_coverage >= 0.70:
        return "moderate"
    if identity >= 0.25 and reference_coverage >= 0.50:
        return "weak"
    return None


def _kmers(sequence: str, k: int = INDEX_K) -> set[str]:
    if len(sequence) < k:
        return {sequence}
    return {sequence[index:index + k] for index in range(len(sequence) - k + 1)}


def _build_search_index(entries: list[dict[str, Any]]) -> dict[str, Any]:
    postings: dict[str, list[int]] = {}
    kmer_counts: list[int] = []
    lengths: list[int] = []
    for index, entry in enumerate(entries):
        sequence = str(entry["reference_sequence"])
        signature = _kmers(sequence)
        kmer_counts.append(len(signature))
        lengths.append(len(sequence))
        for kmer in signature:
            postings.setdefault(kmer, []).append(index)
    return {
        "method": "unique-amino-acid-kmer-inverted-index",
        "k": INDEX_K,
        "entry_kmer_counts": kmer_counts,
        "entry_lengths": lengths,
        "postings": {key: postings[key] for key in sorted(postings)},
    }


def _shortlist_entries(
    library: dict[str, Any],
    query: str,
    *,
    limit: int = ALIGNMENT_SHORTLIST_SIZE,
) -> list[dict[str, Any]]:
    entries = library["entries"]
    if len(entries) <= limit:
        return entries
    index = library.get("search_index")
    if not isinstance(index, dict) or index.get("method") != "unique-amino-acid-kmer-inverted-index":
        index = _build_search_index(entries)
    k = int(index.get("k", INDEX_K))
    query_kmers = _kmers(query, k)
    overlaps: dict[int, int] = {}
    postings = index.get("postings") or {}
    for kmer in query_kmers:
        for entry_index in postings.get(kmer, []):
            overlaps[int(entry_index)] = overlaps.get(int(entry_index), 0) + 1
    counts = index.get("entry_kmer_counts") or []
    lengths = index.get("entry_lengths") or []
    ranked = sorted(
        range(len(entries)),
        key=lambda entry_index: (
            overlaps.get(entry_index, 0) / max(
                len(query_kmers)
                + (int(counts[entry_index]) if entry_index < len(counts) else len(_kmers(str(entries[entry_index]["reference_sequence"]), k)))
                - overlaps.get(entry_index, 0),
                1,
            ),
            min(len(query), int(lengths[entry_index]) if entry_index < len(lengths) else len(str(entries[entry_index]["reference_sequence"])))
            / max(len(query), int(lengths[entry_index]) if entry_index < len(lengths) else len(str(entries[entry_index]["reference_sequence"]))),
            -entry_index,
        ),
        reverse=True,
    )
    return [entries[index] for index in ranked[:limit]]


def build_function_library(functional_assets: list[dict[str, Any]]) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    seen: set[str] = set()
    for index, raw_asset in enumerate(functional_assets, start=1):
        asset = load_functional_asset(None, json.dumps(raw_asset))
        if asset is None:
            continue
        sequence = str(asset.get("reference_sequence") or "")
        validate_sequence(sequence)
        function = asset.get("function") or {}
        entry_id = str(
            asset.get("uniprot_accession")
            or function.get("name")
            or f"entry_{index}"
        )
        if entry_id in seen:
            raise ValueError(f"duplicate function-library entry_id: {entry_id}")
        seen.add(entry_id)
        entries.append({"entry_id": entry_id, **asset})
    if not entries:
        raise ValueError("function library requires at least one functional-reference JSON entry")
    if len(entries) > MAX_LIBRARY_ENTRIES:
        raise ValueError(
            f"targeted function libraries are limited to {MAX_LIBRARY_ENTRIES} entries; "
            "use a dedicated local similarity tool for larger databases"
        )
    return {
        "schema_version": FUNCTION_LIBRARY_SCHEMA,
        "entry_count": len(entries),
        "entries": entries,
        "search_index": _build_search_index(entries),
    }


def function_library_json(library: dict[str, Any]) -> str:
    return json.dumps(library, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def load_function_library(path: str | None, data: str | None) -> dict[str, Any] | None:
    if not path and not data:
        return None
    text = data if data is not None else Path(str(path)).read_text(encoding="utf-8-sig")
    try:
        library = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid function-library JSON: {exc}") from exc
    if library.get("schema_version") != FUNCTION_LIBRARY_SCHEMA:
        raise ValueError(f"function library must use schema_version {FUNCTION_LIBRARY_SCHEMA}")
    entries = library.get("entries")
    if not isinstance(entries, list) or not entries:
        raise ValueError("function library entries must be a non-empty array")
    if len(entries) > MAX_LIBRARY_ENTRIES:
        raise ValueError(f"function library exceeds the {MAX_LIBRARY_ENTRIES}-entry targeted-library limit")
    seen: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("every function-library entry must be an object")
        entry_id = str(entry.get("entry_id") or "")
        if not entry_id or entry_id in seen:
            raise ValueError("function-library entry_id values must be present and unique")
        seen.add(entry_id)
        validate_sequence(str(entry.get("reference_sequence") or ""))
        load_functional_asset(None, json.dumps(entry))
    search_index = library.get("search_index")
    if search_index is not None:
        if not isinstance(search_index, dict) or search_index.get("method") != "unique-amino-acid-kmer-inverted-index":
            raise ValueError("function-library search_index is not supported")
        if len(search_index.get("entry_kmer_counts", [])) != len(entries):
            raise ValueError("function-library search_index entry count does not match entries")
    return library


def _map_sites(
    entry: dict[str, Any], query: str, position_map: dict[int, int | None]
) -> list[dict[str, Any]]:
    reference = str(entry["reference_sequence"])
    mapped_sites: list[dict[str, Any]] = []
    for site in entry.get("sites", []):
        mapped_residues: list[dict[str, Any]] = []
        for residue in site.get("residues", []):
            reference_position = int(residue["position"])
            expected = str(residue["residue"]).upper()
            if reference_position < 1 or reference_position > len(reference):
                raise ValueError(f"function-library site position {reference_position} is outside its sequence")
            if reference[reference_position - 1] != expected:
                raise ValueError(
                    f"function-library site expects {expected}{reference_position}, which does not match its sequence"
                )
            query_position = position_map.get(reference_position)
            observed = query[query_position - 1] if query_position else None
            mapped_residues.append(
                {
                    "reference_position": reference_position,
                    "query_position": query_position,
                    "expected_residue": expected,
                    "observed_residue": observed,
                    "state": _state(expected, observed),
                    "role": residue.get("role"),
                }
            )
        altered = [item for item in mapped_residues if item["state"] != "preserved"]
        mapped_sites.append(
            {
                "site_id": site.get("site_id"),
                "label": site.get("label") or site.get("site_id") or "Functional site",
                "site_type": site.get("site_type", "functional_site"),
                "ligand": site.get("ligand"),
                "cofactor": site.get("cofactor"),
                "substrate": site.get("substrate"),
                "source": site.get("source") or entry.get("source"),
                "state": "preserved" if not altered else "perturbed",
                "residues": mapped_residues,
            }
        )
    return mapped_sites


def _map_domains(
    entry: dict[str, Any], query: str, position_map: dict[int, int | None]
) -> list[dict[str, Any]]:
    domains: list[dict[str, Any]] = []
    for domain in entry.get("domains", []):
        start, end = int(domain["start"]), int(domain["end"])
        mapped = [position_map.get(position) for position in range(start, end + 1)]
        positions = [position for position in mapped if position]
        if not positions:
            continue
        domains.append(
            {
                "name": domain.get("name"),
                "accession": domain.get("accession"),
                "source": domain.get("source"),
                "query_start": min(positions),
                "query_end": max(positions),
                "mapped_fraction": round(len(positions) / max(end - start + 1, 1), 6),
            }
        )
    return domains


def infer_sequence_function(
    record: SequenceRecord,
    library: dict[str, Any] | None,
    *,
    max_hits: int = 5,
) -> tuple[list[MetricResult], list[Annotation], list[Finding]]:
    if library is None:
        return [], [], []
    hypotheses: list[dict[str, Any]] = []
    shortlisted = _shortlist_entries(library, record.sequence)
    for entry in shortlisted:
        stats = _relationship(str(entry["reference_sequence"]), record.sequence)
        tier = _relationship_tier(stats)
        if tier is None:
            continue
        position_map = stats.pop("position_map")
        sites = _map_sites(entry, record.sequence, position_map)
        critical = [item for item in sites if item["site_type"] in CRITICAL_SITE_TYPES]
        binding = [
            item for item in sites
            if item["site_type"] in BINDING_SITE_TYPES
            or item.get("ligand") or item.get("cofactor") or item.get("substrate")
        ]
        critical_preserved = sum(item["state"] == "preserved" for item in critical)
        contradictions: list[str] = []
        if critical and critical_preserved != len(critical):
            contradictions.append(
                f"{len(critical) - critical_preserved}/{len(critical)} transferred catalytic sites are perturbed"
            )
        if tier == "strong" and (not critical or critical_preserved == len(critical)):
            confidence = "high" if critical else "medium"
        elif tier == "moderate" and critical and critical_preserved == len(critical):
            confidence = "medium"
        else:
            confidence = "low"
        function = entry.get("function") or {}
        hypotheses.append(
            {
                "entry_id": entry["entry_id"],
                "uniprot_accession": entry.get("uniprot_accession"),
                "function_name": function.get("name"),
                "function_description": function.get("description"),
                "ec_numbers": function.get("ec_numbers", []),
                "catalytic_activities": function.get("catalytic_activities", []),
                "cofactors": function.get("cofactors", []),
                "relationship_tier": tier,
                "confidence": confidence,
                **stats,
                "scope": "whole_chain" if stats["query_coverage"] >= 0.70 else "component",
                "domains": _map_domains(entry, record.sequence, position_map),
                "sites": sites,
                "critical_site_summary": {
                    "total": len(critical),
                    "preserved": critical_preserved,
                    "perturbed": len(critical) - critical_preserved,
                },
                "binding_site_summary": {
                    "total": len(binding),
                    "preserved": sum(item["state"] == "preserved" for item in binding),
                    "perturbed": sum(item["state"] != "preserved" for item in binding),
                },
                "contradictions": contradictions,
                "rescue_suggestions": [
                    {
                        "site_id": site.get("site_id"),
                        "site_label": site.get("label"),
                        "query_position": residue["query_position"],
                        "current_residue": residue["observed_residue"],
                        "suggested_residue": residue["expected_residue"],
                        "mutation": (
                            f"{residue['observed_residue']}{residue['query_position']}{residue['expected_residue']}"
                            if residue["query_position"] and residue["observed_residue"] else None
                        ),
                        "rationale": "restore the curated reference residue for this transferred site",
                        "claim_limit": "does not predict restored activity, affinity or specificity",
                    }
                    for site in sites
                    if site["site_type"] in CRITICAL_SITE_TYPES | BINDING_SITE_TYPES
                    for residue in site["residues"]
                    if residue["state"] != "preserved"
                ],
                "source": entry.get("source"),
            }
        )
    tier_rank = {"strong": 2, "moderate": 1, "weak": 0}
    confidence_rank = {"high": 2, "medium": 1, "low": 0}
    hypotheses.sort(
        key=lambda item: (
            tier_rank[item["relationship_tier"]],
            confidence_rank[item["confidence"]],
            item["aligned_identity"],
            min(item["reference_coverage"], item["query_coverage"]),
        ),
        reverse=True,
    )
    component_hypotheses: list[dict[str, Any]] = []
    for hypothesis in hypotheses:
        start, end = int(hypothesis["query_start"]), int(hypothesis["query_end"])
        length = max(end - start + 1, 1)
        redundant = False
        for selected in component_hypotheses:
            overlap = max(0, min(end, int(selected["query_end"])) - max(start, int(selected["query_start"])) + 1)
            selected_length = max(int(selected["query_end"]) - int(selected["query_start"]) + 1, 1)
            if overlap / min(length, selected_length) >= 0.60:
                redundant = True
                break
        if not redundant:
            component_hypotheses.append(hypothesis)
        if len(component_hypotheses) >= max_hits:
            break
    hypotheses = hypotheses[:max_hits]
    annotations: list[Annotation] = []
    findings: list[Finding] = []
    best = hypotheses[0] if hypotheses else None
    for component_index, best_component in enumerate(component_hypotheses, start=1):
        annotations.append(
            Annotation(
                annotation_id="function.sequence_library_hypothesis",
                category="sequence-based function hypothesis",
                label=str(best_component.get("function_name") or best_component["entry_id"]),
                description=(
                    f"Component {component_index} targeted-library relationship is {best_component['relationship_tier']} "
                    f"({best_component['aligned_identity']:.1%} aligned identity; "
                    f"{best_component['reference_coverage']:.1%} reference coverage). "
                    "This is a function hypothesis, not experimental annotation."
                ),
                start=int(best_component["query_start"]),
                end=int(best_component["query_end"]),
                matched_sequence=record.sequence[int(best_component["query_start"]) - 1:int(best_component["query_end"])],
                confidence=best_component["confidence"],
                evidence_level="curated local sequence-library transfer",
                details=best_component,
            )
        )
        if best_component["relationship_tier"] in {"strong", "moderate"}:
            for domain in best_component["domains"]:
                if domain["mapped_fraction"] < 0.70:
                    continue
                annotations.append(
                    Annotation(
                        annotation_id="function.sequence_library_domain",
                        category="homology-transferred domain hypothesis",
                        label=str(domain.get("name") or domain.get("accession") or "Domain"),
                        description=(
                            f"Domain boundary transferred from {best_component['entry_id']} with "
                            f"{domain['mapped_fraction']:.1%} residue mapping; confirm with Pfam HMM evidence."
                        ),
                        start=domain["query_start"],
                        end=domain["query_end"],
                        matched_sequence=record.sequence[domain["query_start"] - 1:domain["query_end"]],
                        confidence="medium" if best_component["relationship_tier"] == "strong" else "low",
                        evidence_level="curated local sequence-library transfer",
                        details=domain,
                    )
                )
            for site in best_component["sites"]:
                positions = [item["query_position"] for item in site["residues"] if item["query_position"]]
                if not positions:
                    continue
                annotations.append(
                    Annotation(
                        annotation_id="function.sequence_library_site",
                        category="homology-transferred site hypothesis",
                        label=str(site["label"]),
                        description=(
                            f"{site['label']} transferred from {best_component['entry_id']} is {site['state']}. "
                            "Sequence relationship alone does not prove activity or binding."
                        ),
                        start=min(positions),
                        end=max(positions),
                        matched_sequence=record.sequence[min(positions) - 1:max(positions)],
                        confidence=best_component["confidence"],
                        evidence_level="curated local sequence-library transfer",
                        details=site,
                    )
                )
                if site["state"] != "preserved" and site["site_type"] in CRITICAL_SITE_TYPES | BINDING_SITE_TYPES:
                    altered = [item for item in site["residues"] if item["state"] != "preserved"]
                    findings.append(
                        Finding(
                            rule_id="function.inferred_site_perturbed",
                            category="functional_integrity",
                            severity="medium",
                            title="Homology-transferred functional site differs",
                            description=(
                                f"{site['label']} from {best_component['entry_id']} differs at "
                                + ", ".join(
                                    f"{item['expected_residue']}{item['reference_position']}"
                                    f"->{item['observed_residue'] or 'deletion'}"
                                    for item in altered
                                )
                                + ". This lowers confidence in the transferred function/binding hypothesis."
                            ),
                            start=min((item["query_position"] for item in altered if item["query_position"]), default=None),
                            end=max((item["query_position"] for item in altered if item["query_position"]), default=None),
                            evidence_level="curated local sequence-library transfer",
                        )
                    )
    metric = MetricResult(
        metric_id="sequence_function_hypotheses",
        label="Sequence-based function and binding hypotheses",
        value={
            "best_hypothesis": best,
            "reported_hypotheses": hypotheses,
            "component_hypotheses": component_hypotheses,
            "library_entry_count": len(library["entries"]),
            "shortlisted_entry_count": len(shortlisted),
            "shortlist_method": (
                "all entries" if len(library["entries"]) <= ALIGNMENT_SHORTLIST_SIZE
                else "local unique 3-mer inverted index"
            ),
        },
        unit=None,
        method="global alignment against a targeted curated local library with explicit coverage, site conservation and contradiction checks",
        applicability="related proteins represented in the supplied curated library; not remote-homology discovery",
        evidence_level="curated local sequence-library transfer",
        notes=(
            "Relationship tiers are conservative workflow thresholds, not universal function boundaries. "
            "Exact substrate specificity and binding affinity are not inferred from sequence alone."
        ),
    )
    return [metric], annotations, findings
