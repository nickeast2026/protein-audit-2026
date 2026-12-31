"""Combine function evidence without hiding its source or uncertainty."""

from __future__ import annotations

from typing import Any

from .models import MetricResult


def integrated_function_evidence(metrics: list[MetricResult]) -> MetricResult:
    by_id = {metric.metric_id: metric for metric in metrics}
    library_metric = by_id.get("sequence_function_hypotheses")
    pfam_metric = by_id.get("pfam_domain_analysis")
    interpro_metric = by_id.get("interpro_domain_analysis")
    reference_metric = by_id.get("functional_reference_mapping")
    structure_metric = by_id.get("local_structure_context")
    architecture_metric = by_id.get("domain_architecture_integrity")

    best: dict[str, Any] | None = None
    components: list[dict[str, Any]] = []
    if library_metric and isinstance(library_metric.value, dict):
        best = library_metric.value.get("best_hypothesis")
        components = list(library_metric.value.get("component_hypotheses", []))
    pfam_hits: list[dict[str, Any]] = []
    if pfam_metric and isinstance(pfam_metric.value, dict):
        pfam_hits = list(pfam_metric.value.get("accepted_hits", []))
    interpro_hits: list[dict[str, Any]] = []
    interpro_entries: list[dict[str, Any]] = []
    if interpro_metric and isinstance(interpro_metric.value, dict):
        interpro_hits = list(interpro_metric.value.get("accepted_hits", []))
        interpro_entries = list(interpro_metric.value.get("interpro_entries", []))
    reference_value = (
        reference_metric.value
        if reference_metric and isinstance(reference_metric.value, dict)
        else None
    )

    support: list[str] = []
    contradictions: list[str] = []
    binding: list[dict[str, Any]] = []
    critical = {"total": 0, "preserved": 0, "perturbed": 0}
    function_name: str | None = None
    confidence = "insufficient"

    if best:
        effective_components = components or [best]
        component_names = [
            str(item.get("function_name") or item.get("entry_id"))
            for item in effective_components
        ]
        function_name = (
            "Fusion/multi-component: " + " + ".join(component_names)
            if len(effective_components) > 1 else component_names[0]
        )
        confidence_order = {"high": 2, "medium": 1, "low": 0}
        confidence = min(
            (str(item.get("confidence") or "low") for item in effective_components),
            key=lambda value: confidence_order.get(value, 0),
        )
        for component in effective_components:
            support.append(
                f"{component['relationship_tier']} targeted-library {component.get('scope', 'relationship')}: "
                f"{component['aligned_identity']:.1%} aligned identity, "
                f"{component['reference_coverage']:.1%} reference coverage at "
                f"{component.get('query_start')}-{component.get('query_end')}"
            )
            contradictions.extend(str(item) for item in component.get("contradictions", []))
            summary = component.get("critical_site_summary") or {}
            for key in critical:
                critical[key] += int(summary.get(key, 0))
            for site in component.get("sites", []):
                if site.get("site_type") in {
                    "binding_site", "cofactor_binding", "metal_binding", "nucleotide_binding",
                    "substrate_binding", "ligand_binding",
                } or site.get("ligand") or site.get("cofactor") or site.get("substrate"):
                    binding.append(site)
    if pfam_hits:
        support.append(
            "Pfam gathering-threshold domains: "
            + ", ".join(f"{hit['name']} ({hit['accession']})" for hit in pfam_hits)
        )
    if interpro_hits:
        labels = [
            f"{item.get('description') or item['accession']} ({item['accession']})"
            for item in interpro_entries
        ]
        support.append(
            f"imported InterProScan signatures ({len(interpro_hits)} matches)"
            + (": " + ", ".join(labels[:8]) if labels else "")
        )
    if reference_value:
        site_summary = reference_value.get("site_summary") or {}
        support.append(
            f"curated reference-site mapping: {site_summary.get('preserved', 0)}/"
            f"{site_summary.get('total', 0)} sites preserved"
        )
        if site_summary.get("perturbed", 0):
            contradictions.append(f"{site_summary['perturbed']} curated reference sites are perturbed")
        if not best:
            function = reference_value.get("function") or {}
            function_name = function.get("name") or function.get("description")
        for site in reference_value.get("sites", []):
            if site.get("site_type") in {
                "binding_site", "cofactor_binding", "metal_binding", "nucleotide_binding",
                "substrate_binding", "ligand_binding",
            } or site.get("ligand") or site.get("cofactor") or site.get("substrate"):
                binding.append(site)
    if structure_metric:
        support.append("a supplied local structure was mapped to the sequence")
    architecture = (
        architecture_metric.value
        if architecture_metric and isinstance(architecture_metric.value, dict)
        else None
    )
    if architecture:
        if architecture.get("status") == "consistent":
            support.append("Pfam domain order and copy number agree with the curated relationship")
        elif architecture.get("status") == "review":
            contradictions.append("Pfam domain architecture differs from the curated relationship")

    if best:
        status = "supported_hypothesis"
        statement = (
            f"Supported component hypothesis: {function_name}. "
            "This is sequence/reference evidence, not an experimental function assignment."
        )
    elif pfam_hits or interpro_hits:
        status = "family_level_only"
        confidence = "family-level"
        if interpro_entries:
            descriptions = [
                str(item.get("description") or item["accession"])
                for item in interpro_entries[:3]
            ]
            function_name = "InterPro context: " + "; ".join(descriptions)
        statement = (
            "Domain/signature evidence supports a family-level context, but exact biochemical "
            "function, substrate and activity remain unresolved."
        )
    elif reference_value:
        status = "reference_context_only"
        confidence = "reference-dependent"
        statement = (
            "Function is inherited only from the explicitly supplied reference; this run did not discover it de novo."
        )
    else:
        status = "insufficient_evidence"
        statement = "No local domain or curated sequence-reference evidence was supplied for function inference."

    binding_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for site in binding:
        key = (
            str(site.get("site_id") or site.get("label") or "binding site"),
            str(site.get("site_type") or ""),
            str(site.get("ligand") or site.get("cofactor") or site.get("substrate") or ""),
        )
        binding_by_key[key] = site
    binding = list(binding_by_key.values())

    return MetricResult(
        metric_id="integrated_function_evidence",
        label="Integrated function and binding evidence",
        value={
            "status": status,
            "function_name": function_name,
            "confidence": confidence,
            "statement": statement,
            "supporting_evidence": support,
            "contradictions": contradictions,
            "pfam_domains": pfam_hits,
            "interpro_matches": interpro_hits,
            "interpro_entries": interpro_entries,
            "binding_hypotheses": binding,
            "critical_site_summary": critical,
            "domain_architecture": architecture,
            "function_components": components or ([best] if best else []),
            "rescue_suggestions": [
                suggestion
                for component in (components or ([best] if best else []))
                for suggestion in component.get("rescue_suggestions", [])
            ],
        },
        unit=None,
        method="explicit evidence integration across targeted sequence relationships, Pfam/InterPro calls, curated sites and local structure",
        applicability="hypothesis generation and design review; not a biochemical function, substrate, affinity or activity measurement",
        evidence_level="evidence-weighted local inference",
        citation_keys=tuple(sorted({
            key
            for metric in (library_metric, pfam_metric, interpro_metric, reference_metric, structure_metric, architecture_metric)
            if metric is not None
            for key in metric.citation_keys
        })),
        notes="No composite probability is calculated because the evidence sources are not independent or uniformly calibrated.",
    )
