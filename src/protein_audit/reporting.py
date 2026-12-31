"""Write a self-contained, offline audit bundle."""

from __future__ import annotations

import csv
import html
import io
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .models import AnalysisResult, AuditConfig, PanelConfig, PanelSelection
from .mutation_interaction import mutation_interaction_context, unmapped_interaction_context
from .provenance import build_manifest


def _json_default(value: Any) -> Any:
    if hasattr(value, "__dataclass_fields__"):
        return asdict(value)
    raise TypeError(f"cannot serialize {type(value).__name__}")


# Per-sequence characterisation reported on every candidate. These are the
# ProtParam-style parameters a user wants whatever the campaign is for, and
# they are computed by analyze_record regardless, so surfacing them costs
# nothing beyond the columns.
PHYSICOCHEMICAL_FIELDS = [
    "molecular_weight_average",
    "theoretical_pi",
    "net_charge",
    "gravy",
    "aliphatic_index",
    "instability_index",
    "extinction_coefficient_reduced",
    "extinction_coefficient_oxidized",
]


def _metric_display(value: object) -> str:
    if value is None:
        return "not calculated"
    if isinstance(value, dict):
        return json.dumps(value, sort_keys=True)
    return str(value)


def _protease_table(result: AnalysisResult) -> str:
    metric = result.metric_map().get("protease_susceptibility_map")
    if not metric or not isinstance(metric.value, dict):
        return ""
    rows: list[str] = []
    for enzyme, details in metric.value.items():
        positions = ", ".join(str(item) for item in details["cut_after_positions"]) or "none"
        contexts = ", ".join(str(item) for item in details["contexts"]) or "none"
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(enzyme))}</td>"
            f"<td>{html.escape(str(details['rule']))}</td>"
            f"<td>{details['cut_count']}</td>"
            f"<td>{html.escape(positions)}</td>"
            f"<td>{html.escape(contexts)}</td>"
            f"<td>{details['site_density_per_100_residues']}</td>"
            f"<td>{details['median_complete_digest_fragment_length']}</td>"
            "</tr>"
        )
    return (
        "<h3>Protease susceptibility map</h3>"
        "<p class='method-note'>Theoretical complete-digest sites for accessible, unmodified sequence. "
        "These are not degradation rates or in-vivo half-life predictions.</p>"
        "<div class='table-scroll'><table><thead><tr><th>Protease</th><th>Rule</th><th>Sites</th>"
        "<th>Cut after residue</th><th>Local contexts</th><th>Sites / 100 aa</th><th>Median fragment</th>"
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div>"
    )


def _signal_summary(result: AnalysisResult) -> str:
    metric = result.metric_map().get("signal_peptide_heuristic")
    if not metric or not isinstance(metric.value, dict):
        return ""
    value = metric.value
    candidates = ", ".join(str(item) for item in value["candidate_cleavage_after_positions"]) or "none"
    core = value["best_hydrophobic_core"]
    detected = "signal-peptide-like evidence detected" if value["detected"] else "not detected"
    core_text = (
        f"{core['start']}-{core['end']} (mean Kyte-Doolittle {core['mean_kyte_doolittle']})"
        if core["start"] is not None else "not available for this sequence length"
    )
    return (
        "<h3>N-terminal signal-site evidence</h3>"
        f"<p><strong>{html.escape(detected.capitalize())}</strong>; heuristic likeness "
        f"{float(value['likeness_0_to_1']):.3f}. Candidate cleavage after: {html.escape(candidates)}. "
        f"Best hydrophobic core: {html.escape(core_text)}.</p>"
        "<p class='method-note'>This transparent sequence heuristic is not SignalP and cannot reliably "
        "distinguish a cleaved signal peptide from a signal anchor.</p>"
    )


def _protein_sol_summary(result: AnalysisResult) -> str:
    metric = result.metric_map().get("protein_sol_sequence_solubility")
    if not metric or not isinstance(metric.value, dict):
        return ""
    value = metric.value
    return (
        "<div class='score-card'><div><strong>Protein-Sol score</strong>"
        f"<span class='score'>{float(value['scaled_score_0_to_1']):.3f}</span></div>"
        f"<p>{html.escape(str(value['relative_to_population']).capitalize())} the Niwa population "
        f"reference ({float(value['population_reference_score']):.3f}). This is a comparative "
        "sequence-model output, not measured thermodynamic solubility.</p></div>"
    )


def _experimental_evidence_summary(result: AnalysisResult) -> str:
    metric = result.metric_map().get("experimental_evidence_context")
    if not metric or not isinstance(metric.value, dict):
        return ""
    value = metric.value
    status = str(value.get("status") or "no_match")
    exact_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(item.get('property_type') or ''))}</td>"
        f"<td>{html.escape(str(item.get('relation') or '='))} "
        f"{html.escape(str(item.get('value_real') if item.get('value_real') is not None else item.get('value_text') or ''))}</td>"
        f"<td>{html.escape(str(item.get('unit') or ''))}</td>"
        f"<td>{html.escape(str(item.get('assay_system') or ''))}</td>"
        f"<td>{html.escape(str(item.get('expression_host') or 'not reported'))}</td>"
        f"<td>{html.escape(str(item.get('source_id') or ''))}: "
        f"{html.escape(str(item.get('source_record_id') or ''))}</td>"
        "</tr>"
        for item in value.get("exact_sequence_measurements", [])[:50]
    ) or "<tr><td colspan='6'>No exact-sequence measurement matched.</td></tr>"
    accession_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(item.get('property_type') or ''))}</td>"
        f"<td>{html.escape(str(item.get('relation') or '='))} "
        f"{html.escape(str(item.get('value_real') if item.get('value_real') is not None else item.get('value_text') or ''))}</td>"
        f"<td>{html.escape(str(item.get('unit') or ''))}</td>"
        f"<td>{html.escape(str(item.get('assay_system') or ''))}</td>"
        f"<td>{html.escape(str(item.get('source_id') or ''))}: {html.escape(str(item.get('source_record_id') or ''))}</td>"
        "</tr>"
        for item in value.get("accession_linked_measurements", [])[:50]
    ) or "<tr><td colspan='5'>No accession-linked record matched.</td></tr>"
    family_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(item.get('namespace') or ''))}:{html.escape(str(item.get('accession') or ''))}</td>"
        f"<td>{html.escape(str(item.get('property_type') or ''))}</td>"
        f"<td>{html.escape(str(item.get('assay_system') or ''))}</td>"
        f"<td>{int(item.get('sequence_count') or 0)}</td>"
        f"<td>{int(item.get('measurement_count') or 0)}</td>"
        f"<td>{html.escape(str(item.get('minimum') if item.get('minimum') is not None else ''))} / "
        f"{html.escape(str(round(float(item['mean']), 5)) if item.get('mean') is not None else '')} / "
        f"{html.escape(str(item.get('maximum') if item.get('maximum') is not None else ''))} "
        f"{html.escape(str(item.get('unit') or ''))}</td>"
        "</tr>"
        for item in value.get("family_context_summaries", [])[:50]
    ) or "<tr><td colspan='6'>No assay-compatible family measurement summary matched.</td></tr>"
    return (
        "<section class='experimental-evidence'><h3>Experimental evidence</h3>"
        f"<p><strong>{html.escape(status.replace('_', ' ').capitalize())}</strong>. "
        "Exact-sequence records are direct evidence for this amino-acid sequence. Family rows are "
        "contextual priors only and are not measurements or predictions for this candidate.</p>"
        "<h4>Exact-sequence measurements</h4><div class='table-scroll'><table><thead><tr>"
        "<th>Property</th><th>Value</th><th>Unit</th><th>Assay</th><th>Host</th><th>Source record</th>"
        f"</tr></thead><tbody>{exact_rows}</tbody></table></div>"
        "<h4>Accession-linked records</h4><p class='method-note'>These records cite the same database accession, "
        "but the reported construct or engineered variant may not be sequence-resolved. They are context, not exact-sequence evidence.</p>"
        "<div class='table-scroll'><table><thead><tr><th>Property</th><th>Value</th><th>Unit</th><th>Assay</th><th>Source record</th>"
        f"</tr></thead><tbody>{accession_rows}</tbody></table></div>"
        "<h4>Family-level experimental context</h4><div class='table-scroll'><table><thead><tr>"
        "<th>Family</th><th>Property</th><th>Assay</th><th>Sequences</th><th>Measurements</th><th>Min / mean / max</th>"
        f"</tr></thead><tbody>{family_rows}</tbody></table></div>"
        "<p class='method-note'>Rows are stratified by property, assay system and unit; unlike experiments are not pooled.</p></section>"
    )


def _integrated_function_summary(result: AnalysisResult) -> str:
    metric = result.metric_map().get("integrated_function_evidence")
    if not metric or not isinstance(metric.value, dict):
        return ""
    value = metric.value
    name = value.get("function_name") or "Unresolved"
    confidence = str(value.get("confidence") or "insufficient")
    support = "".join(
        f"<li>{html.escape(str(item))}</li>" for item in value.get("supporting_evidence", [])
    ) or "<li>No local function evidence supplied.</li>"
    contradictions = "".join(
        f"<li>{html.escape(str(item))}</li>" for item in value.get("contradictions", [])
    ) or "<li>No explicit contradiction detected in the supplied evidence.</li>"
    binding_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(site.get('label') or site.get('site_id') or 'Binding site'))}</td>"
        f"<td>{html.escape(str(site.get('site_type') or '').replace('_', ' '))}</td>"
        f"<td>{html.escape(str(site.get('state') or 'hypothesis'))}</td>"
        f"<td>{html.escape(str(site.get('ligand') or site.get('cofactor') or site.get('substrate') or 'unspecified'))}</td>"
        "</tr>"
        for site in value.get("binding_hypotheses", [])
    ) or "<tr><td colspan='4'>No residue-level binding hypothesis available.</td></tr>"
    architecture = value.get("domain_architecture") or {}
    architecture_text = str(architecture.get("status") or "not assessed").replace("_", " ")
    rescue_rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(item.get('mutation') or 'unmapped'))}</td>"
        f"<td>{html.escape(str(item.get('site_label') or item.get('site_id') or 'Functional site'))}</td>"
        f"<td>{html.escape(str(item.get('rationale') or ''))}</td>"
        f"<td>{html.escape(str(item.get('claim_limit') or ''))}</td>"
        "</tr>"
        for item in value.get("rescue_suggestions", [])
    ) or "<tr><td colspan='4'>No residue-restoration suggestion.</td></tr>"
    return (
        "<section class='function-call'><h3>Function and binding hypothesis</h3>"
        f"<p><strong>{html.escape(str(name))}</strong> "
        f"<span class='review-pill caution'>{html.escape(confidence)} confidence</span></p>"
        f"<p>{html.escape(str(value.get('statement') or ''))}</p>"
        f"<h4>Supporting evidence</h4><ul>{support}</ul>"
        f"<h4>Contradictions and caveats</h4><ul>{contradictions}</ul>"
        f"<p><strong>Domain architecture:</strong> {html.escape(architecture_text)}</p>"
        "<h4>Binding/cofactor hypotheses</h4><table><thead><tr><th>Site</th><th>Type</th>"
        f"<th>Status</th><th>Ligand/cofactor/substrate</th></tr></thead><tbody>{binding_rows}</tbody></table>"
        "<h4>Residue-restoration hypotheses</h4><table><thead><tr><th>Suggested change</th><th>Site</th>"
        f"<th>Rationale</th><th>Limit</th></tr></thead><tbody>{rescue_rows}</tbody></table></section>"
    )


def _functional_summary(result: AnalysisResult) -> str:
    metric = result.metric_map().get("functional_reference_mapping")
    if not metric or not isinstance(metric.value, dict):
        return ""
    value = metric.value
    function = value.get("function") or {}
    function_text = function.get("description") or function.get("name") or "No narrative function supplied."
    rows: list[str] = []
    for site in value.get("sites", []):
        changed = [
            f"{item['expected_residue']}{item['reference_position']}→{item['observed_residue'] or 'del'}"
            for item in site["residues"] if item["state"] != "preserved"
        ]
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(site['label']))}</td>"
            f"<td>{html.escape(str(site['site_type']).replace('_', ' '))}</td>"
            f"<td>{html.escape(str(site['state']).replace('_', ' '))}</td>"
            f"<td>{html.escape(', '.join(changed) or 'none')}</td>"
            f"<td>{html.escape(str(site.get('ligand') or site.get('cofactor') or site.get('substrate') or ''))}</td>"
            f"<td>{html.escape(str(site.get('source') or ''))}</td>"
            "</tr>"
        )
    table = (
        "<table><thead><tr><th>Site</th><th>Type</th><th>Status</th><th>Changes</th>"
        f"<th>Ligand/cofactor/substrate</th><th>Source</th></tr></thead><tbody>{''.join(rows)}</tbody></table>"
        if rows else "<p>No functional sites were supplied.</p>"
    )
    return (
        "<h3>Reference function and site integrity</h3>"
        f"<p>{html.escape(str(function_text))}</p>{table}"
    )


def _structure_summary(result: AnalysisResult) -> str:
    metric = result.metric_map().get("local_structure_context")
    if not metric or not isinstance(metric.value, dict):
        return ""
    value = metric.value
    ligand_names = ", ".join(sorted({str(item["name"]) for item in value.get("ligands", [])})) or "none"
    contexts = ", ".join(
        str(item["mutation"]) for item in value.get("mutation_contexts", [])
        if item.get("heteroatom_contacts")
    ) or "none"
    confidence = (
        f"; mean pLDDT {value['mean_plddt']}" if value.get("mean_plddt") is not None else ""
    )
    unresolved = value.get("unresolved_target_ranges", [])
    unresolved_text = ", ".join(
        str(item["start"]) if item["start"] == item["end"] else f"{item['start']}-{item['end']}"
        for item in unresolved
    ) or "none"
    exposure_contexts = ", ".join(
        f"{item['mutation']}: {str(item.get('exposure_proxy', 'unknown')).replace('_', ' ')}"
        for item in value.get("mutation_contexts", [])
    ) or "none"
    return (
        "<h3>Local structural context</h3>"
        f"<p>{html.escape(str(value['kind']).capitalize())} structure, chain {html.escape(str(value['chain']))}; "
        f"{float(value['mapped_coverage']):.1%} reference coverage and {float(value['mapped_identity']):.1%} "
        f"identity{html.escape(confidence)}. Non-water hetero groups: {html.escape(ligand_names)}. "
        f"Mutations contacting a hetero group: {html.escape(contexts)}.</p>"
        f"<p>Unresolved reference positions: {html.escape(unresolved_text)}. "
        f"Mutation exposure proxy: {html.escape(exposure_contexts)}.</p>"
        "<p class='method-note'>Exposure uses local C-alpha neighbor density and is not calculated solvent-accessible surface area.</p>"
    )


def _pfam_summary(result: AnalysisResult) -> str:
    metric = result.metric_map().get("pfam_domain_analysis")
    if not metric or not isinstance(metric.value, dict):
        return ""
    value = metric.value
    rows = "".join(
        "<tr>"
        f"<td>{html.escape(str(hit['name']))}</td><td>{html.escape(str(hit['accession']))}</td>"
        f"<td>{hit['alignment_from']}-{hit['alignment_to']}</td><td>{hit['domain_score']}</td>"
        f"<td>{hit['domain_ga']}</td><td>{hit['domain_margin_bits']:+.3f}</td></tr>"
        for hit in value.get("accepted_hits", [])
    ) or "<tr><td colspan='6'>No Pfam hit passed its model-specific gathering thresholds.</td></tr>"
    crossing_items = "".join(
        f"<li>{html.escape(str(item['mutation_reverted']))} restores {html.escape(str(item['name']))}: "
        f"{item['candidate_domain_score']} → {item['reverted_domain_score']} bits "
        f"(threshold {item['domain_ga']}).</li>"
        for item in value.get("single_reversion_threshold_crossings", [])
    ) or "<li>No single-reversion threshold crossings.</li>"
    return (
        "<h3>Pfam domain evidence</h3><table><thead><tr><th>Domain</th><th>Accession</th>"
        f"<th>Positions</th><th>Score</th><th>Threshold</th><th>Margin</th></tr></thead><tbody>{rows}</tbody></table>"
        f"<h4>Counterfactual mutation checks</h4><ul>{crossing_items}</ul>"
    )


def build_summary_rows(
    results: list[AnalysisResult],
    selection: PanelSelection | None,
) -> list[dict[str, Any]]:
    """Return decision-first fields without inventing a composite biological score."""
    by_id = {result.record.identifier: result for result in results}
    selected_ids = selection.selected_ids if selection else [result.record.identifier for result in results]
    rows: list[dict[str, Any]] = []
    for rank, identifier in enumerate(selected_ids, start=1):
        result = by_id[identifier]
        metrics = result.metric_map()
        protein_sol = metrics.get("protein_sol_sequence_solubility")
        protein_sol_value = (
            float(protein_sol.value["scaled_score_0_to_1"])
            if protein_sol and isinstance(protein_sol.value, dict) and "scaled_score_0_to_1" in protein_sol.value
            else None
        )
        # Physicochemical characterisation is computed for every candidate by
        # analyze_record already; it was simply never written out on the screen
        # path. These are plain scalars, so a direct lookup is enough.
        physicochemical = {
            name: (
                float(metrics[name].value)
                if name in metrics and isinstance(metrics[name].value, (int, float))
                else None
            )
            for name in PHYSICOCHEMICAL_FIELDS
        }
        trained_metric = metrics.get("empirical_developability_prescreen")
        trained = (
            trained_metric.value
            if trained_metric and isinstance(trained_metric.value, dict) else {}
        )
        trained_heads = trained.get("heads") or {}
        trained_solubility = trained_heads.get("soluble_expression") or {}
        trained_thermal = trained_heads.get("thermal_stability") or {}
        trained_cross_species_thermal = (
            trained_heads.get("thermal_stability_cross_species") or {}
        )
        trained_ecoli_solubility = (
            trained_heads.get("soluble_expression_ecoli_netsolp") or {}
        )
        trained_ecoli_usability = (
            trained_heads.get("ecoli_purification_usability_netsolp") or {}
        )
        trained_small_scale_production = (
            trained_heads.get("ecoli_small_scale_production_sgc_stockholm") or {}
        )
        trained_large_scale_purification = (
            trained_heads.get("ecoli_large_scale_purification_sgc_toronto") or {}
        )
        netsolp = metrics.get("netsolp_ecoli_solubility_probability")
        netsolp_value = float(netsolp.value) if netsolp and netsolp.value is not None else None
        experimental_metric = metrics.get("experimental_evidence_context")
        experimental = (
            experimental_metric.value
            if experimental_metric and isinstance(experimental_metric.value, dict) else {}
        )
        exact_measurements = experimental.get("exact_sequence_measurements", [])
        exact_soluble_fraction = next(
            (item.get("value_real") for item in exact_measurements
             if item.get("property_type") == "soluble_fraction"), None
        )
        exact_soluble_yield_um = next(
            (item.get("value_real") for item in exact_measurements
             if item.get("property_type") == "soluble_yield" and item.get("unit") == "uM"), None
        )
        function_metric = metrics.get("functional_reference_mapping")
        function_summary = (
            function_metric.value.get("site_summary", {})
            if function_metric and isinstance(function_metric.value, dict) else None
        )
        structure_metric = metrics.get("local_structure_context")
        structure_value: dict[str, Any] = {}
        contact_mutations = []
        if structure_metric and isinstance(structure_metric.value, dict):
            structure_value = structure_metric.value
            contact_mutations = [
                str(item["mutation"])
                for item in structure_metric.value.get("mutation_contexts", [])
                if item.get("heteroatom_contacts")
            ]
        structure_mutation_contexts = list(structure_value.get("mutation_contexts", []))
        structure_fitness_metric = metrics.get("structure_aware_mutation_fitness")
        structure_fitness = (
            structure_fitness_metric.value
            if structure_fitness_metric and isinstance(structure_fitness_metric.value, dict)
            else {}
        )
        structure_fitness_heads = structure_fitness.get("endpoint_heads") or {}
        evolution_metric = metrics.get("evolution_aware_mutation_fitness")
        evolution_fitness = (
            evolution_metric.value
            if evolution_metric and isinstance(evolution_metric.value, dict) else {}
        )
        evolution_heads = evolution_fitness.get("endpoint_heads") or {}
        ligand_metric = metrics.get("declared_ligand_context")
        ligand_context = (
            ligand_metric.value
            if ligand_metric and isinstance(ligand_metric.value, dict) else {}
        )
        signal_metric = metrics.get("signal_peptide_heuristic")
        signal_detected = (
            bool(signal_metric.value.get("detected"))
            if signal_metric and isinstance(signal_metric.value, dict) else None
        )
        high = sum(item.severity == "high" for item in result.findings)
        medium = sum(item.severity == "medium" for item in result.findings)
        low = sum(item.severity == "low" for item in result.findings)
        integrated_metric = metrics.get("integrated_function_evidence")
        integrated = (
            integrated_metric.value
            if integrated_metric and isinstance(integrated_metric.value, dict)
            else {}
        )
        integrated_critical = integrated.get("critical_site_summary") or {}
        effective_function_summary = function_summary or (
            integrated_critical if int(integrated_critical.get("total", 0)) else None
        )
        functional_perturbed = (
            int(effective_function_summary.get("perturbed", 0))
            if effective_function_summary else 0
        )
        pfam_metric = metrics.get("pfam_domain_analysis")
        pfam_crossings = (
            len(pfam_metric.value.get("single_reversion_threshold_crossings", []))
            if pfam_metric and isinstance(pfam_metric.value, dict) else 0
        )
        interpro_metric = metrics.get("interpro_domain_analysis")
        interpro_match_count = (
            len(interpro_metric.value.get("accepted_hits", []))
            if interpro_metric and isinstance(interpro_metric.value, dict) else 0
        )
        mutation_metric = metrics.get("parent_relative_mutation_effect")
        mutation_effect = (
            mutation_metric.value
            if mutation_metric and isinstance(mutation_metric.value, dict) else {}
        )
        mutation_endpoint_scores = mutation_effect.get("cross_assay_mutation_endpoint_scores") or {}
        # Multi-site variants are scored by pooling per-mutation features with no
        # interaction term, so record whether the mutated positions can actually
        # reach each other before any rank derived from that pooling is trusted.
        mutation_interaction = (
            mutation_interaction_context(structure_mutation_contexts)
            if structure_mutation_contexts
            else unmapped_interaction_context(
                len((result.comparison or {}).get("mutations", []) if result.comparison else [])
            )
        )
        additivity_violated = bool(mutation_interaction.get("additivity_assumption_violated"))
        empirical_mutation_metric = metrics.get("empirical_single_mutation_stability")
        empirical_mutation = (
            empirical_mutation_metric.value
            if empirical_mutation_metric and isinstance(empirical_mutation_metric.value, dict)
            else {}
        )
        empirical_mutation_heads = empirical_mutation.get("heads") or {}
        empirical_delta_tm = empirical_mutation_heads.get("delta_tm") or {}
        empirical_delta_delta_g = empirical_mutation_heads.get("delta_delta_g") or {}
        predicted_deltas = {
            str(item.get("metric_id")): item.get("delta")
            for item in mutation_effect.get("predicted_deltas", [])
        }
        measured_comparisons = list(mutation_effect.get("measured_comparisons", []))
        activity_comparisons = [item for item in measured_comparisons if item.get("category") == "activity"]
        solubility_comparisons = [item for item in measured_comparisons if item.get("category") == "solubility"]
        construct_metric = metrics.get("reference_free_construct_architecture")
        construct = (
            construct_metric.value
            if construct_metric and isinstance(construct_metric.value, dict) else {}
        )
        stability_metric = metrics.get("miniprotein_folding_stability")
        stability = (
            stability_metric.value
            if stability_metric and isinstance(stability_metric.value, dict) else {}
        )
        support_metric = metrics.get("formal_predictive_support")
        predictive_support = (
            support_metric.value
            if support_metric and isinstance(support_metric.value, dict) else {}
        )
        predictive_counts = predictive_support.get("counts") or {}
        scale_metric = metrics.get("sequence_scale_routing")
        scale_route = (
            scale_metric.value
            if scale_metric and isinstance(scale_metric.value, dict) else {}
        )
        domain_architecture_status = (integrated.get("domain_architecture") or {}).get("status")
        if int(mutation_effect.get("deleterious_measurement_count", 0)):
            review_status = "Review measured parent-relative decline"
            review_level = "attention"
        elif functional_perturbed:
            review_status = "Review functional-site changes"
            review_level = "attention"
        elif pfam_crossings:
            review_status = "Review Pfam threshold loss"
            review_level = "attention"
        elif domain_architecture_status == "review":
            review_status = "Review domain architecture"
            review_level = "attention"
        elif high:
            review_status = "Review high-priority findings"
            review_level = "attention"
        elif contact_mutations:
            review_status = "Review structure-contact mutations"
            review_level = "caution"
        elif medium:
            review_status = "Review moderate findings"
            review_level = "caution"
        else:
            review_status = "No high or medium configured findings"
            review_level = "clear"
        mutations = (
            [str(item["label"]) for item in result.comparison.get("mutations", [])]
            if result.comparison and mutation_effect.get("delta_applicable") else []
        )
        details = selection.selection_details.get(identifier, {}) if selection else {}
        rows.append(
            {
                "rank": rank,
                "sequence_id": identifier,
                "sequence_scale_class": scale_route.get("scale_class"),
                "analysis_strategy": scale_route.get("analysis_strategy"),
                "review_status": review_status,
                "review_level": review_level,
                **physicochemical,
                "protein_sol_score": protein_sol_value,
                "trained_prescreen_status": trained.get("status"),
                "trained_prescreen_score": trained.get("prescreen_score_0_to_1"),
                "trained_prescreen_support": trained.get("prescreen_support"),
                "trained_solubility_percent": trained_solubility.get("prediction"),
                "trained_solubility_error_80": trained_solubility.get("validation_absolute_error_80"),
                "trained_thermal_stability_c": trained_thermal.get("prediction"),
                "trained_thermal_error_80": trained_thermal.get("validation_absolute_error_80"),
                "trained_cross_species_thermal_stability_c": trained_cross_species_thermal.get("prediction"),
                "trained_cross_species_thermal_error_80": trained_cross_species_thermal.get("validation_absolute_error_80"),
                "trained_ecoli_solubility_probability": trained_ecoli_solubility.get("prediction"),
                "trained_ecoli_usability_probability": trained_ecoli_usability.get("prediction"),
                "trained_production_rank_score": trained.get("production_rank_score_0_to_1"),
                "trained_small_scale_production_probability": (
                    trained_small_scale_production.get("prediction")
                    if trained_small_scale_production.get("ranking_eligible") else None
                ),
                "trained_large_scale_purification_probability": (
                    trained_large_scale_purification.get("prediction")
                    if trained_large_scale_purification.get("ranking_eligible") else None
                ),
                "netsolp_score": netsolp_value,
                "stability_status": stability.get("status"),
                "stability_score": stability.get("score"),
                "stability_validation_error_80": stability.get("validation_absolute_error_80"),
                "stability_support": stability.get("support"),
                "predictive_support_status": predictive_support.get("status"),
                "predictive_exploitation_heads": int(predictive_counts.get("exploitation_eligible", 0)),
                "predictive_exploration_heads": int(predictive_counts.get("exploration_eligible", 0)),
                "predictive_abstained_heads": int(predictive_counts.get("abstain", 0)),
                "experimental_evidence_status": experimental.get("status", "not_configured"),
                "exact_measurement_count": int(experimental.get("exact_measurement_count", 0)),
                "accession_measurement_count": int(experimental.get("accession_measurement_count", 0)),
                "family_measurement_count": int(experimental.get("family_measurement_count", 0)),
                "exact_soluble_fraction_percent": exact_soluble_fraction,
                "exact_soluble_yield_um": exact_soluble_yield_um,
                "predicted_function": integrated.get("function_name"),
                "function_confidence": integrated.get("confidence"),
                "function_status": integrated.get("status"),
                "binding_hypothesis_count": len(integrated.get("binding_hypotheses", [])),
                "rescue_suggestion_count": len(integrated.get("rescue_suggestions", [])),
                "interpro_match_count": interpro_match_count,
                "domain_architecture_status": domain_architecture_status,
                "construct_architecture_status": construct.get("status"),
                "component_count": int(construct.get("architecture_block_count", 0)),
                "unknown_fraction": construct.get("unknown_fraction"),
                "junction_count": len(construct.get("junctions", [])),
                "mutations": mutations,
                "mutation_effect_status": mutation_effect.get("status"),
                "variant_class": mutation_effect.get("variant_class"),
                "mutation_stability_status": empirical_mutation.get("status"),
                "mutation_stabilizing_score": empirical_mutation.get("stabilizing_score_0_to_1"),
                "mutation_stability_effect": empirical_mutation.get("effect_class"),
                "mutation_fitness_status": mutation_effect.get("cross_assay_mutation_fitness_status"),
                "mutation_fitness_probability": mutation_effect.get("cross_assay_mutation_fitness_probability"),
                "mutation_fitness_rank_score": mutation_effect.get("cross_assay_mutation_fitness_rank_score"),
                "mutation_fitness_activity_score": mutation_endpoint_scores.get("activity"),
                "mutation_fitness_binding_score": mutation_endpoint_scores.get("binding"),
                "mutation_fitness_expression_score": mutation_endpoint_scores.get("expression"),
                "mutation_fitness_stability_score": mutation_endpoint_scores.get("stability"),
                "mutation_fitness_organismal_score": mutation_endpoint_scores.get("organismal_fitness"),
                "mutation_fitness_effect": mutation_effect.get("cross_assay_mutation_fitness_effect"),
                "mutation_delta_tm_c": empirical_delta_tm.get("prediction"),
                "mutation_delta_tm_error_80": empirical_delta_tm.get("validation_absolute_error_80"),
                "mutation_delta_delta_g_kcal_mol": empirical_delta_delta_g.get("prediction"),
                "mutation_delta_delta_g_error_80": empirical_delta_delta_g.get("validation_absolute_error_80"),
                "protein_sol_delta": predicted_deltas.get("protein_sol_sequence_solubility"),
                "netsolp_delta": predicted_deltas.get("netsolp_ecoli_solubility_probability"),
                "stability_delta": predicted_deltas.get("miniprotein_folding_stability"),
                "measured_beneficial_effect_count": int(mutation_effect.get("beneficial_measurement_count", 0)),
                "measured_deleterious_effect_count": int(mutation_effect.get("deleterious_measurement_count", 0)),
                "measured_activity_log2_fold_change": (
                    activity_comparisons[0].get("log2_fold_change") if len(activity_comparisons) == 1 else None
                ),
                "measured_solubility_log2_fold_change": (
                    solubility_comparisons[0].get("log2_fold_change") if len(solubility_comparisons) == 1 else None
                ),
                "functional_sites_total": int(effective_function_summary.get("total", 0)) if effective_function_summary else None,
                "functional_sites_preserved": int(effective_function_summary.get("preserved", 0)) if effective_function_summary else None,
                "functional_sites_perturbed": functional_perturbed if effective_function_summary else None,
                "structure_contact_mutations": contact_mutations,
                "structure_kind": structure_value.get("kind"),
                "structure_mapped_coverage": structure_value.get("mapped_coverage"),
                "structure_mapped_identity": structure_value.get("mapped_identity"),
                "structure_mean_plddt": structure_value.get("mean_plddt"),
                "structure_interface_mutation_count": sum(
                    bool(item.get("interface_contact_count_8a")) for item in structure_mutation_contexts
                ),
                "structure_buried_mutation_count": sum(
                    item.get("exposure_proxy") == "likely_buried" for item in structure_mutation_contexts
                ),
                "structure_ligand_contact_mutation_count": len(contact_mutations),
                "structure_cofactor_contact_mutation_count": sum(
                    any(contact.get("role") == "common_cofactor_or_nucleotide"
                        for contact in item.get("heteroatom_contacts", []))
                    for item in structure_mutation_contexts
                ),
                "structure_ion_contact_mutation_count": sum(
                    any(contact.get("role") == "ion_or_metal"
                        for contact in item.get("heteroatom_contacts", []))
                    for item in structure_mutation_contexts
                ),
                "mutation_interaction_status": mutation_interaction.get("interaction_status"),
                "mutation_contacting_pair_count": mutation_interaction.get("contacting_pair_count"),
                "mutation_buried_contacting_pair_count": mutation_interaction.get("buried_contacting_pair_count"),
                "mutation_min_pair_distance_angstrom": mutation_interaction.get("min_pair_distance_angstrom"),
                "mutation_mean_pair_distance_angstrom": mutation_interaction.get("mean_pair_distance_angstrom"),
                "mutation_contacting_volume_increase_angstrom3": mutation_interaction.get(
                    "contacting_volume_increase_angstrom3"
                ),
                "mutation_contacting_charge_change": mutation_interaction.get("contacting_charge_change"),
                "mutation_additivity_assumption_violated": additivity_violated,
                "structure_fitness_status": structure_fitness.get("status"),
                # Contact geometry is reported as evidence and does not change
                # any score. validation/additivity-0.26 measured the premise for
                # withholding one: the model is +0.0039 more additive than the
                # measured outcomes, an excess whose interval spans zero. The
                # suppression would discard a usable rank to avoid an error the
                # biology does not show.
                "structure_fitness_rank_score": (
                    structure_fitness.get("fitness_rank_score_0_to_1")
                    if structure_fitness.get("ranking_eligible") else None
                ),
                "structure_fitness_probability": (
                    structure_fitness.get("fitness_probability_0_to_1")
                    if structure_fitness.get("ranking_eligible") else None
                ),
                "structure_fitness_activity_score": (
                    (structure_fitness_heads.get("activity") or {}).get("rank_score_0_to_1")
                    if structure_fitness.get("ranking_eligible")
                    and (structure_fitness_heads.get("activity") or {}).get("ranking_eligible") else None
                ),
                "structure_fitness_binding_score": (
                    (structure_fitness_heads.get("binding") or {}).get("rank_score_0_to_1")
                    if structure_fitness.get("ranking_eligible")
                    and (structure_fitness_heads.get("binding") or {}).get("ranking_eligible") else None
                ),
                "structure_fitness_expression_score": (
                    (structure_fitness_heads.get("expression") or {}).get("rank_score_0_to_1")
                    if structure_fitness.get("ranking_eligible")
                    and (structure_fitness_heads.get("expression") or {}).get("ranking_eligible") else None
                ),
                "structure_fitness_stability_score": (
                    (structure_fitness_heads.get("stability") or {}).get("rank_score_0_to_1")
                    if structure_fitness.get("ranking_eligible")
                    and (structure_fitness_heads.get("stability") or {}).get("ranking_eligible") else None
                ),
                "evolution_fitness_status": evolution_fitness.get("status"),
                "evolution_fitness_rank_score": evolution_fitness.get("fitness_rank_score_0_to_1") if evolution_fitness.get("ranking_eligible") else None,
                "evolution_fitness_probability": evolution_fitness.get("fitness_probability_0_to_1") if evolution_fitness.get("ranking_eligible") else None,
                "evolution_fitness_activity_score": (evolution_heads.get("activity") or {}).get("rank_score_0_to_1") if (evolution_heads.get("activity") or {}).get("ranking_eligible") else None,
                "evolution_fitness_binding_score": (evolution_heads.get("binding") or {}).get("rank_score_0_to_1") if (evolution_heads.get("binding") or {}).get("ranking_eligible") else None,
                "evolution_fitness_expression_score": (evolution_heads.get("expression") or {}).get("rank_score_0_to_1") if (evolution_heads.get("expression") or {}).get("ranking_eligible") else None,
                "evolution_fitness_stability_score": (evolution_heads.get("stability") or {}).get("rank_score_0_to_1") if (evolution_heads.get("stability") or {}).get("ranking_eligible") else None,
                "ligand_context_status": ligand_context.get("status"),
                "ligand_identity": ligand_context.get("ligand_identity"),
                "ligand_direct_mutation_count": int(ligand_context.get("direct_contact_mutation_count", 0)),
                "ligand_first_shell_mutation_count": int(ligand_context.get("first_shell_mutation_count", 0)),
                "ligand_second_shell_mutation_count": int(ligand_context.get("second_shell_mutation_count", 0)),
                "ligand_catalytic_mutation_count": int(ligand_context.get("catalytic_mutation_count", 0)),
                "ligand_context_risk_count": int(ligand_context.get("risk_change_count", 0)),
                "signal_peptide_like": signal_detected,
                "high_findings": high,
                "medium_findings": medium,
                "low_findings": low,
                "cluster": details.get("cluster"),
            }
        )
    return rows


def _summary_dashboard(
    results: list[AnalysisResult],
    selection: PanelSelection | None,
    anchor_by_id: dict[str, str],
) -> str:
    rows = build_summary_rows(results, selection)
    no_high = sum(row["high_findings"] == 0 for row in rows)
    function_assessed = [row for row in rows if row["functional_sites_total"] is not None]
    function_intact = sum(row["functional_sites_perturbed"] == 0 for row in function_assessed)
    table_rows: list[str] = []
    for row in rows:
        if row["exact_measurement_count"]:
            production_evidence = f"{row['exact_measurement_count']} exact measurements"
        elif row["accession_measurement_count"]:
            production_evidence = f"{row['accession_measurement_count']} accession-linked records (context only)"
        elif row["family_measurement_count"]:
            production_evidence = f"{row['family_measurement_count']} family measurements (context only)"
        elif row["netsolp_score"] is not None:
            production_evidence = f"NetSolP {row['netsolp_score']:.3f}"
        elif row["trained_production_rank_score"] is not None:
            production_evidence = (
                f"production rank {row['trained_production_rank_score']:.3f} "
                "(three-stage percentile consensus; not probability)"
            )
        elif row["trained_prescreen_score"] is not None:
            production_evidence = (
                f"trained soluble-expression prior {row['trained_prescreen_score']:.3f} percentile "
                f"({row['trained_prescreen_support']} support)"
            )
        elif row["protein_sol_score"] is not None:
            production_evidence = f"Protein-Sol {row['protein_sol_score']:.3f} (supporting)"
        else:
            production_evidence = "not available"
        function_hypothesis = (
            f"{row['predicted_function']} ({row['function_confidence']})"
            if row["predicted_function"] else str(row["function_status"] or "unresolved").replace("_", " ")
        )
        mutations = ", ".join(row["mutations"]) or "none"
        if row["measured_activity_log2_fold_change"] is not None:
            effect = f"activity {2 ** float(row['measured_activity_log2_fold_change']):.2f}x parent (measured)"
        elif row["measured_solubility_log2_fold_change"] is not None:
            effect = f"solubility {2 ** float(row['measured_solubility_log2_fold_change']):.2f}x parent (measured)"
        elif row["netsolp_delta"] is not None:
            effect = f"NetSolP delta {float(row['netsolp_delta']):+.3f}"
        elif row["protein_sol_delta"] is not None:
            effect = f"Protein-Sol delta {float(row['protein_sol_delta']):+.3f}"
        elif row["mutation_fitness_rank_score"] is not None:
            effect = f"mutation-tolerance rank {float(row['mutation_fitness_rank_score']):.3f}"
        else:
            effect = str(row["variant_class"] or "reference-free").replace("_", " ")
        reference_effect = effect + (f"; {mutations}" if mutations != "none" else "")
        architecture = (
            f"{str(row['construct_architecture_status'] or 'unresolved').replace('_', ' ')}; "
            f"{row['component_count']} components; {float(row['unknown_fraction'] or 0):.0%} unresolved"
        )
        if row["functional_sites_total"] is None:
            function = "not supplied"
        elif row["functional_sites_total"] == 0:
            function = "no sites supplied"
        else:
            function = (
                f"{row['functional_sites_preserved']}/{row['functional_sites_total']} preserved; "
                f"{row['functional_sites_perturbed']} changed"
            )
        structure = ", ".join(row["structure_contact_mutations"]) or (
            "none" if row["sequence_id"] in anchor_by_id and any(
                metric.metric_id == "local_structure_context"
                for metric in next(item for item in results if item.record.identifier == row["sequence_id"]).metrics
            ) else "not supplied"
        )
        signal = "yes" if row["signal_peptide_like"] else "no" if row["signal_peptide_like"] is not None else "not calculated"
        table_rows.append(
            "<tr>"
            f"<td>{row['rank']}</td>"
            f"<td><a href='#{html.escape(anchor_by_id[row['sequence_id']])}'><strong>{html.escape(row['sequence_id'])}</strong></a></td>"
            f"<td><span class='review-pill {row['review_level']}'>{html.escape(row['review_status'])}</span></td>"
            f"<td><strong>{html.escape(production_evidence)}</strong></td>"
            f"<td>{html.escape(function_hypothesis)}</td>"
            f"<td>{html.escape(reference_effect)}</td>"
            f"<td>{html.escape(architecture)}</td>"
            f"<td>{html.escape(function)}</td>"
            f"<td>{html.escape(structure)}</td>"
            f"<td>{signal}</td>"
            f"<td>{row['high_findings']} / {row['medium_findings']} / {row['low_findings']}</td>"
            "</tr>"
        )
    function_card = (
        f"<strong>{function_intact}/{len(function_assessed)}</strong><span>selected candidates with no curated site changes</span>"
        if function_assessed else "<strong>Not supplied</strong><span>curated functional sites</span>"
    )
    return (
        "<section class='decision-summary'><div class='eyebrow'>Start here</div>"
        "<h2>Selected candidate comparison</h2>"
        "<p class='summary-intro'>This table places the main review questions side by side. "
        "It does not collapse unlike evidence into a single developability score.</p>"
        "<div class='summary-cards'>"
        f"<div><strong>{len(rows)}</strong><span>selected candidates</span></div>"
        f"<div><strong>{no_high}/{len(rows)}</strong><span>without high findings</span></div>"
        f"<div>{function_card}</div></div>"
        "<div class='table-scroll'><table class='summary-table'><thead><tr>"
        "<th>Rank</th><th>Candidate</th><th>Review status</th><th>Production evidence</th><th>Function hypothesis</th>"
        "<th>Parent/effect</th><th>Architecture</th><th>Curated sites</th><th>Structure contacts</th>"
        "<th>Signal-like</th><th>Findings H/M/L</th>"
        f"</tr></thead><tbody>{''.join(table_rows)}</tbody></table></div>"
        "<p class='method-note'>Review status is a routing label based on the evidence shown; it is not a probability of success. "
        "Open any candidate below for the complete metrics, findings, annotations and method limitations.</p></section>"
    )


def render_html(
    results: list[AnalysisResult],
    selection: PanelSelection | None,
    manifest: dict[str, Any],
) -> str:
    selected = set(selection.selected_ids if selection else [])
    anchor_by_id = {
        result.record.identifier: f"candidate-{index}"
        for index, result in enumerate(results, start=1)
    }
    if selection:
        result_by_id = {result.record.identifier: result for result in results}
        ordered_results = [result_by_id[identifier] for identifier in selection.selected_ids]
        ordered_results.extend(result for result in results if result.record.identifier not in selected)
    else:
        ordered_results = list(results)
    sections: list[str] = []
    for result in ordered_results:
        metrics_rows = "".join(
            "<tr>"
            f"<td>{html.escape(metric.label)}</td>"
            f"<td>{html.escape(_metric_display(metric.value))}</td>"
            f"<td>{html.escape(metric.unit or '')}</td>"
            f"<td>{html.escape(metric.applicability)}</td>"
            "</tr>"
            for metric in result.metrics
            if metric.metric_id not in {
                "amino_acid_composition",
                "protease_susceptibility_map",
                "signal_peptide_heuristic",
                "protein_sol_sequence_solubility",
                "functional_reference_mapping",
                "local_structure_context",
                "pfam_domain_analysis",
                "sequence_function_hypotheses",
                "integrated_function_evidence",
                "domain_architecture_integrity",
                "experimental_evidence_context",
            }
        )
        findings_rows = "".join(
            "<tr>"
            f"<td><span class='severity {html.escape(finding.severity)}'>{html.escape(finding.severity)}</span></td>"
            f"<td>{html.escape(finding.title)}</td>"
            f"<td>{html.escape(str(finding.start or ''))}</td>"
            f"<td>{html.escape(finding.matched_sequence or '')}</td>"
            f"<td>{html.escape(finding.description)}</td>"
            "</tr>"
            for finding in result.findings
        ) or "<tr><td colspan='5'>No configured sequence-level findings.</td></tr>"
        annotation_rows = "".join(
            "<tr>"
            f"<td>{html.escape(annotation.category)}</td>"
            f"<td>{html.escape(annotation.label)}</td>"
            f"<td>{annotation.start}-{annotation.end}</td>"
            f"<td>{html.escape(annotation.matched_sequence)}</td>"
            f"<td>{html.escape(annotation.confidence)}</td>"
            f"<td>{html.escape(annotation.description)}</td>"
            "</tr>"
            for annotation in result.annotations
        ) or "<tr><td colspan='6'>No configured construct or functional annotations.</td></tr>"
        comparison = ""
        if result.comparison:
            effect_metric = result.metric_map().get("parent_relative_mutation_effect")
            effect_value = effect_metric.value if effect_metric and isinstance(effect_metric.value, dict) else {}
            mutations = (
                ", ".join(item["label"] for item in result.comparison["mutations"]) or "none"
                if effect_value.get("delta_applicable") else "withheld: not a compact parent-relative variant"
            )
            comparison = (
                "<p><strong>Reference comparison:</strong> "
                f"{float(result.comparison['sequence_identity']):.3f} identity; "
                f"class: {html.escape(str(effect_value.get('variant_class') or 'unresolved').replace('_', ' '))}; "
                f"mutations: {html.escape(mutations)}</p>"
            )
        status = "Selected" if result.record.identifier in selected else "Not selected"
        sections.append(
            f"<details class='candidate-detail' id='{html.escape(anchor_by_id[result.record.identifier])}'>"
            f"<summary><span>{html.escape(result.record.identifier)}</span>"
            f"<span class='status'>{status}</span></summary><section class='candidate-section'>"
            f"<h2>{html.escape(result.record.identifier)}</h2>"
            f"<p class='sequence'>{html.escape(result.record.sequence)}</p>{comparison}"
            f"{_protein_sol_summary(result)}"
            f"{_experimental_evidence_summary(result)}"
            f"{_integrated_function_summary(result)}"
            "<h3>Metrics</h3><table><thead><tr><th>Metric</th><th>Value</th><th>Unit</th><th>Applicability</th></tr></thead>"
            f"<tbody>{metrics_rows}</tbody></table>"
            f"{_signal_summary(result)}"
            f"{_protease_table(result)}"
            f"{_pfam_summary(result)}"
            f"{_functional_summary(result)}"
            f"{_structure_summary(result)}"
            "<h3>Findings</h3><table><thead><tr><th>Severity</th><th>Finding</th><th>Position</th><th>Sequence</th><th>Interpretation</th></tr></thead>"
            f"<tbody>{findings_rows}</tbody></table>"
            "<h3>Construct and functional annotations</h3><table><thead><tr><th>Category</th><th>Annotation</th><th>Positions</th><th>Sequence</th><th>Confidence</th><th>Interpretation</th></tr></thead>"
            f"<tbody>{annotation_rows}</tbody></table></section></details>"
        )

    panel_html = _summary_dashboard(results, selection, anchor_by_id)
    citation_items = "".join(
        f"<li><strong>{html.escape(key)}</strong>: {html.escape(str(item['title']))} "
        f"<span class='citation-id'>{html.escape(str(item['url']))}</span></li>"
        for key, item in manifest.get("citations", {}).items()
    )
    citations_html = (
        f"<section><h2>Methods and citations</h2><ul>{citation_items}</ul></section>"
        if citation_items
        else ""
    )
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Protein Audit Report</title>
<style>
body {{ font-family: system-ui, sans-serif; margin: 2rem auto; max-width: 1200px; padding: 0 1rem; color: #17212b; }}
h1, h2, h3 {{ color: #123b36; }} section {{ margin: 2rem 0; padding-top: 1rem; border-top: 1px solid #ccd8d4; }}
table {{ width: 100%; border-collapse: collapse; font-size: .9rem; }} th, td {{ text-align: left; vertical-align: top; padding: .5rem; border: 1px solid #d7dfdc; }}
th {{ background: #eef5f2; }} .sequence {{ font-family: ui-monospace, monospace; overflow-wrap: anywhere; background: #f5f7f6; padding: .75rem; }}
.table-scroll {{ overflow-x: auto; }} .method-note {{ color: #526862; font-size: .9rem; }}
.eyebrow {{ color:#0f5c52; font-size:.75rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; }}
.decision-summary {{ border:1px solid #ccd8d4; border-radius:16px; padding:1.25rem; background:#fbfdfc; }}
.summary-intro {{ max-width:760px; color:#526862; }}
.summary-cards {{ display:grid; grid-template-columns:repeat(3,1fr); gap:.75rem; margin:1rem 0; }}
.summary-cards div {{ padding:1rem; background:#eef5f2; border-radius:10px; }}
.summary-cards strong,.summary-cards span {{ display:block; }} .summary-cards strong {{ color:#0f5c52; font-size:1.6rem; }}
.summary-table {{ min-width:1050px; }} .summary-table td {{ line-height:1.35; }}
.review-pill {{ display:inline-block; padding:.25rem .5rem; border-radius:999px; font-size:.78rem; font-weight:700; }}
.review-pill.clear {{ background:#d9eee5; color:#15543f; }} .review-pill.caution {{ background:#fff0c7; color:#725000; }}
.review-pill.attention {{ background:#f8d6d3; color:#7b2925; }}
.evidence-heading {{ margin-top:2.8rem; }}
.candidate-detail {{ margin:1rem 0; border:1px solid #ccd8d4; border-radius:12px; background:white; }}
.candidate-detail > summary {{ display:flex; justify-content:space-between; gap:1rem; cursor:pointer; padding:1rem 1.1rem; color:#123b36; font-weight:750; }}
.candidate-detail[open] > summary {{ border-bottom:1px solid #ccd8d4; }} .candidate-section {{ margin:0; padding:1.1rem; border:0; }}
.score-card {{ display:grid; grid-template-columns:180px 1fr; gap:1rem; align-items:center; padding:1rem; background:#eef5f2; border-left:4px solid #0f5c52; }}
.score-card strong,.score-card .score {{ display:block; }} .score-card .score {{ font:700 2rem Georgia,serif; color:#0f5c52; }}
.citation-id {{ font-family: ui-monospace, monospace; color: #526862; }}
.status {{ font-size: .7em; color: #526862; }} .severity {{ padding: .15rem .4rem; border-radius: .3rem; text-transform: uppercase; font-size: .75rem; }}
.high {{ background: #f8c5c5; }} .medium {{ background: #ffe2a8; }} .low {{ background: #fff3c4; }} .info {{ background: #dceeff; }}
.warning {{ border-left: 4px solid #b27600; padding: .75rem 1rem; background: #fff8e8; }}
@media (max-width:700px) {{ .summary-cards {{ grid-template-columns:1fr; }} }}
</style>
</head>
<body>
<h1>Protein Audit Report</h1>
<p class="warning"><strong>Interpretation:</strong> sequence findings and theoretical properties are review aids, not experimental measurements or evidence that a construct will fail.</p>
<p>Package version {html.escape(str(manifest['package_version']))}; input SHA-256 <code>{html.escape(str(manifest['input_sha256']))}</code>. No network services were used.</p>
{panel_html}
<div class="evidence-heading"><div class="eyebrow">Complete evidence</div><h2>Candidate details</h2><p class="method-note">Selected candidates are listed first. Expand a candidate to inspect every calculated metric, finding, annotation and limitation.</p></div>
{''.join(sections)}
{citations_html}
</body>
</html>
"""


def write_bundle(
    output_dir: str | Path,
    results: list[AnalysisResult],
    *,
    audit_config: AuditConfig,
    panel_config: PanelConfig | None = None,
    selection: PanelSelection | None = None,
) -> dict[str, Path]:
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)
    contents = build_bundle_contents(
        results,
        audit_config=audit_config,
        panel_config=panel_config,
        selection=selection,
    )
    filenames = {
        "summary": "summary.csv",
        "results": "results.json",
        "metrics": "metrics.csv",
        "findings": "findings.csv",
        "annotations": "annotations.csv",
        "selection": "selection.json",
        "manifest": "manifest.json",
        "report": "report.html",
    }
    paths = {key: destination / filename for key, filename in filenames.items()}
    for key, path in paths.items():
        path.write_text(contents[key], encoding="utf-8", newline="")
    return paths


def build_bundle_contents(
    results: list[AnalysisResult],
    *,
    audit_config: AuditConfig,
    panel_config: PanelConfig | None = None,
    selection: PanelSelection | None = None,
) -> dict[str, str]:
    """Build every audit artifact in memory for CLI or browser delivery."""
    manifest = build_manifest(results, audit_config, panel_config)
    summary_handle = io.StringIO(newline="")
    with summary_handle as handle:
        fieldnames = [
            "rank", "sequence_id", "review_status", "experimental_evidence_status",
            "exact_measurement_count", "accession_measurement_count", "family_measurement_count",
            "exact_soluble_fraction_percent", "exact_soluble_yield_um",
            "netsolp_score", "protein_sol_score", "trained_prescreen_score", "trained_production_rank_score",
            "trained_small_scale_production_probability", "trained_large_scale_purification_probability",
            "mutations",
            "predicted_function", "function_confidence", "function_status", "binding_hypothesis_count",
            "rescue_suggestion_count", "domain_architecture_status",
            "construct_architecture_status", "component_count", "unknown_fraction", "junction_count",
            "mutation_effect_status", "variant_class", "protein_sol_delta", "netsolp_delta",
            "mutation_fitness_status", "mutation_fitness_probability", "mutation_fitness_rank_score",
            "mutation_fitness_activity_score", "mutation_fitness_binding_score",
            "mutation_fitness_expression_score", "mutation_fitness_stability_score",
            "mutation_fitness_organismal_score", "mutation_fitness_effect",
            "measured_beneficial_effect_count", "measured_deleterious_effect_count",
            "measured_activity_log2_fold_change", "measured_solubility_log2_fold_change",
            "functional_sites_total", "functional_sites_preserved", "functional_sites_perturbed",
            "structure_contact_mutations", "structure_kind", "structure_mapped_coverage",
            "structure_mapped_identity", "structure_mean_plddt",
            "structure_interface_mutation_count", "structure_buried_mutation_count",
            "structure_ligand_contact_mutation_count", "structure_cofactor_contact_mutation_count",
            "structure_ion_contact_mutation_count", "structure_fitness_status",
            "structure_fitness_rank_score", "structure_fitness_probability",
            "structure_fitness_activity_score", "structure_fitness_binding_score",
            "structure_fitness_expression_score", "structure_fitness_stability_score",
            "mutation_interaction_status", "mutation_contacting_pair_count",
            "mutation_min_pair_distance_angstrom", "mutation_additivity_assumption_violated",
            "signal_peptide_like", "high_findings",
            "medium_findings", "low_findings", "cluster",
        ]
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in build_summary_rows(results, selection):
            output_row = {key: row.get(key) for key in fieldnames}
            output_row["mutations"] = ",".join(row["mutations"])
            output_row["structure_contact_mutations"] = ",".join(row["structure_contact_mutations"])
            writer.writerow(output_row)
        summary_csv = handle.getvalue()
    metrics_handle = io.StringIO(newline="")
    with metrics_handle as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence_id", "metric_id", "label", "value", "unit", "method", "applicability", "evidence_level", "notes"])
        for result in results:
            for metric in result.metrics:
                writer.writerow(
                    [
                        result.record.identifier,
                        metric.metric_id,
                        metric.label,
                        json.dumps(metric.value, sort_keys=True) if isinstance(metric.value, dict) else metric.value,
                        metric.unit,
                        metric.method,
                        metric.applicability,
                        metric.evidence_level,
                        metric.notes,
                    ]
                )
        metrics_csv = handle.getvalue()
    findings_handle = io.StringIO(newline="")
    with findings_handle as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence_id", "rule_id", "category", "severity", "title", "start", "end", "matched_sequence", "description", "evidence_level"])
        for result in results:
            for finding in result.findings:
                writer.writerow(
                    [
                        result.record.identifier,
                        finding.rule_id,
                        finding.category,
                        finding.severity,
                        finding.title,
                        finding.start,
                        finding.end,
                        finding.matched_sequence,
                        finding.description,
                        finding.evidence_level,
                    ]
                )
        findings_csv = handle.getvalue()
    annotations_handle = io.StringIO(newline="")
    with annotations_handle as handle:
        writer = csv.writer(handle)
        writer.writerow(["sequence_id", "annotation_id", "category", "label", "start", "end", "matched_sequence", "confidence", "description", "evidence_level", "details"])
        for result in results:
            for annotation in result.annotations:
                writer.writerow(
                    [
                        result.record.identifier,
                        annotation.annotation_id,
                        annotation.category,
                        annotation.label,
                        annotation.start,
                        annotation.end,
                        annotation.matched_sequence,
                        annotation.confidence,
                        annotation.description,
                        annotation.evidence_level,
                        json.dumps(annotation.details, sort_keys=True),
                    ]
                )
        annotations_csv = handle.getvalue()
    return {
        "summary": summary_csv,
        "results": json.dumps(
            [result.to_dict() for result in results],
            indent=2,
            sort_keys=True,
            default=_json_default,
        ),
        "metrics": metrics_csv,
        "findings": findings_csv,
        "annotations": annotations_csv,
        "selection": json.dumps(
            selection.to_dict() if selection else None,
            indent=2,
            sort_keys=True,
        ),
        "manifest": json.dumps(manifest, indent=2, sort_keys=True),
        "report": render_html(results, selection, manifest),
    }
