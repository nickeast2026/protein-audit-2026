"""Compare curated domain architecture hypotheses with local Pfam calls."""

from __future__ import annotations

from collections import Counter
from typing import Any

from .models import Finding, MetricResult


def domain_architecture_evidence(
    metrics: list[MetricResult],
) -> tuple[list[MetricResult], list[Finding]]:
    by_id = {metric.metric_id: metric for metric in metrics}
    function_metric = by_id.get("sequence_function_hypotheses")
    if not function_metric or not isinstance(function_metric.value, dict):
        return [], []
    best = function_metric.value.get("best_hypothesis")
    if not best:
        return [], []
    components = list(function_metric.value.get("component_hypotheses", [])) or [best]
    components.sort(key=lambda item: (int(item.get("query_start") or 1), int(item.get("query_end") or 1)))
    expected_items = [
        item
        for component in components
        for item in component.get("domains", [])
        if item.get("accession")
    ]
    expected = [str(item["accession"]).split(".", 1)[0] for item in expected_items]
    truncations = [
        {
            "accession": item.get("accession"),
            "name": item.get("name"),
            "mapped_fraction": item.get("mapped_fraction"),
            "query_start": item.get("query_start"),
            "query_end": item.get("query_end"),
        }
        for item in expected_items
        if float(item.get("mapped_fraction", 0.0)) < 0.90
    ]
    pfam_metric = by_id.get("pfam_domain_analysis")
    interpro_metric = by_id.get("interpro_domain_analysis")
    if pfam_metric and isinstance(pfam_metric.value, dict):
        accepted = sorted(
            pfam_metric.value.get("accepted_hits", []),
            key=lambda item: (item["alignment_from"], item["alignment_to"], item["accession"]),
        )
        observed = [str(item["accession"]).split(".", 1)[0] for item in accepted]
        expected_counts, observed_counts = Counter(expected), Counter(observed)
        missing = sorted((expected_counts - observed_counts).elements())
        unexpected = sorted((observed_counts - expected_counts).elements())
        order_consistent = [item for item in observed if item in expected_counts] == [
            item for item in expected if item in observed_counts
        ]
        status = "consistent" if not missing and not unexpected and order_consistent and not truncations else "review"
        method = "curated architecture compared with local Pfam gathering-threshold calls"
    elif interpro_metric and isinstance(interpro_metric.value, dict) and interpro_metric.value.get("pfam_hits"):
        accepted = sorted(
            (
                {
                    "accession": item["signature_accession"],
                    "alignment_from": item["start"],
                    "alignment_to": item["end"],
                }
                for item in interpro_metric.value.get("pfam_hits", [])
            ),
            key=lambda item: (item["alignment_from"], item["alignment_to"], item["accession"]),
        )
        observed = [str(item["accession"]).split(".", 1)[0] for item in accepted]
        expected_counts, observed_counts = Counter(expected), Counter(observed)
        missing = sorted((expected_counts - observed_counts).elements())
        unexpected = sorted((observed_counts - expected_counts).elements())
        order_consistent = [item for item in observed if item in expected_counts] == [
            item for item in expected if item in observed_counts
        ]
        status = "consistent" if not missing and not unexpected and order_consistent and not truncations else "review"
        method = "curated architecture compared with imported InterProScan Pfam signatures"
    else:
        observed = []
        missing = []
        unexpected = []
        order_consistent = None
        status = "transferred_only_unverified"
        method = "curated architecture transferred by sequence alignment; Pfam not configured"
    value: dict[str, Any] = {
        "status": status,
        "source_entry_id": best.get("entry_id"),
        "source_entry_ids_in_order": [item.get("entry_id") for item in components],
        "expected_accessions_in_order": expected,
        "observed_pfam_accessions_in_order": observed,
        "missing_expected_domains": missing,
        "unexpected_domains": unexpected,
        "order_consistent": order_consistent,
        "partially_mapped_transferred_domains": truncations,
    }
    findings: list[Finding] = []
    if status == "review":
        concerns = []
        if missing:
            concerns.append("missing " + ", ".join(missing))
        if unexpected:
            concerns.append("additional/duplicated " + ", ".join(unexpected))
        if order_consistent is False:
            concerns.append("domain order differs")
        if truncations:
            concerns.append("partially mapped " + ", ".join(str(item["accession"]) for item in truncations))
        findings.append(Finding(
            rule_id="function.domain_architecture_review",
            category="functional_integrity",
            severity="medium",
            title="Domain architecture differs from the curated hypothesis",
            description=(
                "; ".join(concerns)
                + ". This may reflect truncation, duplication, rearrangement or an incorrect function relationship; review the alignments."
            ),
            evidence_level="curated relationship plus Pfam profile-HMM comparison",
            citation_keys=("pfam_current", "pfam_manual"),
        ))
    metric = MetricResult(
        metric_id="domain_architecture_integrity",
        label="Domain architecture integrity",
        value=value,
        unit=None,
        method=method,
        applicability="domain-level consistency; does not establish exact biochemical function",
        evidence_level=(
            "Pfam plus curated sequence relationship"
            if pfam_metric
            else "InterProScan Pfam plus curated sequence relationship"
            if interpro_metric and isinstance(interpro_metric.value, dict) and interpro_metric.value.get("pfam_hits")
            else "curated sequence relationship"
        ),
        citation_keys=(
            ("pfam_current", "pfam_manual")
            if pfam_metric
            else ("interpro2021", "pfam_current")
            if interpro_metric and isinstance(interpro_metric.value, dict) and interpro_metric.value.get("pfam_hits")
            else ()
        ),
    )
    return [metric], findings
