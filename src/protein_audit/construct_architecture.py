"""Reference-free component, junction and unresolved-region interpretation."""

from __future__ import annotations

from typing import Any

from .models import Annotation, Finding, MetricResult, SequenceRecord
from .sequence import align_reference_to_region
from .stability import predict_miniprotein_stability


def _overlap(left: dict[str, Any], right: dict[str, Any]) -> int:
    return max(0, min(int(left["end"]), int(right["end"])) - max(int(left["start"]), int(right["start"])) + 1)


def _component_candidates(metrics: list[MetricResult]) -> list[dict[str, Any]]:
    by_id = {metric.metric_id: metric for metric in metrics}
    output: list[dict[str, Any]] = []
    function = by_id.get("sequence_function_hypotheses")
    if function and isinstance(function.value, dict):
        for item in function.value.get("component_hypotheses", []):
            output.append({
                "start": int(item["query_start"]), "end": int(item["query_end"]),
                "label": item.get("function_name") or item.get("entry_id"),
                "accession": item.get("uniprot_accession") or item.get("entry_id"),
                "source": "targeted_function_pack", "confidence": item.get("confidence"),
                "relationship_tier": item.get("relationship_tier"),
            })
    reference = by_id.get("functional_reference_mapping")
    if reference and isinstance(reference.value, dict):
        reference_function = reference.value.get("function") or {}
        for item in reference.value.get("domains", []):
            output.append({
                "start": int(item["start"]), "end": int(item["end"]),
                "label": item.get("name") or reference_function.get("name") or "Reference domain",
                "accession": item.get("accession") or reference.value.get("uniprot_accession"),
                "source": "curated_reference", "confidence": "reference-dependent",
                "mapped_fraction": item.get("mapped_fraction"),
            })
    pfam = by_id.get("pfam_domain_analysis")
    if pfam and isinstance(pfam.value, dict):
        for item in pfam.value.get("accepted_hits", []):
            output.append({
                "start": int(item["alignment_from"]), "end": int(item["alignment_to"]),
                "label": item.get("name") or item.get("accession"),
                "accession": item.get("accession"), "source": "Pfam",
                "confidence": "high",
            })
    interpro = by_id.get("interpro_domain_analysis")
    if interpro and isinstance(interpro.value, dict):
        for item in interpro.value.get("accepted_hits", []):
            output.append({
                "start": int(item["start"]), "end": int(item["end"]),
                "label": item.get("interpro_description") or item.get("signature_description") or item.get("signature_accession"),
                "accession": item.get("interpro_accession") or item.get("signature_accession"),
                "source": f"InterProScan:{item.get('analysis')}", "confidence": "medium",
            })
    deduplicated: dict[tuple[int, int, str, str], dict[str, Any]] = {}
    for item in output:
        key = (int(item["start"]), int(item["end"]), str(item.get("source")), str(item.get("accession")))
        deduplicated[key] = item
    return sorted(deduplicated.values(), key=lambda item: (item["start"], item["end"], str(item["source"])))


def _blocks(components: list[dict[str, Any]]) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = []
    for component in components:
        component_length = int(component["end"]) - int(component["start"]) + 1
        matching = next((
            block for block in blocks
            if _overlap(block, component) / max(min(
                int(block["end"]) - int(block["start"]) + 1, component_length
            ), 1) >= 0.60
        ), None)
        if matching is None:
            blocks.append({
                "start": int(component["start"]), "end": int(component["end"]),
                "labels": [str(component.get("label") or "component")],
                "sources": [str(component.get("source") or "unknown")],
                "accessions": [str(component.get("accession") or "")],
            })
        else:
            matching["start"] = min(int(matching["start"]), int(component["start"]))
            matching["end"] = max(int(matching["end"]), int(component["end"]))
            for key, value in (
                ("labels", str(component.get("label") or "component")),
                ("sources", str(component.get("source") or "unknown")),
                ("accessions", str(component.get("accession") or "")),
            ):
                if value and value not in matching[key]:
                    matching[key].append(value)
    return sorted(blocks, key=lambda item: (item["start"], item["end"]))


def _union_ranges(items: list[dict[str, Any]]) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for item in sorted(items, key=lambda value: (value["start"], value["end"])):
        start, end = int(item["start"]), int(item["end"])
        if not ranges or start > ranges[-1][1] + 1:
            ranges.append((start, end))
        else:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], end))
    return ranges


def _unknown_ranges(length: int, covered: list[tuple[int, int]]) -> list[dict[str, int]]:
    output: list[dict[str, int]] = []
    cursor = 1
    for start, end in covered:
        if cursor < start:
            output.append({"start": cursor, "end": start - 1, "length": start - cursor})
        cursor = max(cursor, end + 1)
    if cursor <= length:
        output.append({"start": cursor, "end": length, "length": length - cursor + 1})
    return output


def _junctions(
    sequence: str, covered: list[tuple[int, int]], construct_annotations: list[Annotation]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for left, right in zip(covered, covered[1:]):
        gap_start, gap_end = left[1] + 1, right[0] - 1
        window_start, window_end = max(1, left[1] - 9), min(len(sequence), right[0] + 9)
        window = sequence[window_start - 1:window_end]
        gap_annotations = [
            item for item in construct_annotations
            if item.end >= gap_start and item.start <= gap_end
        ] if gap_start <= gap_end else []
        flexible = sum(residue in "GSPAQ" for residue in window) / max(len(window), 1)
        hydrophobic = sum(residue in "AVILMFWY" for residue in window) / max(len(window), 1)
        output.append({
            "left_component_end": left[1], "right_component_start": right[0],
            "gap_start": gap_start if gap_start <= gap_end else None,
            "gap_end": gap_end if gap_start <= gap_end else None,
            "gap_length": max(0, gap_end - gap_start + 1),
            "window_start": window_start, "window_end": window_end,
            "flexible_residue_fraction": round(flexible, 4),
            "hydrophobic_residue_fraction": round(hydrophobic, 4),
            "recognized_construct_elements": sorted({item.label for item in gap_annotations}),
            "interpretation": (
                "recognized_linker_or_construct_element" if gap_annotations
                else "compositionally_flexible" if flexible >= 0.50 and hydrophobic <= 0.35
                else "unresolved_junction"
            ),
        })
    return output


def construct_architecture_evidence(
    record: SequenceRecord, metrics: list[MetricResult], annotations: list[Annotation],
    reference: SequenceRecord | None = None,
    stability_model_path: str | None = None,
) -> tuple[list[MetricResult], list[Annotation], list[Finding]]:
    """Build an architecture without assuming that boundaries or parents are known."""
    components = _component_candidates(metrics)
    if reference is not None:
        relationship = align_reference_to_region(reference.sequence, record.sequence)
        if (
            float(relationship["reference_coverage"]) >= 0.50
            and float(relationship["aligned_identity"]) >= 0.25
            and relationship["query_start"] is not None
            and relationship["query_end"] is not None
        ):
            components.append({
                "start": int(relationship["query_start"]),
                "end": int(relationship["query_end"]),
                "label": f"Parent-related region: {reference.identifier}",
                "accession": reference.identifier, "source": "explicit_parent_alignment",
                "confidence": "reference-dependent",
                "aligned_identity": relationship["aligned_identity"],
                "reference_coverage": relationship["reference_coverage"],
            })
            components.sort(key=lambda item: (item["start"], item["end"], str(item["source"])))
    blocks = _blocks(components)
    for block in blocks:
        subsequence = record.sequence[int(block["start"]) - 1:int(block["end"])]
        block["stability_assessment"] = predict_miniprotein_stability(
            subsequence, model_path=stability_model_path
        )
    covered = _union_ranges(blocks)
    unknown = _unknown_ranges(len(record.sequence), covered)
    construct_annotations = [
        item for item in annotations
        if item.category in {"linker", "affinity tag", "epitope tag", "engineered protease site"}
    ]
    junctions = _junctions(record.sequence, covered, construct_annotations)
    covered_residues = sum(end - start + 1 for start, end in covered)
    if not blocks:
        status = "reference_free_unresolved"
    elif len(covered) > 1:
        status = "multi_component"
    elif covered_residues < len(record.sequence):
        status = "partially_resolved"
    else:
        status = "single_component"
    extra_annotations = [
        Annotation(
            annotation_id="architecture.unresolved_region",
            category="reference-free region",
            label="Unresolved/de novo-compatible region",
            description=(
                "No configured component evidence covers this interval. It is retained as unresolved and is not treated as a deletion, mutation or failed domain."
            ),
            start=item["start"], end=item["end"],
            matched_sequence=record.sequence[item["start"] - 1:item["end"]],
            confidence="unresolved", evidence_level="absence of configured component evidence",
            details={"interpretation": "unknown_or_de_novo", **item},
        )
        for item in unknown
    ]
    metric = MetricResult(
        metric_id="reference_free_construct_architecture",
        label="Reference-free construct architecture",
        value={
            "status": status, "component_evidence_count": len(components),
            "architecture_block_count": len(blocks), "components": components,
            "architecture_blocks": blocks, "covered_ranges": [
                {"start": start, "end": end} for start, end in covered
            ],
            "unknown_regions": unknown,
            "unknown_fraction": round(1.0 - covered_residues / max(len(record.sequence), 1), 6),
            "junctions": junctions,
            "construct_elements": [
                {"label": item.label, "start": item.start, "end": item.end}
                for item in construct_annotations
            ],
        },
        unit=None,
        method="boundary-free integration of explicit parent, Function Pack, Pfam and InterProScan intervals plus construct-element junction review",
        applicability="fusion, chimera and de novo triage; unresolved sequence is not evidence of absent structure or function",
        evidence_level="mixed local component evidence",
        citation_keys=tuple(sorted({key for metric in metrics for key in metric.citation_keys})),
        notes="Component boundaries are evidence-derived approximations. Novel interfaces, epistasis and activity require experimental testing.",
    )
    return [metric], extra_annotations, []
