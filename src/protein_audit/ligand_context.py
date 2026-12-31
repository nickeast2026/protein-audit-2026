"""Objective-specific ligand/catalytic-site checks for supplied design context."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import Finding, MetricResult, SequenceRecord
from .mutation_fitness import mutation_label_from_sequences, parse_proteingym_mutations


SCHEMA = "protein-audit-ligand-context/1.0"
_POLAR = frozenset("STNQCY")
_POSITIVE = frozenset("KRH")
_NEGATIVE = frozenset("DE")
_VOLUME = {
    "A": 88.6, "C": 108.5, "D": 111.1, "E": 138.4, "F": 189.9,
    "G": 60.1, "H": 153.2, "I": 166.7, "K": 168.6, "L": 166.7,
    "M": 162.9, "N": 114.1, "P": 112.7, "Q": 143.8, "R": 173.4,
    "S": 89.0, "T": 116.1, "V": 140.0, "W": 227.8, "Y": 193.6,
}


def _load(path: str | None, data: str | None) -> dict[str, Any] | None:
    if not path and not data:
        return None
    payload = json.loads(data if data is not None else Path(str(path)).read_text(encoding="utf-8-sig"))
    if payload.get("schema_version") != SCHEMA:
        raise ValueError(f"ligand context schema must be {SCHEMA}")
    return payload


def _positions(payload: dict[str, Any], key: str) -> set[int]:
    result: set[int] = set()
    for item in payload.get(key, []):
        value = item.get("position") if isinstance(item, dict) else item
        try:
            position = int(value)
        except (TypeError, ValueError):
            continue
        if position > 0:
            result.add(position)
    return result


def ligand_context_evidence(
    record: SequenceRecord,
    reference: SequenceRecord | None,
    structure_context: dict[str, Any] | None,
    *,
    context_path: str | None,
    context_data: str | None,
) -> tuple[list[MetricResult], list[Finding]]:
    if not context_path and not context_data:
        return [], []
    try:
        payload = _load(context_path, context_data)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [MetricResult(
            metric_id="declared_ligand_context",
            label="Declared ligand-context preservation",
            value={"status": "unavailable", "reason": str(exc), "ranking_eligible": False},
            unit=None,
            method="validated local ligand-context manifest",
            applicability="campaigns with a declared ligand/catalytic context",
            evidence_level="input validation status",
        )], []
    if reference is None:
        return [MetricResult(
            metric_id="declared_ligand_context",
            label="Declared ligand-context preservation",
            value={
                "status": "reference_required", "ranking_eligible": False,
                "ligand_identity": payload.get("ligand_identity"),
                "claim_limit": "declared sites cannot be mapped without a parent/reference",
            },
            unit=None,
            method="parent-relative declared contact-shell checks",
            applicability="equal-length variants with a declared parent",
            evidence_level="objective-specific supplied context",
        )], []
    label = mutation_label_from_sequences(reference.sequence, record.sequence)
    mutations = parse_proteingym_mutations(label or "")
    if label is None:
        status = "out_of_domain"
        reasons = ["indels/fusions require an explicit alignment-aware ligand map"]
        mutations = []
    else:
        status = "assessed"
        reasons = []
    declared = {
        "direct_contact": _positions(payload, "contact_residues"),
        "first_shell": _positions(payload, "first_shell_residues"),
        "second_shell": _positions(payload, "second_shell_residues"),
        "catalytic": _positions(payload, "catalytic_residues"),
        "immutable": _positions(payload, "immutable_residues"),
    }
    structure_contacts = {
        int(item["reference_position"])
        for item in (structure_context or {}).get("mutation_contexts", [])
        if item.get("heteroatom_contacts")
    }
    changes: list[dict[str, Any]] = []
    for position, left, right in mutations:
        shells = [name for name, positions in declared.items() if position in positions]
        charge_change = (
            int(right in _POSITIVE) - int(right in _NEGATIVE)
            - int(left in _POSITIVE) + int(left in _NEGATIVE)
        )
        changes.append({
            "mutation": f"{left}{position}{right}",
            "position": position,
            "declared_roles": shells,
            "structure_heteroatom_contact": position in structure_contacts,
            "polarity_changed": (left in _POLAR) != (right in _POLAR),
            "charge_change": charge_change,
            "volume_change_angstrom3_proxy": round(_VOLUME[right] - _VOLUME[left], 3),
            "steric_crowding_hypothesis": _VOLUME[right] - _VOLUME[left] >= 50.0,
        })
    risk_changes = [
        item for item in changes
        if item["declared_roles"] or item["structure_heteroatom_contact"]
    ]
    catalytic = [item for item in changes if "catalytic" in item["declared_roles"]]
    immutable = [item for item in changes if "immutable" in item["declared_roles"]]
    direct = [item for item in changes if "direct_contact" in item["declared_roles"]]
    first = [item for item in changes if "first_shell" in item["declared_roles"]]
    second = [item for item in changes if "second_shell" in item["declared_roles"]]
    findings = [
        Finding(
            rule_id="declared_ligand_or_catalytic_site_change",
            category="function",
            severity="high" if catalytic or immutable else "medium",
            title="Mutation intersects declared ligand/catalytic context",
            description=(
                f"{item['mutation']} intersects {', '.join(item['declared_roles']) or 'a structure heteroatom contact'}. "
                "This is a perturbation hypothesis; the candidate complex was not re-docked."
            ),
            start=int(item["position"]),
            end=int(item["position"]),
            evidence_level="objective-specific supplied residue map plus local structure context",
        )
        for item in risk_changes
    ]
    return [MetricResult(
        metric_id="declared_ligand_context",
        label="Declared ligand-context preservation",
        value={
            "status": status,
            "ranking_eligible": status == "assessed",
            "ligand_identity": payload.get("ligand_identity"),
            "mutation_label": label,
            "direct_contact_mutation_count": len(direct),
            "first_shell_mutation_count": len(first),
            "second_shell_mutation_count": len(second),
            "catalytic_mutation_count": len(catalytic),
            "immutable_mutation_count": len(immutable),
            "structure_heteroatom_contact_mutation_count": sum(
                item["structure_heteroatom_contact"] for item in changes
            ),
            "risk_change_count": len(risk_changes),
            "contact_network_preserved_by_declared_map": not bool(risk_changes),
            "changes": changes,
            "applicability_reasons": reasons,
            "claim_limit": "flags contact-shell chemistry changes; does not predict affinity or prove contact-network loss",
        },
        unit=None,
        method="parent-relative declared direct/first/second-shell, catalytic and immutable-residue checks",
        applicability="ligand-aware campaigns with supplied residue constraints; objective-specific only",
        evidence_level="supplied design context and local structural mapping",
    )], findings
