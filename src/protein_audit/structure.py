"""Storage-light mapping of local PDB structures onto reference sequences."""

from __future__ import annotations

import math
import shlex
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from .models import Annotation, Finding, MetricResult, SequenceRecord
from .sequence import reference_position_map, sequence_identity


AA3_TO_1 = {
    "ALA": "A", "CYS": "C", "ASP": "D", "GLU": "E", "PHE": "F",
    "GLY": "G", "HIS": "H", "ILE": "I", "LYS": "K", "LEU": "L",
    "MET": "M", "ASN": "N", "PRO": "P", "GLN": "Q", "ARG": "R",
    "SER": "S", "THR": "T", "VAL": "V", "TRP": "W", "TYR": "Y",
    "MSE": "M", "SEC": "C", "PYL": "K",
}
WATER_NAMES = {"HOH", "WAT", "DOD"}
COMMON_ADDITIVE_NAMES = {
    "ACT", "ACY", "ACN", "BME", "BOG", "CIT", "DMS", "DTT", "EDO",
    "FMT", "GOL", "HEP", "MES", "MPD", "PEG", "PG4", "PO4", "SO4",
    "TRS",
}
COMMON_ION_NAMES = {
    "CA", "CD", "CL", "CO", "CU", "FE", "K", "MG", "MN", "NA", "NI",
    "SR", "ZN",
}
COMMON_COFACTOR_NAMES = {
    "ADP", "AMP", "ATP", "COA", "FAD", "FMN", "GDP", "GTP", "HEM",
    "NAP", "NAD", "NDP", "PLP", "PMP", "SAM", "SAH", "TPP",
}
_HYDROPHOBIC = frozenset("AVILMFWY")
_CHARGED = frozenset("DEKRH")
_AROMATIC = frozenset("FWYH")
_SPECIAL = frozenset("GPC")


def _distance(left: tuple[float, float, float], right: tuple[float, float, float]) -> float:
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(left, right, strict=True)))


def _ligand_role(name: str) -> str:
    """Classify hetero groups without claiming that any group is biological."""

    normalized = name.upper()
    if normalized in COMMON_ADDITIVE_NAMES:
        return "common_buffer_or_crystallization_additive"
    if normalized in COMMON_ION_NAMES:
        return "ion_or_metal"
    if normalized in COMMON_COFACTOR_NAMES:
        return "common_cofactor_or_nucleotide"
    return "unclassified_hetero_group"


def _neighbor_lists(
    residues: list[dict[str, Any]], cutoff: float
) -> list[list[int]]:
    """Return spatial neighbors using a bounded 3-D grid rather than O(n^2)."""

    cells: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for index, residue in enumerate(residues):
        xyz = residue["ca_xyz"]
        cell = tuple(math.floor(value / cutoff) for value in xyz)
        cells[cell].append(index)
    output: list[list[int]] = []
    for index, residue in enumerate(residues):
        xyz = residue["ca_xyz"]
        cell = tuple(math.floor(value / cutoff) for value in xyz)
        neighbors: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for other_index in cells.get(
                        (cell[0] + dx, cell[1] + dy, cell[2] + dz), ()
                    ):
                        if other_index != index and _distance(
                            xyz, residues[other_index]["ca_xyz"]
                        ) <= cutoff:
                            neighbors.append(other_index)
        output.append(sorted(neighbors))
    return output


def _cross_chain_neighbors(
    residues: list[dict[str, Any]],
    other_chain_residues: list[tuple[str, dict[str, Any]]],
    cutoff: float,
) -> list[list[tuple[str, int]]]:
    """Find inter-chain contacts with the same bounded-grid scaling."""

    cells: dict[tuple[int, int, int], list[tuple[str, int]]] = defaultdict(list)
    for other_index, (other_chain, residue) in enumerate(other_chain_residues):
        xyz = residue["ca_xyz"]
        cell = tuple(math.floor(value / cutoff) for value in xyz)
        cells[cell].append((other_chain, other_index))
    output: list[list[tuple[str, int]]] = []
    for residue in residues:
        xyz = residue["ca_xyz"]
        cell = tuple(math.floor(value / cutoff) for value in xyz)
        contacts: list[tuple[str, int]] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for other_chain, other_index in cells.get(
                        (cell[0] + dx, cell[1] + dy, cell[2] + dz), ()
                    ):
                        other = other_chain_residues[other_index][1]
                        if _distance(xyz, other["ca_xyz"]) <= cutoff:
                            contacts.append((other_chain, other_index))
        output.append(contacts)
    return output


def _neighbor_composition(
    residues: list[dict[str, Any]], neighbor_indices: list[int]
) -> dict[str, float]:
    neighbors = [AA3_TO_1[residues[index]["name"]] for index in neighbor_indices]
    denominator = max(len(neighbors), 1)
    return {
        "hydrophobic_fraction": round(sum(item in _HYDROPHOBIC for item in neighbors) / denominator, 6),
        "charged_fraction": round(sum(item in _CHARGED for item in neighbors) / denominator, 6),
        "aromatic_fraction": round(sum(item in _AROMATIC for item in neighbors) / denominator, 6),
        "gly_pro_cys_fraction": round(sum(item in _SPECIAL for item in neighbors) / denominator, 6),
    }


def _ranges(positions: list[int]) -> list[dict[str, int]]:
    if not positions:
        return []
    output: list[dict[str, int]] = []
    start = previous = positions[0]
    for position in positions[1:]:
        if position != previous + 1:
            output.append({"start": start, "end": previous})
            start = position
        previous = position
    output.append({"start": start, "end": previous})
    return output


def _exposure_class(neighbor_count: int) -> str:
    if neighbor_count <= 6:
        return "likely_exposed"
    if neighbor_count <= 12:
        return "intermediate"
    return "likely_buried"


def _finalize_structure(
    residues: dict[str, dict[tuple[int, str], dict[str, Any]]],
    ligands: dict[tuple[str, int, str, str], dict[str, Any]],
    header: str,
) -> dict[str, Any]:
    ordered_chains: dict[str, list[dict[str, Any]]] = {}
    for chain, chain_residues in residues.items():
        ordered_chains[chain] = [
            item for item in chain_residues.values()
            if item["name"] in AA3_TO_1 and item["ca_bfactor"] is not None
        ]
    if not ordered_chains or not any(ordered_chains.values()):
        raise ValueError("structure contains no mappable protein CA atoms; provide PDB or mmCIF coordinates")
    return {"header": header.strip(), "chains": ordered_chains, "ligands": list(ligands.values())}


def parse_pdb(text: str) -> dict[str, Any]:
    residues: dict[str, dict[tuple[int, str], dict[str, Any]]] = defaultdict(dict)
    ligands: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    header = ""
    for line in text.splitlines():
        record = line[:6].strip()
        if record in {"HEADER", "TITLE"}:
            header += " " + line[10:].strip()
        if record not in {"ATOM", "HETATM"} or len(line) < 54:
            continue
        altloc = line[16:17]
        if altloc not in {" ", "A"}:
            continue
        atom_name = line[12:16].strip()
        residue_name = line[17:20].strip().upper()
        chain = line[21:22].strip() or "_"
        try:
            residue_number = int(line[22:26])
            insertion = line[26:27].strip()
            xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            bfactor = float(line[60:66]) if len(line) >= 66 else 0.0
        except ValueError:
            continue
        element = line[76:78].strip().upper() if len(line) >= 78 else atom_name[:1].upper()
        if element == "H":
            continue
        if record == "ATOM" or residue_name in AA3_TO_1:
            key = (residue_number, insertion)
            residue = residues[chain].setdefault(
                key,
                {
                    "name": residue_name,
                    "number": residue_number,
                    "insertion": insertion,
                    "atoms": [],
                    "ca_bfactor": None,
                    "ca_xyz": None,
                },
            )
            residue["atoms"].append(xyz)
            if atom_name == "CA":
                residue["ca_bfactor"] = bfactor
                residue["ca_xyz"] = xyz
        elif residue_name not in WATER_NAMES:
            key = (chain, residue_number, insertion, residue_name)
            ligand = ligands.setdefault(
                key,
                {"name": residue_name, "chain": chain, "number": residue_number, "insertion": insertion, "atoms": []},
            )
            ligand["atoms"].append(xyz)
    return _finalize_structure(residues, ligands, header)


def parse_mmcif(text: str) -> dict[str, Any]:
    """Parse the standard atom_site loop needed for local coordinate mapping."""
    lines = text.splitlines()
    residues: dict[str, dict[tuple[int, str], dict[str, Any]]] = defaultdict(dict)
    ligands: dict[tuple[str, int, str, str], dict[str, Any]] = {}
    header = "ALPHAFOLD" if "ALPHAFOLD" in text.upper() else "mmCIF structure"
    found_atom_loop = False
    index = 0
    while index < len(lines):
        if lines[index].strip().lower() != "loop_":
            index += 1
            continue
        index += 1
        tags: list[str] = []
        while index < len(lines) and lines[index].strip().startswith("_"):
            tags.append(lines[index].strip().split()[0])
            index += 1
        if "_atom_site.group_PDB" not in tags:
            while index < len(lines):
                marker = lines[index].strip()
                if marker == "#":
                    index += 1
                    break
                if marker.lower() == "loop_" or marker.startswith("_") or marker.lower().startswith("data_"):
                    break
                index += 1
            continue
        found_atom_loop = True
        tokens: list[str] = []
        while index < len(lines):
            marker = lines[index].strip()
            if marker == "#":
                index += 1
                break
            if marker.lower() == "loop_" or marker.startswith("_") or marker.lower().startswith("data_"):
                break
            if marker:
                try:
                    tokens.extend(shlex.split(marker, posix=True))
                except ValueError as exc:
                    raise ValueError(f"invalid mmCIF atom_site quoting near line {index + 1}: {exc}") from exc
            index += 1
        if len(tokens) % len(tags):
            raise ValueError("mmCIF atom_site loop has an incomplete data row")
        tag_index = {tag: position for position, tag in enumerate(tags)}

        def field(row: list[str], *names: str, default: str = "") -> str:
            for name in names:
                if name in tag_index:
                    value = row[tag_index[name]]
                    return "" if value in {".", "?"} else value
            return default

        for start in range(0, len(tokens), len(tags)):
            row = tokens[start:start + len(tags)]
            record = field(row, "_atom_site.group_PDB").upper()
            if record not in {"ATOM", "HETATM"}:
                continue
            altloc = field(row, "_atom_site.label_alt_id", "_atom_site.pdbx_PDB_alt_id")
            if altloc not in {"", "A", "1"}:
                continue
            atom_name = field(row, "_atom_site.auth_atom_id", "_atom_site.label_atom_id")
            residue_name = field(row, "_atom_site.auth_comp_id", "_atom_site.label_comp_id").upper()
            chain = field(row, "_atom_site.auth_asym_id", "_atom_site.label_asym_id", default="_") or "_"
            number_text = field(row, "_atom_site.auth_seq_id", "_atom_site.label_seq_id")
            insertion = field(row, "_atom_site.pdbx_PDB_ins_code")
            try:
                residue_number = int(number_text)
                xyz = (
                    float(field(row, "_atom_site.Cartn_x")),
                    float(field(row, "_atom_site.Cartn_y")),
                    float(field(row, "_atom_site.Cartn_z")),
                )
                bfactor = float(field(row, "_atom_site.B_iso_or_equiv", default="0") or "0")
            except ValueError:
                continue
            element = field(row, "_atom_site.type_symbol", default=atom_name[:1]).upper()
            if element == "H":
                continue
            if record == "ATOM" or residue_name in AA3_TO_1:
                key = (residue_number, insertion)
                residue = residues[chain].setdefault(key, {
                    "name": residue_name,
                    "number": residue_number,
                    "insertion": insertion,
                    "atoms": [],
                    "ca_bfactor": None,
                    "ca_xyz": None,
                })
                residue["atoms"].append(xyz)
                if atom_name == "CA":
                    residue["ca_bfactor"] = bfactor
                    residue["ca_xyz"] = xyz
            elif residue_name not in WATER_NAMES:
                key = (chain, residue_number, insertion, residue_name)
                ligand = ligands.setdefault(key, {
                    "name": residue_name, "chain": chain, "number": residue_number,
                    "insertion": insertion, "atoms": [],
                })
                ligand["atoms"].append(xyz)
    if not found_atom_loop:
        raise ValueError("mmCIF structure contains no atom_site loop")
    return _finalize_structure(residues, ligands, header)


def build_structure_context(
    text: str,
    target_sequence: str,
    *,
    requested_chain: str | None = None,
    structure_kind: str = "auto",
) -> dict[str, Any]:
    parsed = parse_mmcif(text) if "_atom_site." in text else parse_pdb(text)
    if requested_chain:
        chain = requested_chain or "_"
        if chain not in parsed["chains"]:
            raise ValueError(f"structure chain {requested_chain!r} was not found")
    else:
        chain = max(
            parsed["chains"],
            key=lambda item: sequence_identity(
                target_sequence,
                "".join(AA3_TO_1[residue["name"]] for residue in parsed["chains"][item]),
            ),
        )
    residues = parsed["chains"][chain]
    neighbor_lists = _neighbor_lists(residues, 10.0)
    other_chain_residues = [
        (other_chain, residue)
        for other_chain, chain_residues in parsed["chains"].items()
        if other_chain != chain
        for residue in chain_residues
    ]
    cross_chain_neighbors = _cross_chain_neighbors(
        residues, other_chain_residues, 8.0
    )
    for index, residue in enumerate(residues):
        neighbors = neighbor_lists[index]
        neighbor_count = len(neighbors)
        residue["ca_neighbor_count_10a"] = neighbor_count
        residue["exposure_proxy"] = _exposure_class(neighbor_count)
        residue["neighbor_composition_10a"] = _neighbor_composition(residues, neighbors)
        residue["nonlocal_neighbor_fraction_10a"] = round(
            sum(abs(other_index - index) >= 8 for other_index in neighbors)
            / max(neighbor_count, 1),
            6,
        )
        interface_contacts = cross_chain_neighbors[index]
        interface_chains = sorted({item[0] for item in interface_contacts})
        residue["interface_chains_8a"] = interface_chains
        residue["interface_contact_count_8a"] = len(interface_contacts)
    structure_sequence = "".join(AA3_TO_1[item["name"]] for item in residues)
    target_to_structure = (
        {position: position for position in range(1, len(target_sequence) + 1)}
        if target_sequence == structure_sequence
        else reference_position_map(target_sequence, structure_sequence)
    )
    kind = structure_kind
    if kind == "auto":
        marker = parsed["header"].upper()
        kind = "alphafold" if "ALPHAFOLD" in marker else "experimental"
    position_context: dict[int, dict[str, Any]] = {}
    mapped_count = 0
    matched_count = 0
    for target_position, structure_position in target_to_structure.items():
        if structure_position is None:
            continue
        mapped_count += 1
        residue = residues[structure_position - 1]
        observed = AA3_TO_1[residue["name"]]
        if observed == target_sequence[target_position - 1]:
            matched_count += 1
        contacts: list[dict[str, Any]] = []
        for ligand in parsed["ligands"]:
            closest = min(
                (_distance(atom, ligand_atom) for atom in residue["atoms"] for ligand_atom in ligand["atoms"]),
                default=999.0,
            )
            if closest <= 4.5:
                contacts.append(
                    {
                        "name": ligand["name"],
                        "role": _ligand_role(str(ligand["name"])),
                        "chain": ligand["chain"],
                        "number": ligand["number"],
                        "distance_angstrom": round(closest, 3),
                    }
                )
        position_context[target_position] = {
            "structure_position": structure_position,
            "pdb_residue_number": residue["number"],
            "pdb_insertion_code": residue["insertion"],
            "structure_residue": observed,
            "confidence_or_bfactor": residue["ca_bfactor"],
            "heteroatom_contacts": contacts,
            "ca_xyz": tuple(round(float(value), 3) for value in residue["ca_xyz"]),
            "ca_neighbor_count_10a": residue["ca_neighbor_count_10a"],
            "exposure_proxy": residue["exposure_proxy"],
            "neighbor_composition_10a": residue["neighbor_composition_10a"],
            "nonlocal_neighbor_fraction_10a": residue["nonlocal_neighbor_fraction_10a"],
            "interface_contact_count_8a": residue["interface_contact_count_8a"],
            "interface_chains_8a": residue["interface_chains_8a"],
        }
    confidence_values = [item["ca_bfactor"] for item in residues if item["ca_bfactor"] is not None]
    unresolved_positions = sorted(
        position for position, structure_position in target_to_structure.items()
        if structure_position is None
    )
    exposure_summary = {
        label: sum(item["exposure_proxy"] == label for item in residues)
        for label in ("likely_exposed", "intermediate", "likely_buried")
    }
    return {
        "kind": kind,
        "chain": chain,
        "structure_sequence": structure_sequence,
        "target_length": len(target_sequence),
        "mapped_coverage": round(mapped_count / len(target_sequence), 6),
        "mapped_identity": round(matched_count / max(mapped_count, 1), 6),
        "mean_plddt": round(sum(confidence_values) / len(confidence_values), 3) if kind == "alphafold" else None,
        "ligands": [
            {
                **{key: value for key, value in ligand.items() if key != "atoms"},
                "role": _ligand_role(str(ligand["name"])),
            }
            for ligand in parsed["ligands"]
        ],
        "ligand_role_counts": {
            role: sum(_ligand_role(str(ligand["name"])) == role for ligand in parsed["ligands"])
            for role in (
                "common_buffer_or_crystallization_additive",
                "ion_or_metal",
                "common_cofactor_or_nucleotide",
                "unclassified_hetero_group",
            )
        },
        "interface_residue_count": sum(
            bool(item["interface_contact_count_8a"]) for item in residues
        ),
        "unresolved_target_positions": unresolved_positions,
        "unresolved_target_ranges": _ranges(unresolved_positions),
        "exposure_proxy_summary": exposure_summary,
        "reference_position_context": position_context,
    }


@lru_cache(maxsize=8)
def _read_structure_text(path: str) -> str:
    return Path(path).read_text(encoding="utf-8")


@lru_cache(maxsize=32)
def _cached_structure_context(
    text: str,
    target_sequence: str,
    requested_chain: str | None,
    structure_kind: str,
) -> dict[str, Any]:
    """Parse and map one parent structure once for arbitrarily large variant screens."""

    return build_structure_context(
        text,
        target_sequence,
        requested_chain=requested_chain,
        structure_kind=structure_kind,
    )


def structure_evidence(
    record: SequenceRecord,
    reference: SequenceRecord | None,
    comparison: dict[str, Any] | None,
    *,
    structure_path: str | None,
    structure_data: str | None,
    structure_kind: str,
    structure_chain: str | None,
) -> tuple[list[MetricResult], list[Annotation], list[Finding], dict[str, Any] | None]:
    if not structure_path and not structure_data:
        return [], [], [], None
    text = (
        structure_data
        if structure_data is not None
        else _read_structure_text(str(Path(str(structure_path)).resolve()))
    )
    target = reference or record
    context = _cached_structure_context(
        text,
        target.sequence,
        structure_chain,
        structure_kind,
    )
    mutation_contexts: list[dict[str, Any]] = []
    annotations: list[Annotation] = []
    findings: list[Finding] = []
    if comparison:
        for mutation in comparison["mutations"]:
            ref_position = mutation.get("reference_position")
            if not ref_position or mutation.get("kind") == "insertion":
                continue
            residue_context = context["reference_position_context"].get(ref_position)
            if not residue_context:
                query_position = mutation.get("query_position")
                if ref_position in context["unresolved_target_positions"]:
                    findings.append(Finding(
                        rule_id="structure.mutation_at_unresolved_residue",
                        category="structural_context",
                        severity="low",
                        title="Mutation maps to a residue unresolved in the supplied structure",
                        description=(
                            f"{mutation['label']} maps to reference position {ref_position}, which has no mapped coordinates. "
                            "No exposure or ligand-contact conclusion can be drawn at this position."
                        ),
                        start=query_position,
                        end=query_position,
                        matched_sequence=mutation.get("query_residue"),
                        evidence_level="reference-to-coordinate mapping",
                    ))
                continue
            item = {"mutation": mutation["label"], "reference_position": ref_position, **residue_context}
            mutation_contexts.append(item)
            contacts = residue_context["heteroatom_contacts"]
            if contacts:
                ligand_names = ", ".join(sorted({contact["name"] for contact in contacts}))
                query_position = mutation.get("query_position")
                annotations.append(
                    Annotation(
                        annotation_id="structure.mutated_heteroatom_contact",
                        category="structural functional context",
                        label="Mutation at a heteroatom-contacting reference residue",
                        description=(
                            f"{mutation['label']} maps to a reference-structure residue within 4.5 angstrom of {ligand_names}. "
                            "The heteroatom may be a biological ligand, cofactor, ion or crystallization component."
                        ),
                        start=query_position or 1,
                        end=query_position or 1,
                        matched_sequence=mutation.get("query_residue") or "",
                        confidence="high" if context["kind"] == "experimental" else "low",
                        evidence_level="coordinate contact mapping",
                        details=item,
                    )
                )
                findings.append(
                    Finding(
                        rule_id="function.mutated_structure_contact",
                        category="functional_integrity",
                        severity="medium",
                        title="Mutation at a reference heteroatom-contacting residue",
                        description=(
                            f"{mutation['label']} is close to {ligand_names} in the supplied reference structure. "
                            "Review ligand identity and biological relevance before interpreting impact."
                        ),
                        start=query_position,
                        end=query_position,
                        matched_sequence=mutation.get("query_residue"),
                        evidence_level="coordinate contact mapping",
                    )
                )
    metric_value = {
        key: value for key, value in context.items()
        if key not in {"structure_sequence", "reference_position_context"}
    }
    metric_value["mutation_contexts"] = mutation_contexts
    metric = MetricResult(
        metric_id="local_structure_context",
        label="Local structure mapping",
        value=metric_value,
        unit=None,
        method="local PDB parsing, global sequence mapping, 4.5 angstrom heavy-atom contact search and 10 angstrom CA-neighbor exposure proxy",
        applicability="supplied reference structure; contacts do not establish affinity or functional impact",
        evidence_level="experimental coordinates" if context["kind"] == "experimental" else "predicted coordinates",
        notes=(
            "AlphaFold B-factor fields are interpreted as pLDDT only when structure_kind is alphafold. "
            "AlphaFold models do not contain ligand positions."
            " Exposure is a transparent contact-density proxy, not solvent-accessible surface area."
        ),
    )
    return [metric], annotations, findings, context
