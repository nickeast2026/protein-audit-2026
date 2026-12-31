"""Map campaign variant positions onto experimental structure residues.

Every structure-based stability predictor - DDGun3D, ThermoMPNN, FoldX - needs
to be told which residue in a PDB file a variant refers to. That sounds
mechanical and is the single most dangerous step in the whole comparison,
because getting it wrong does not raise: it scores a different residue and
returns a plausible number. The DDGun work already hit two silent
off-by-one traps of exactly this kind.

FireProtDB numbers its variants against the UniProt sequence. A PDB file uses
author numbering, which is frequently offset, sometimes starts mid-domain, often
omits disordered residues, and occasionally carries engineered substitutions that
differ from the wild type. So this makes one strong, checkable assumption:

    author residue number + a single constant offset = UniProt position

and then verifies it by residue identity rather than trusting it. For each chain
of each structure, every plausible offset is scored by how many observed residues
match the parent sequence at the implied position; the best chain and offset are
kept only if they clear ``MINIMUM_IDENTITY``. A structure whose numbering needs
insertions or deletions relative to UniProt will not clear it, and is recorded as
an abstention rather than mapped approximately.

The output is, per parent, the verified rule - structure, chain and offset -
together with the campaign's own variant positions and the residue the structure
holds at each. Any other position follows from the rule, so it is not listed.
Downstream a caller can map a variant, re-check the residue, or find it absent,
and never silently score the wrong one.

Structures are external development assets under ``STORAGE_POLICY.md``, located
by ``PROTEIN_AUDIT_STRUCTURES`` or ``assets/structures`` beside the repository,
and fetched once from RCSB. The mapping itself is small and is committed.

Run with::

    PYTHONPATH=src python scripts/build_structure_mapping_0_27.py

It uses only the standard library and this package's own PDB parser.
"""

from __future__ import annotations

import csv
import json
import os
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

from protein_audit.structure import AA3_TO_1, parse_pdb


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

RAW_FIREPROTDB = (
    ROOT / "validation" / "training-expansion" / "source" / "fireprotdb-protherm.csv"
)
OUTPUT = ROOT / "validation" / "campaign-retrospective-0.27"
MAPPING = OUTPUT / "structure-mapping.json"
STRUCTURES_VARIABLE = "PROTEIN_AUDIT_STRUCTURES"
STRUCTURES_FALLBACK = ROOT / "assets" / "structures"
RCSB = "https://files.rcsb.org/download/{identifier}.pdb"

# A chain that matches the parent this well over the residues it does observe is
# the same protein under a constant offset. Below it, the numbering needs gaps
# and a single offset is the wrong model.
MINIMUM_IDENTITY = 0.90
# Below this many observed residues an identity fraction means little.
MINIMUM_OBSERVED = 20
# How many candidate offsets to score properly before choosing between them.
CANDIDATE_OFFSETS = 20
# A rival offset this close to the best means identity cannot tell them apart -
# the repeat-protein case - and the chain is left unmapped.
AMBIGUITY_MARGIN = 0.02


def log(message: str) -> None:
    print(message, flush=True)


def _structure_directory() -> Path:
    value = os.environ.get(STRUCTURES_VARIABLE)
    path = Path(value) if value else STRUCTURES_FALLBACK
    path.mkdir(parents=True, exist_ok=True)
    return path


def _fetch(identifier: str, directory: Path) -> Path | None:
    """One structure, fetched once. Never called at runtime by the package."""
    path = directory / f"{identifier}.pdb"
    if path.is_file():
        return path
    try:
        with urllib.request.urlopen(
            RCSB.format(identifier=identifier), timeout=60
        ) as response:
            payload = response.read()
    except Exception as error:  # noqa: BLE001 - a missing entry is not fatal
        log(f"    {identifier}: not fetched ({type(error).__name__})")
        return None
    path.write_bytes(payload)
    return path


def _pdb_identifiers() -> dict[str, list[str]]:
    """The PDB entries FireProtDB itself associates with each parent."""
    identifiers: dict[str, list[str]] = {}
    with RAW_FIREPROTDB.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            accession = (row.get("UNIPROTKB") or "").strip()
            entry = (row.get("WWPDB") or "").strip()
            if not accession or not entry:
                continue
            for candidate in entry.replace(";", ",").split(","):
                candidate = candidate.strip().upper()
                if len(candidate) == 4 and candidate.isalnum():
                    identifiers.setdefault(accession, [])
                    if candidate not in identifiers[accession]:
                        identifiers[accession].append(candidate)
    return identifiers


def _campaign_parents() -> dict[str, dict[str, Any]]:
    import campaign_retrospective_0_27 as benchmark

    rows = benchmark._load_rows()
    splits = benchmark._family_splits(rows)
    parents: dict[str, dict[str, Any]] = {}
    for endpoint in benchmark.ENDPOINTS:
        for campaign in benchmark._campaigns(rows, splits, endpoint):
            if not benchmark._eligible(campaign, "all", 10):
                continue
            accession = campaign["accession"]
            entry = parents.setdefault(accession, {
                "sequence": campaign["variants"][0]["parent"],
                "split": "held" if campaign["split"] == "test" else "not_held",
                "positions": set(),
            })
            if campaign["split"] == "test":
                entry["split"] = "held"
            for variant in campaign["variants"]:
                entry["positions"].add(
                    (int(variant["mutation"][1:-1]), variant["source_aa"])
                )
    return dict(sorted(parents.items()))


def _chain_residues(chain: list[dict[str, Any]]) -> list[tuple[int, str]]:
    """Author residue number and one-letter code, insertion codes excluded.

    A residue carrying an insertion code cannot be addressed by a constant
    offset, so it is dropped rather than mapped to the wrong UniProt position.
    """
    observed: list[tuple[int, str]] = []
    for residue in chain:
        if residue.get("insertion"):
            continue
        letter = AA3_TO_1.get(residue["name"])
        if letter:
            observed.append((int(residue["number"]), letter))
    return observed


def _score_offset(
    observed: list[tuple[int, str]], parent: str, offset: int
) -> tuple[float, int] | None:
    """Identity over the residues this offset actually places inside the parent.

    Only residues landing inside count, so a chain hanging off the end is not
    silently rewarded for the part that fell off.
    """
    inside = [
        (number, letter) for number, letter in observed
        if 1 <= number + offset <= len(parent)
    ]
    if len(inside) < MINIMUM_OBSERVED:
        return None
    agreeing = sum(
        1 for number, letter in inside if parent[number + offset - 1] == letter
    )
    return agreeing / len(inside), len(inside)


def _best_offset(
    observed: list[tuple[int, str]], parent: str
) -> tuple[int, float, int] | None:
    """The single offset that explains this chain's numbering, or nothing.

    Identity alone cannot pick between offsets in a repeat protein: on
    polyubiquitin, a ubiquitin structure matches nine different offsets at a
    perfect 76 of 76, and taking the most common one would silently assign every
    variant to an arbitrary repeat. So a second offset scoring within
    ``AMBIGUITY_MARGIN`` of the best makes the chain ambiguous, and ambiguous
    means unmapped.
    """
    if len(observed) < MINIMUM_OBSERVED:
        return None
    counts: Counter[int] = Counter()
    for number, letter in observed:
        for index, residue in enumerate(parent, start=1):
            if residue == letter:
                counts[index - number] += 1
    if not counts:
        return None

    scored: list[tuple[float, int, int]] = []
    for offset, _ in counts.most_common(CANDIDATE_OFFSETS):
        result = _score_offset(observed, parent, offset)
        if result is not None:
            scored.append((result[0], result[1], offset))
    if not scored:
        return None
    scored.sort(reverse=True)
    identity, inside, best_offset = scored[0]
    rivals = [
        offset for value, _, offset in scored[1:]
        if value >= identity - AMBIGUITY_MARGIN and offset != best_offset
    ]
    if rivals:
        return None
    return best_offset, identity, inside


def main() -> int:
    if not RAW_FIREPROTDB.is_file():
        raise SystemExit(f"{RAW_FIREPROTDB} not found; it is a development asset")
    directory = _structure_directory()
    parents = _campaign_parents()
    identifiers = _pdb_identifiers()
    log(f"  {len(parents)} campaign parents; "
        f"{sum(1 for a in parents if identifiers.get(a))} have a PDB entry")

    mapping: dict[str, Any] = {}
    unmapped: dict[str, str] = {}
    for accession, entry in parents.items():
        parent = entry["sequence"]
        candidates = identifiers.get(accession, [])
        if not candidates:
            unmapped[accession] = "no PDB entry in FireProtDB"
            continue
        best: dict[str, Any] | None = None
        for identifier in candidates:
            path = _fetch(identifier, directory)
            if path is None:
                continue
            try:
                structure = parse_pdb(path.read_text(encoding="utf-8", errors="replace"))
            except Exception as error:  # noqa: BLE001
                log(f"    {identifier}: unparsed ({type(error).__name__})")
                continue
            for chain, residues in structure.get("chains", {}).items():
                observed = _chain_residues(residues)
                found = _best_offset(observed, parent)
                if found is None:
                    continue
                offset, identity, inside = found
                if identity < MINIMUM_IDENTITY:
                    continue
                score = (identity, inside)
                if best is None or score > (best["identity"], best["observed"]):
                    best = {
                        "pdb_id": identifier, "chain": chain, "offset": offset,
                        "identity": identity, "observed": inside,
                        "residues": observed,
                    }
        if best is None:
            unmapped[accession] = (
                "no chain gave one unambiguous offset above the identity "
                "threshold; a repeat protein matches several offsets equally "
                "well and identity cannot choose between them"
            )
            log(f"    {accession}  UNMAPPED ({', '.join(candidates[:3])})")
            continue

        offset = best["offset"]
        positions = {
            number + offset: {"chain": best["chain"], "author_number": number,
                              "residue": letter}
            for number, letter in best["residues"]
            if 1 <= number + offset <= len(parent)
            and parent[number + offset - 1] == letter
        }
        wanted = entry["positions"]
        # The offset, chain and structure are the mapping rule, and any position
        # can be derived from them. Only the variant positions are listed, each
        # carrying the structure's own residue so a consumer can re-check it
        # rather than trust this file.
        covered = sum(1 for position, residue in wanted
                      if positions.get(position, {}).get("residue") == residue)
        positions = {
            position: value for position, value in positions.items()
            if any(position == wanted_position for wanted_position, _ in wanted)
        }
        mapping[accession] = {
            "split": entry["split"],
            "pdb_id": best["pdb_id"],
            "chain": best["chain"],
            "uniprot_minus_author_offset": offset,
            "chain_identity_to_parent": best["identity"],
            "residues_observed": best["observed"],
            "parent_length": len(parent),
            "variant_positions_listed": len(positions),
            "variant_positions_wanted": len(wanted),
            "variant_positions_covered": covered,
            "positions": {str(k): v for k, v in sorted(positions.items())},
        }
        log(f"    {accession}  {best['pdb_id']}:{best['chain']}  offset "
            f"{offset:+d}  identity {best['identity']:.3f}  "
            f"variants covered {covered}/{len(wanted)}")

    wanted_total = sum(len(entry["positions"]) for entry in parents.values())
    covered_total = sum(
        entry["variant_positions_covered"] for entry in mapping.values()
    )
    payload = {
        "schema_version": "protein-audit-structure-mapping/1.0",
        "purpose": (
            "map FireProtDB UniProt-numbered variant positions onto author "
            "residue numbers in an experimental structure, so that a "
            "structure-based predictor scores the residue the variant actually "
            "refers to"
        ),
        "method": (
            "a single constant offset per chain, chosen by residue-identity "
            "agreement with the parent sequence and kept only above "
            f"{MINIMUM_IDENTITY:.2f} identity over at least {MINIMUM_OBSERVED} "
            "observed residues, and only when no rival offset scores within "
            f"{AMBIGUITY_MARGIN:.2f} of it - a repeat protein matches several "
            "offsets equally well, so identity alone would assign its variants "
            "to an arbitrary repeat. Residues carrying insertion codes are excluded "
            "because they cannot be addressed by a constant offset. A structure "
            "needing insertions or deletions relative to UniProt does not clear "
            "the threshold and is recorded as unmapped rather than approximated"
        ),
        "why_it_is_verified_not_assumed": (
            "a wrong mapping does not raise, it scores a different residue and "
            "returns a plausible number. Only positions where the structure's "
            "own residue matches the parent are emitted, so a caller either maps "
            "a variant correctly or finds it absent"
        ),
        "source": {
            "pdb_identifiers": "the WWPDB column of the FireProtDB export",
            "structures": "fetched once from RCSB; external development assets",
        },
        "thresholds": {
            "minimum_identity": MINIMUM_IDENTITY,
            "minimum_observed_residues": MINIMUM_OBSERVED,
        },
        "coverage": {
            "parents_total": len(parents),
            "parents_mapped": len(mapping),
            "parents_held_mapped": sum(
                1 for entry in mapping.values() if entry["split"] == "held"
            ),
            "variant_positions_wanted": wanted_total,
            "variant_positions_covered": covered_total,
            "fraction_covered": covered_total / wanted_total if wanted_total else 0.0,
        },
        "unmapped": unmapped,
        "parents": mapping,
    }
    MAPPING.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    log("")
    log(f"  mapped {len(mapping)}/{len(parents)} parents "
        f"({payload['coverage']['parents_held_mapped']} held); "
        f"{covered_total}/{wanted_total} variant positions covered "
        f"({payload['coverage']['fraction_covered']:.3f})")
    log(f"wrote {MAPPING}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
