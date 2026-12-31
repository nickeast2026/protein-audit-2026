"""Per-residue pKa from a supplied structure, via the optional PROPKA extra.

The structure features this package computes are built from CA coordinates and
neighbour counts. `buried_fraction` and `exposed_fraction` are therefore a
proxy - how crowded a position is - rather than a measurement, and
`mean_charge_delta` cannot tell a surface aspartate from a buried one. Burying a
charge is a classic destabiliser and is currently invisible.

PROPKA computes the pKa of every titratable group in its actual environment,
including how buried each one is and how far its pKa has shifted from the model
value. None of that signal is otherwise available here.

**Why this is worth the dependency.** A learned head can score well by
recognising a protein family rather than by learning biophysics, which is
exactly what the 0.25 split audit found: one shipped head reaches 0.696 with
homologues and 0.461 without. A pKa computed from the structure in front of it
cannot do that.

**Cost and shape.** PROPKA has no dependencies of its own, is deterministic -
verified by hashing every pKa and burial value across repeated runs - and takes
seconds rather than minutes on a typical single-chain structure. It runs once
per campaign rather than once per candidate, because the structure belongs to
the reference: a library of thousands of variants costs one run, not thousands. Scoring each mutant structure would be
the accurate thing and needs side-chain rebuilding this package does not do.

**What it cannot take.** PROPKA needs side chains. This package accepts CA-only
structures - one of its own examples is one - and PROPKA raises
ZeroDivisionError on them after warning about residues with a single atom. So
completeness is checked before it is called, and an incomplete structure is a
stated skip rather than a traceback. It also reads PDB only, where the package
also accepts mmCIF.

Only `titratable_groups` needs the extra. Everything downstream works from the
plain dictionary it returns, so the feature logic is exercised by the test suite
whether or not PROPKA is installed.
"""

from __future__ import annotations

import io
from functools import lru_cache
from typing import Any


EXTRA = "protein-audit[propka]"
# A residue with only a backbone atom cannot have its side-chain environment
# evaluated. PROPKA warns and then divides by zero, so this is checked first.
BACKBONE = frozenset({"N", "CA", "C", "O", "OXT"})
MINIMUM_SIDE_CHAIN_FRACTION = 0.5
# Groups whose charge state at physiological pH is worth reporting separately.
ACIDIC = frozenset({"COO", "CYS", "TYR", "C-"})
BASIC = frozenset({"LYS", "ARG", "HIS", "N+"})
# The side-chain and terminal groups that carry a meaningful pKa. Backbone
# amides and carbonyls, and the hydroxyl, amide and tryptophan groups PROPKA
# tracks as determinants, are excluded: they are inputs to a pKa, not one.
TITRATABLE = ACIDIC | BASIC
BURIED_THRESHOLD = 0.5
LARGE_SHIFT = 1.0


class ElectrostaticsUnavailable(RuntimeError):
    """Raised when a pKa calculation was asked for and cannot be performed."""


def propka_available() -> bool:
    """Whether the optional extra is importable, without importing it eagerly."""

    import importlib.util

    return importlib.util.find_spec("propka") is not None


def side_chain_completeness(text: str) -> dict[str, Any]:
    """How much of this structure has side chains, and whether that is enough.

    Returned rather than raised so a caller can report the reason it skipped.
    """

    residues: dict[tuple[str, str], set[str]] = {}
    for line in text.splitlines():
        if not line.startswith(("ATOM  ", "HETATM")):
            continue
        name = line[12:16].strip()
        residue = line[17:20].strip()
        key = (line[21:22], line[22:27].strip())
        if residue == "GLY":
            # Glycine has no side chain; counting it as incomplete would
            # penalise a glycine-rich structure for being what it is.
            continue
        residues.setdefault(key, set()).add(name)
    if not residues:
        return {"residues": 0, "with_side_chain": 0, "fraction": 0.0, "usable": False}
    with_side_chain = sum(1 for atoms in residues.values() if atoms - BACKBONE)
    fraction = with_side_chain / len(residues)
    return {
        "residues": len(residues),
        "with_side_chain": with_side_chain,
        "fraction": round(fraction, 4),
        "usable": fraction >= MINIMUM_SIDE_CHAIN_FRACTION,
    }


def looks_like_pdb(text: str) -> bool:
    """PROPKA reads PDB; this package also accepts mmCIF."""

    for line in text.splitlines():
        if line.startswith(("ATOM  ", "HETATM")):
            return True
        if line.startswith(("data_", "loop_", "_atom_site")):
            return False
    return False


def titratable_groups(text: str) -> list[dict[str, Any]]:
    """Run PROPKA and return its groups as plain data.

    The only function here that needs the optional extra, and the only one the
    test suite cannot exercise without it. `write_pka=False` suppresses the
    `.pka` file PROPKA writes beside its input, and the structure is handed over
    as a stream so no temporary file is created.
    """

    try:
        import propka.run
    except ImportError as exc:  # pragma: no cover - requires the extra to be absent
        raise ElectrostaticsUnavailable(
            f"pKa calculation needs the optional extra: pip install {EXTRA}"
        ) from exc

    molecule = propka.run.single(
        "structure.pdb",
        optargs=["--quiet"],
        stream=io.StringIO(text),
        write_pka=False,
    )
    # The averaged conformation holds the titratable set PROPKA actually
    # reports: 164 groups on the test structure. The named conformations hold
    # 1,194, because they include every backbone amide and carbonyl and the
    # non-titratable hydroxyl, amide and tryptophan groups used as determinants.
    # Reading those gives a pKa of 0.00 for a valine, which is not a pKa. AVR is
    # absent from `conformation_names`, so it has to be looked up by key.
    conformation = molecule.conformations.get("AVR")
    if conformation is None:  # pragma: no cover - depends on the PROPKA release
        conformation = molecule.conformations[molecule.conformation_names[0]]
    groups = []
    for group in conformation.groups:
        if group.type not in TITRATABLE:
            continue
        atom = group.atom
        groups.append({
            "chain": atom.chain_id,
            "position": int(atom.res_num),
            "residue": atom.res_name,
            "group_type": group.type,
            "model_pka": float(group.model_pka),
            "pka": float(group.pka_value),
            "shift": float(group.pka_value - group.model_pka),
            "buried": float(group.buried),
        })
    return groups


@lru_cache(maxsize=8)
def _cached_groups(text: str) -> tuple[dict[str, Any], ...]:
    """One PROPKA run per structure, however many candidates are screened."""

    return tuple(titratable_groups(text))


def _charged_at(group: dict[str, Any], ph: float) -> bool:
    """Whether this group carries a charge at the given pH."""

    if group["group_type"] in BASIC:
        return ph < group["pka"]
    if group["group_type"] in ACIDIC:
        return ph > group["pka"]
    return False


def electrostatic_context(
    text: str, positions: list[int], *, ph: float = 7.0, chain: str | None = None
) -> dict[str, Any]:
    """pKa evidence for a structure and the positions a variant mutates.

    `positions` are reference-numbered. Positions with no titratable group are
    simply absent from `per_position`; a leucine has no pKa and reporting one as
    missing data would be misleading.
    """

    completeness = side_chain_completeness(text)
    if not looks_like_pdb(text):
        return {
            "status": "unsupported_format",
            "reason": "PROPKA reads PDB; this structure is not in PDB format",
            "side_chain_completeness": completeness,
        }
    if not completeness["usable"]:
        return {
            "status": "incomplete_side_chains",
            "reason": (
                f"only {completeness['fraction']:.0%} of residues carry a side chain; "
                f"pKa needs at least {MINIMUM_SIDE_CHAIN_FRACTION:.0%}"
            ),
            "side_chain_completeness": completeness,
        }
    if not propka_available():
        return {
            "status": "extra_not_installed",
            "reason": f"pKa calculation needs: pip install {EXTRA}",
            "side_chain_completeness": completeness,
        }

    groups = _cached_groups(text)
    wanted = {p for p in positions}
    by_position: dict[int, dict[str, Any]] = {}
    for group in groups:
        if chain is not None and group["chain"] != chain:
            continue
        # A residue can carry more than one titratable group; keep the one whose
        # environment departs furthest from its model value, which is the one
        # worth reporting.
        current = by_position.get(group["position"])
        if current is None or abs(group["shift"]) > abs(current["shift"]):
            by_position[group["position"]] = group

    per_position = {
        position: {
            "residue": entry["residue"],
            "group_type": entry["group_type"],
            "pka": round(entry["pka"], 3),
            "model_pka": round(entry["model_pka"], 3),
            "shift": round(entry["shift"], 3),
            "buried": round(entry["buried"], 3),
            "charged_at_ph": _charged_at(entry, ph),
        }
        for position, entry in by_position.items()
        if position in wanted
    }
    mutated_titratable = list(per_position.values())
    buried_charges = [
        e for e in mutated_titratable
        if e["buried"] >= BURIED_THRESHOLD and e["charged_at_ph"]
    ]
    shifted = [e for e in mutated_titratable if abs(e["shift"]) >= LARGE_SHIFT]
    all_buried = [g for g in groups if g["buried"] >= BURIED_THRESHOLD]
    return {
        "status": "assessed",
        "ph": ph,
        "titratable_groups": len(groups),
        "buried_titratable_groups": len(all_buried),
        "largely_shifted_groups": sum(
            1 for g in groups if abs(g["shift"]) >= LARGE_SHIFT
        ),
        "mutated_positions": len(positions),
        "mutated_titratable_positions": len(mutated_titratable),
        "mutated_buried_charged_positions": len(buried_charges),
        "mutated_shifted_positions": len(shifted),
        "maximum_absolute_shift_at_a_mutated_position": (
            max((abs(e["shift"]) for e in mutated_titratable), default=0.0)
        ),
        "mean_burial_at_mutated_titratable_positions": (
            round(sum(e["buried"] for e in mutated_titratable) / len(mutated_titratable), 4)
            if mutated_titratable else None
        ),
        "per_position": per_position,
        "side_chain_completeness": completeness,
        "method": "PROPKA 3 single-conformation pKa on the supplied parent structure",
        "claim_limit": (
            "pKa and burial describe the parent's environment at each mutated "
            "position, not the mutant's. Scoring a mutant would need side-chain "
            "rebuilding this package does not perform"
        ),
    }
