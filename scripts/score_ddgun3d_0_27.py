"""Score campaign variants with DDGun3D, the structure-aware DDGun.

DDGun-seq already beats this package in the campaign regime. DDGun3D adds a
structural term - a Bastolla-Vendruscolo contact potential over the residues
within 5 A, damped by solvent accessibility - to the same three sequence terms,
from the same authors and the same profiles. That makes it a controlled question
rather than another comparator: **does knowing the structure help at all in this
regime**, holding the method family fixed?

Everything here follows the structure mapping, which is what makes the question
answerable at all. Four things had to be got right and each is checked.

**Profile numbering.** DDGun3D renumbers a structure's observed standard residues
from 1 and indexes the profile by that, so the profile must run over the
structure's own sequence, not the UniProt parent's. A structure that is a domain
of a larger protein - one of ours sits at UniProt offset +1537 - would otherwise
be scored against the wrong rows entirely. Profiles are therefore sliced out of
the committed parent profiles at the mapped positions and renumbered 1..N, with
a uniform row wherever the structure holds a residue the parent does not, so the
numbering never shifts.

**The entry point is bypassed, deliberately.** ``ddgun_3d`` loads the profile
from a path itself, which would undo the slicing, and it inherits the same
``potential1`` window bug the sequence scorer works around. The underlying
functions are called directly with a padded profile object instead. That is a
liberty, so it is verified: on interior positions, where padding cannot matter,
the assembled result must equal ``ddgun_3d`` exactly, and the run fails if it
does not.

**Solvent accessibility.** DDGun3D expects DSSP's relative accessibility as a
percentage. There is no DSSP binary here, so it is computed with Biopython's
Shrake-Rupley implementation and normalised by Biopython's own published
maximum-accessibility table - a sourced scale, not one written from memory.
Which scale is a real choice, so it is named in the output.

**Sign and identity.** As for the sequence method: positive is stabilising,
verified on non-held variants only, and every call asserts the structure holds
the wild-type residue at the position being scored.

Run with::

    PYTHONPATH=src python scripts/score_ddgun3d_0_27.py

It needs the ``ddgun`` extra and the structures the mapping was built from.
"""

from __future__ import annotations

import json
import statistics
import sys
import tempfile
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

RECORD = ROOT / "validation" / "campaign-retrospective-0.27"
PROFILES = RECORD / "ddgun-profiles"
MAPPING = RECORD / "structure-mapping.json"
OUTPUT = RECORD / "ddgun3d-scores.json"

# Biopython ships four published maximum-accessibility scales; naming which one
# is used matters because the structural term is damped by (1.1 - accessibility).
ACCESSIBILITY_SCALE = "Sander"
CONTACT_RADIUS_ANGSTROM = 5.0
EXPECTED_SIGN_AGAINST_DELTA_DELTA_G = -1
# How many interior positions to check the assembled pipeline against the
# package's own entry point before trusting it.
EQUIVALENCE_CHECKS = 25
EQUIVALENCE_TOLERANCE = 1e-9
AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"


def log(message: str) -> None:
    print(message, flush=True)


def _install_pkg_resources_shim() -> None:
    """Supply the one pkg_resources function ddgun uses.

    ``ddgun.ddgun`` imports ``pkg_resources.resource_filename`` at module scope
    to find its own aaindex data files, with a comment from the author saying
    importlib.resources is what they wanted but could not get working. Modern
    setuptools no longer installs pkg_resources by default, and pinning an older
    one drags in vendored dependencies that are not reliably present. So the
    three lines the author wanted are supplied here instead of pinning anything.
    """
    try:
        import pkg_resources  # noqa: F401

        return
    except Exception:  # noqa: BLE001 - a partial import leaves a broken module
        sys.modules.pop("pkg_resources", None)
    import types
    from importlib import resources

    module = types.ModuleType("pkg_resources")
    module.resource_filename = lambda package, name: str(
        resources.files(package).joinpath(name)
    )
    sys.modules["pkg_resources"] = module


def _import_ddgun():
    import Bio.PDB.Polypeptide as polypeptide

    if not hasattr(polypeptide, "three_to_one"):
        from Bio.PDB.Polypeptide import protein_letters_3to1

        polypeptide.three_to_one = lambda residue: protein_letters_3to1[residue.upper()]
    _install_pkg_resources_shim()
    from ddgun import funcs_3d, funcs_seq
    from ddgun.ddgun import ddgun_3d, kd, pot1, pot2, sMat
    from ddgun.profile import Profile

    return {
        "funcs_3d": funcs_3d, "funcs_seq": funcs_seq, "ddgun_3d": ddgun_3d,
        "kd": kd, "pot1": pot1, "pot2": pot2, "sMat": sMat, "Profile": Profile,
    }


def _tied_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        stop = position
        while stop + 1 < len(order) and values[order[stop + 1]] == values[order[position]]:
            stop += 1
        shared = (position + stop) / 2.0 + 1.0
        for index in range(position, stop + 1):
            ranks[order[index]] = shared
        position = stop + 1
    return ranks


def _spearman(left: list[float], right: list[float]) -> float | None:
    if len(left) < 3:
        return None
    a, b = _tied_ranks(left), _tied_ranks(right)
    mean_a, mean_b = statistics.fmean(a), statistics.fmean(b)
    numerator = sum((x - mean_a) * (y - mean_b) for x, y in zip(a, b, strict=True))
    spread_a = sum((x - mean_a) ** 2 for x in a) ** 0.5
    spread_b = sum((y - mean_b) ** 2 for y in b) ** 0.5
    return numerator / (spread_a * spread_b) if spread_a and spread_b else None


class _Substitution:
    def __init__(self, aa_from: str, aa_to: str, aa_pos: int) -> None:
        self.aa_from, self.aa_to, self.aa_pos = aa_from, aa_to, aa_pos


def _campaign_variants() -> dict[str, dict[str, Any]]:
    import campaign_retrospective_0_27 as benchmark

    rows = benchmark._load_rows()
    splits = benchmark._family_splits(rows)
    variants: dict[str, dict[str, Any]] = {}
    for endpoint in benchmark.ENDPOINTS:
        for campaign in benchmark._campaigns(rows, splits, endpoint):
            if not benchmark._eligible(campaign, "all", 10):
                continue
            for variant in campaign["variants"]:
                key = f"{campaign['accession']}|{variant['mutation']}"
                entry = variants.setdefault(key, {
                    "accession": campaign["accession"],
                    "mutation": variant["mutation"],
                    "source_aa": variant["source_aa"],
                    "target_aa": variant["target_aa"],
                    "position": int(variant["mutation"][1:-1]),
                    "split": "held" if campaign["split"] == "test" else "not_held",
                    "measured": {},
                })
                entry["measured"][endpoint] = variant["value"]
    return variants


def _structure_context(accession: str, entry: dict[str, Any], modules, workspace: Path):
    """Everything DDGun3D needs for one parent, with the numbering pinned."""
    import pandas
    from Bio.PDB import PDBParser
    from Bio.PDB.DSSP import residue_max_acc
    from Bio.PDB.SASA import ShrakeRupley

    directory = _structures_directory()
    source = directory / f"{entry['pdb_id']}.pdb"
    if not source.is_file():
        return None
    # ddgun_3d matches a lowercase four-character code out of the file name.
    local = workspace / f"{entry['pdb_id'].lower()}.pdb"
    if not local.is_file():
        local.write_bytes(source.read_bytes())

    model = PDBParser(QUIET=True).get_structure("X", str(local))[0]
    ShrakeRupley().compute(model, level="R")
    if entry["chain"] not in model:
        return None
    observed = [r for r in model[entry["chain"]] if r.get_id()[0] == " "]
    if not observed:
        return None

    scale = residue_max_acc[ACCESSIBILITY_SCALE]
    access_lines = []
    for residue in observed:
        _, number, insertion = residue.get_id()
        maximum = scale.get(residue.get_resname())
        relative = 0 if not maximum else min(100, round(100 * residue.sasa / maximum))
        access_lines.append(f"{number}{insertion.strip()} {relative}")
    access = workspace / f"{entry['pdb_id'].lower()}{entry['chain']}.acc"
    access.write_text("\n".join(access_lines) + "\n", encoding="utf-8")

    parent_profile = pandas.read_csv(
        PROFILES / f"{accession}.profile", sep=r"\s+", engine="python"
    ).set_index("POS")
    offset = entry["uniprot_minus_author_offset"]
    columns = list(parent_profile.columns)
    uniform = {c: (0.0 if c != "SEQ" else "X") for c in columns}
    rows, index, chain_index, substituted = [], [], {}, 0
    for position, residue in enumerate(observed, start=1):
        _, number, insertion = residue.get_id()
        uniprot = number + offset
        if uniprot in parent_profile.index:
            rows.append(parent_profile.loc[uniprot].to_dict())
        else:
            # Keep the numbering contiguous; a missing row must not shift it.
            rows.append(dict(uniform))
            substituted += 1
        index.append(position)
        if not insertion.strip():
            chain_index[number] = position
    sliced = pandas.DataFrame(rows, index=pandas.Index(index, name="POS"))

    profile_path = workspace / f"{accession}.structure.profile"
    sliced.to_csv(profile_path, sep=" ", index=True, float_format="%.6f")

    padded = modules["Profile"]()
    blank = {c: (0.0 if c != "SEQ" else "-") for c in columns}
    extra = pandas.DataFrame(
        [blank, blank, blank],
        index=pandas.Index([0, len(observed) + 1, len(observed) + 2], name="POS"),
    )
    padded.profile = pandas.concat([sliced, extra]).sort_index()
    plain = modules["Profile"]()
    plain.profile = sliced

    name = f"{entry['pdb_id'].lower()}{entry['chain']}"
    neighbours_cache: dict[tuple, Any] = {}
    return {
        "name": name, "structure_path": str(local), "access_path": str(access),
        "profile_path": str(profile_path), "profile": padded, "plain": plain,
        "chain_index": chain_index, "sequence": sliced["SEQ"].tolist(),
        "renumber": modules["funcs_3d"].get_drenum_seq2pdb(name, str(local)),
        "substituted_rows": substituted, "observed": len(observed),
        "neighbours": neighbours_cache,
    }


def _structures_directory() -> Path:
    import os

    value = os.environ.get("PROTEIN_AUDIT_STRUCTURES")
    return Path(value) if value else ROOT / "assets" / "structures"


def _corrected_structural_term(profile, neighbours, source, target, modules) -> float:
    """The structural term with its indexing corrected.

    ``potential_str`` looks neighbours up with ``prof.iloc[i]`` while
    ``extract_3Dscores`` hands it one-based sequence positions - it asserts
    them against ``seq[vpos - 1]``. Positional indexing of a one-based label
    therefore reads the row *after* each neighbour, and raises outright when a
    neighbour is the C-terminal residue, which is what drops 270 campaign
    variants.

    This is the same formula and the same potential, with the neighbour row
    looked up by its label. It is not the published tool, which is why both
    are scored and reported.
    """
    table, potential = profile.profile, modules["pot2"]
    total = 0.0
    for entry in neighbours:
        position = int(entry[1:])
        if position not in table.index:
            continue
        row = table.loc[position]
        for residue in AMINO_ACIDS:
            total -= row[residue] * (
                potential[target, residue] - potential[source, residue]
            )
    return total


def _score(
    context, variant_index: int, source: str, target: str, modules,
    corrected: bool = False,
) -> float:
    """DDGun3D, assembled from its parts so the profile can be padded."""
    funcs_3d, funcs_seq = modules["funcs_3d"], modules["funcs_seq"]
    name, position = context["name"], str(variant_index)
    mutation = (source, position, target)
    key = (name, mutation)
    if key not in context["neighbours"]:
        neighbours, _ = funcs_3d.get_intorno_seqpin_seqpout_fase_2(
            name, [[mutation]], CONTACT_RADIUS_ANGSTROM,
            context["renumber"], context["structure_path"],
        )
        context["neighbours"][key] = neighbours[key]
    access = funcs_3d.get_accessibility_fromseqnum(
        name, [[mutation]], context["access_path"], context["renumber"]
    )
    substitution = _Substitution(source, target, variant_index)
    sequence_scores = funcs_seq.extract_SEQscores1(
        substitution, context["profile"], modules["pot1"], modules["sMat"], modules["kd"]
    )
    if corrected:
        structural = _corrected_structural_term(
            context["plain"], context["neighbours"][key], source, target, modules
        )
    else:
        structural = funcs_seq.extract_3Dscores(
            source, target, position, None, context["plain"].profile,
            modules["pot2"], modules["sMat"], 0.0, context["neighbours"][key],
        )
    relative = float(access[key]) / 100
    return funcs_seq.combine_scores_3d(*sequence_scores, structural, relative)


def main() -> int:
    if not MAPPING.is_file():
        raise SystemExit(
            f"{MAPPING} not found; run scripts/build_structure_mapping_0_27.py"
        )
    modules = _import_ddgun()
    mapping = json.loads(MAPPING.read_text(encoding="utf-8"))
    variants = _campaign_variants()
    log(f"  {len(variants)} campaign variants, "
        f"{len(mapping['parents'])} parents with a verified structure mapping")

    scores: dict[str, Any] = {}
    skipped: dict[str, int] = {}
    equivalence: list[dict[str, Any]] = []
    substituted_total = 0

    with tempfile.TemporaryDirectory(prefix="protein-audit-ddgun3d-") as scratch:
        workspace = Path(scratch)
        for accession, entry in sorted(mapping["parents"].items()):
            context = _structure_context(accession, entry, modules, workspace)
            if context is None:
                skipped["no_usable_structure"] = skipped.get("no_usable_structure", 0) + 1
                continue
            substituted_total += context["substituted_rows"]
            wanted = [
                (key, value) for key, value in variants.items()
                if value["accession"] == accession
            ]
            scored_here = 0
            for key, variant in sorted(wanted):
                mapped = entry["positions"].get(str(variant["position"]))
                if mapped is None:
                    skipped["position_not_in_structure"] = (
                        skipped.get("position_not_in_structure", 0) + 1
                    )
                    continue
                index = context["chain_index"].get(mapped["author_number"])
                if index is None:
                    skipped["residue_not_in_chain_order"] = (
                        skipped.get("residue_not_in_chain_order", 0) + 1
                    )
                    continue
                # The guard: the structure's own residue must be the wild type.
                if context["sequence"][index - 1] != variant["source_aa"]:
                    skipped["wild_type_mismatch"] = (
                        skipped.get("wild_type_mismatch", 0) + 1
                    )
                    continue
                try:
                    corrected = _score(
                        context, index, variant["source_aa"], variant["target_aa"],
                        modules, corrected=True,
                    )
                except Exception as error:  # noqa: BLE001
                    skipped[f"failed_{type(error).__name__}"] = (
                        skipped.get(f"failed_{type(error).__name__}", 0) + 1
                    )
                    continue
                try:
                    value = _score(
                        context, index, variant["source_aa"], variant["target_aa"],
                        modules,
                    )
                except IndexError:
                    # The published indexing raises when a neighbour is the
                    # C-terminal residue. Recorded, not silently dropped.
                    value = None
                    skipped["as_published_terminal_neighbour"] = (
                        skipped.get("as_published_terminal_neighbour", 0) + 1
                    )
                scores[key] = {
                    **{k: v for k, v in variant.items() if k != "measured"},
                    "ddgun_3d": None if value is None else float(value),
                    "ddgun_3d_corrected": float(corrected),
                    "measured": variant["measured"],
                    "pdb_id": entry["pdb_id"], "chain": entry["chain"],
                    "chain_index": index,
                }
                scored_here += 1

                # Interior positions only: padding cannot change them, so the
                # package's own entry point must agree exactly.
                if (value is not None and len(equivalence) < EQUIVALENCE_CHECKS
                        and 3 <= index <= context["observed"] - 3):
                    try:
                        reference = modules["ddgun_3d"](
                            _Substitution(
                                variant["source_aa"], variant["target_aa"], index
                            ),
                            context["profile_path"], context["structure_path"],
                            entry["chain"], context["access_path"],
                        )
                    except Exception:  # noqa: BLE001
                        reference = None
                    if reference is not None:
                        equivalence.append({
                            "variant": key, "assembled": float(value),
                            "entry_point": float(reference),
                            "difference": abs(float(value) - float(reference)),
                        })
            log(f"    {accession} {entry['pdb_id']}:{entry['chain']}  "
                f"scored {scored_here}")

    if not equivalence:
        raise SystemExit(
            "no interior position could be checked against ddgun_3d; the "
            "assembled pipeline is unverified and must not be trusted"
        )
    worst = max(entry["difference"] for entry in equivalence)
    log("")
    log(f"  equivalence to ddgun_3d on {len(equivalence)} interior positions: "
        f"worst difference {worst:.2e}")
    if worst > EQUIVALENCE_TOLERANCE:
        raise SystemExit(
            f"the assembled pipeline disagrees with ddgun_3d by {worst}; "
            "it is not DDGun3D and the comparison would be invalid"
        )

    signs = {}
    for column in ("ddgun_3d", "ddgun_3d_corrected"):
        check = [
            entry for entry in scores.values()
            if entry["split"] == "not_held"
            and "delta_delta_g" in entry["measured"]
            and entry[column] is not None
        ]
        value = _spearman(
            [entry[column] for entry in check],
            [entry["measured"]["delta_delta_g"] for entry in check],
        )
        if value is None:
            raise SystemExit("not enough non-held variants to verify " + column)
        agrees = (value < 0) == (EXPECTED_SIGN_AGAINST_DELTA_DELTA_G < 0)
        signs[column] = {
            "variants": len(check),
            "spearman_against_delta_delta_g": value,
            "agrees_with_documentation": agrees,
        }
        state = "as documented" if agrees else "CONTRADICTS"
        log("  sign check " + column + ": " + str(len(check))
            + " non-held variants, Spearman " + format(value, "+.4f")
            + " (" + state + ")")
        if not agrees:
            raise SystemExit(column + " sign contradicts the documentation")

    payload = {
        "schema_version": "protein-audit-ddgun3d-scores/1.0",
        "method": {
            "name": "DDGun3D (structure)",
            "citation": "Montanucci et al., BMC Bioinformatics 2019, "
                        "doi:10.1186/s12859-019-2923-1",
            "package": "ddgun 0.0.2 (PyPI, MIT)",
            "contact_radius_angstrom": CONTACT_RADIUS_ANGSTROM,
            "accessibility": (
                f"Biopython Shrake-Rupley, normalised by the {ACCESSIBILITY_SCALE} "
                "maximum-accessibility scale shipped with Biopython, because no "
                "DSSP binary is available here"
            ),
            "profiles": (
                "sliced from the committed parent profiles at the mapped "
                "positions and renumbered over the structure's own residues, "
                "which is the numbering DDGun3D assumes"
            ),
        },
        "assembled_rather_than_called": (
            "ddgun_3d loads the profile from a path, which would undo the "
            "slicing, and inherits the potential1 window bug. The underlying "
            "functions are called directly with a padded profile, and the result "
            "is verified equal to ddgun_3d on interior positions where padding "
            "cannot matter"
        ),
        "equivalence_check": {
            "positions": len(equivalence),
            "worst_absolute_difference": worst,
            "tolerance": EQUIVALENCE_TOLERANCE,
        },
        "package_bug": (
            "extract_3Dscores parses one-based neighbour positions and hands "
            "them to potential_str, which looks them up with prof.iloc - "
            "positional indexing of a one-based label. The structural term "
            "therefore reads the row after each neighbour, and raises outright "
            "when a neighbour is the C-terminal residue. Both the published "
            "behaviour and a label-indexed correction are scored, because "
            "reporting only the degraded one would flatter this package"
        ),
        "sign_check": {
            "scope": "parents outside the held split only",
            "per_variant_column": signs,
        },
        "coverage": {
            "scored": len(scores),
            "campaign_variants": len(variants),
            "uniform_profile_rows_substituted": substituted_total,
        },
        "skipped": skipped,
        "scores": scores,
    }
    OUTPUT.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    log(f"  scored {len(scores)} of {len(variants)}; skipped {skipped or 'nothing'}")
    log(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
