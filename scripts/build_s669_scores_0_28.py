"""Score S669 with every arm, so the campaign findings can be replicated.

Every campaign-regime finding in this project comes from FireProtDB's ProTherm
subset: this package's head beats chance, DDGun beats this package, structure
adds nothing. One corpus is one corpus, and the scope note in the record says so.
S669 is the obvious second: 669 single substitutions across 94 structures,
curated by Pancotti et al. specifically to be non-redundant with the
ProTherm-derived training sets everyone uses.

"Non-redundant with S2648" is not the same as "non-redundant with what this
package trained on", which was the full 11,641-row ProTherm export. Checked
directly, **24 of the 94 S669 structures share a PDB entry with a FireProtDB
parent**, and 117 of the 669 variants sit on a protein in this package's own
train or valid split. Those are excluded from anything this package's heads are
judged on. DDGun is untrained, so it has no such exclusion and is scored
everywhere.

Two conventions, neither assumed:

**Position.** S669 numbers by PDB author numbering. Each variant is mapped to a
chain index through the observed residues, and the run records a mismatch rather
than scoring one wherever the structure's residue is not the stated wild type.

**Sign.** S669's DDG runs 499 negative to 168 positive with a mean of -0.96,
which is what a set of mostly-destabilising substitutions looks like when
positive means stabilising - the DDGun convention, and the opposite of the
FireProtDB column. That reading is checked against DDGun, whose own sign was
verified independently, and the run stops if they disagree.

Profiles are built over each structure's own chain sequence, so no UniProt
mapping is needed anywhere: the parent handed to this package's heads, the
profile handed to DDGun, and the position all use one numbering.

Run with::

    PYTHONPATH=src python scripts/build_s669_scores_0_28.py

It needs the ``profiles`` and ``ddgun`` extras and a local Swiss-Prot copy.
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import sys
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from protein_audit.constants import KYTE_DOOLITTLE
from protein_audit.first_plate import _BLOSUM62
from protein_audit.mutation_fitness import predict_mutation_fitness
from protein_audit.mutation_stability import predict_mutation_stability
from protein_audit.structure import AA3_TO_1, parse_pdb


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

RECORD = ROOT / "validation" / "s669-replication-0.28"
SOURCE = RECORD / "source" / "s669_clean_dir.csv"
PROFILES = RECORD / "s669-profiles"
OUTPUT = RECORD / "s669-scores.json"
RAW_FIREPROTDB = (
    ROOT / "validation" / "training-expansion" / "source" / "fireprotdb-protherm.csv"
)
STRUCTURES = Path(
    os.environ.get("PROTEIN_AUDIT_STRUCTURES") or (ROOT / "assets" / "structures")
)
RCSB = "https://files.rcsb.org/download/{identifier}.pdb"
E_VALUE = 1e-3
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
COLUMNS = list(AMINO_ACIDS) + ["-"]
# S669 positive means stabilising; a correct wiring shows DDGun agreeing.
EXPECTED_DDGUN_SIGN = +1


def log(message: str) -> None:
    print(message, flush=True)


def _tied_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda i: values[i])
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


def _leakage_status() -> dict[str, set[str]]:
    """Which FireProtDB split each PDB entry belongs to, if any."""
    import campaign_retrospective_0_27 as benchmark

    splits = benchmark._family_splits(benchmark._load_rows())
    status: dict[str, set[str]] = defaultdict(set)
    with RAW_FIREPROTDB.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            accession = (row.get("UNIPROTKB") or "").strip()
            if accession not in splits:
                continue
            for entry in (row.get("WWPDB") or "").replace(";", ",").split(","):
                entry = entry.strip().upper()
                if len(entry) == 4:
                    status[entry].add(splits[accession])
    return status


def _fetch(identifier: str) -> Path | None:
    STRUCTURES.mkdir(parents=True, exist_ok=True)
    path = STRUCTURES / f"{identifier}.pdb"
    if path.is_file():
        return path
    try:
        with urllib.request.urlopen(
            RCSB.format(identifier=identifier), timeout=60
        ) as response:
            path.write_bytes(response.read())
    except Exception:  # noqa: BLE001 - a missing entry is not fatal
        return None
    return path


def _chain_sequence(identifier: str, chain: str):
    """Observed standard residues of one chain, in order."""
    path = _fetch(identifier)
    if path is None:
        return None
    structure = parse_pdb(path.read_text(encoding="utf-8", errors="replace"))
    residues = structure.get("chains", {}).get(chain)
    if not residues:
        return None
    observed = []
    for residue in residues:
        if residue.get("insertion"):
            continue
        letter = AA3_TO_1.get(residue["name"])
        if letter:
            observed.append((int(residue["number"]), letter))
    return observed or None


def _profiles(sequences: dict[str, str]) -> dict[str, Path]:
    """One MSA profile per chain sequence, in DDGun's format."""
    import pyhmmer
    from pyhmmer import easel

    PROFILES.mkdir(parents=True, exist_ok=True)
    missing = {k: v for k, v in sequences.items() if not (PROFILES / f"{k}.profile").is_file()}
    if missing:
        database = Path(
            os.environ.get("PROTEIN_AUDIT_SWISSPROT")
            or (ROOT / "assets" / "swissprot" / "uniprot_sprot.fasta")
        )
        if database.suffix == ".gz":
            database = database.with_suffix("")
        if not database.is_file():
            raise SystemExit(f"Swiss-Prot not found at {database}")
        alphabet = easel.Alphabet.amino()
        log(f"  building {len(missing)} profiles ...")
        with easel.SequenceFile(
            str(database), format="fasta", digital=True, alphabet=alphabet
        ) as handle:
            targets = handle.read_block()
        queries = [
            easel.TextSequence(name=key.encode(), sequence=value).digitize(alphabet)
            for key, value in missing.items()
        ]
        results = list(pyhmmer.hmmer.phmmer(queries, targets, E=E_VALUE, cpus=0))
        for (key, sequence), hits in zip(missing.items(), results, strict=True):
            counts = [Counter() for _ in sequence]
            total = 1
            for hit in hits:
                for domain in hit.domains:
                    alignment = domain.alignment
                    position = alignment.hmm_from - 1
                    for query_char, target_char in zip(
                        alignment.hmm_sequence, alignment.target_sequence, strict=True
                    ):
                        if query_char in ".-":
                            continue
                        if 0 <= position < len(sequence):
                            residue = target_char.upper()
                            counts[position][
                                residue if residue in AMINO_ACIDS else "-"
                            ] += 1
                        position += 1
                total += 1
            for index, residue in enumerate(sequence):
                counts[index][residue] += 1
            lines = ["POS " + " ".join(COLUMNS) + " SEQ"]
            for index, residue in enumerate(sequence):
                values = " ".join(
                    f"{counts[index].get(column, 0) / total:.6f}" for column in COLUMNS
                )
                lines.append(f"{index + 1} {values} {residue}")
            (PROFILES / f"{key}.profile").write_text(
                "\n".join(lines) + "\n", encoding="utf-8"
            )
    return {key: PROFILES / f"{key}.profile" for key in sequences}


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


def _ddgun():
    import Bio.PDB.Polypeptide as polypeptide

    if not hasattr(polypeptide, "three_to_one"):
        from Bio.PDB.Polypeptide import protein_letters_3to1

        polypeptide.three_to_one = lambda r: protein_letters_3to1[r.upper()]
    _install_pkg_resources_shim()
    from ddgun.ddgun import ddgun_seq
    from ddgun.profile import Profile

    return ddgun_seq, Profile


def _padded(profile, Profile):
    """Zero rows outside the sequence, for DDGun's window arithmetic.

    ``potential1`` builds its neighbour window with zero-based arithmetic against
    a one-based index, so it raises at the first position and truncates at the
    last. Padding restores the intended window and leaves interior scores
    bit-identical; the same workaround the FireProtDB scorer uses.
    """
    import pandas

    table = profile.profile
    length = int(table.index.max())
    blank = {column: 0.0 for column in table.columns}
    if "SEQ" in table.columns:
        blank["SEQ"] = "-"
    extra = pandas.DataFrame(
        [blank, blank, blank],
        index=pandas.Index([0, length + 1, length + 2], name="POS"),
    )
    padded = Profile()
    padded.profile = pandas.concat([table, extra]).sort_index()
    return padded


class _Substitution:
    def __init__(self, aa_from: str, aa_to: str, aa_pos: int) -> None:
        self.aa_from, self.aa_to, self.aa_pos = aa_from, aa_to, aa_pos


def main() -> int:
    if not SOURCE.is_file():
        raise SystemExit(f"{SOURCE} not found; it is committed with this record")
    ddgun_seq, Profile = _ddgun()
    leakage = _leakage_status()

    rows = list(csv.DictReader(SOURCE.open(encoding="utf-8", newline="")))
    log(f"  {len(rows)} S669 variants across {len({r['PDB'] for r in rows})} chains")

    # --- sequences, and the position check --------------------------------
    sequences: dict[str, str] = {}
    index_of: dict[str, dict[int, int]] = {}
    skipped: dict[str, int] = {}
    for key in sorted({r["PDB"] for r in rows}):
        observed = _chain_sequence(key[:4], key[4:] or "A")
        if observed is None:
            skipped["no_structure"] = skipped.get("no_structure", 0) + 1
            continue
        sequences[key] = "".join(letter for _, letter in observed)
        index_of[key] = {
            number: position for position, (number, _) in enumerate(observed, start=1)
        }
    log(f"  {len(sequences)} chains resolved")

    paths = _profiles(sequences)

    scored: dict[str, Any] = {}
    loaded_profiles: dict[str, Any] = {}
    for row in rows:
        key, mutation = row["PDB"], row["MUT"]
        if key not in sequences:
            continue
        source_aa, target_aa = mutation[0], mutation[-1]
        try:
            author = int(mutation[1:-1])
        except ValueError:
            skipped["unparsed_mutation"] = skipped.get("unparsed_mutation", 0) + 1
            continue
        position = index_of[key].get(author)
        if position is None:
            skipped["position_not_observed"] = skipped.get("position_not_observed", 0) + 1
            continue
        sequence = sequences[key]
        # The guard: the structure's residue must be the stated wild type.
        if sequence[position - 1] != source_aa:
            skipped["wild_type_mismatch"] = skipped.get("wild_type_mismatch", 0) + 1
            continue
        candidate = sequence[: position - 1] + target_aa + sequence[position:]

        stability = predict_mutation_stability(sequence, candidate)
        head = stability.get("heads", {}).get("delta_delta_g")
        fitness = predict_mutation_fitness(sequence, candidate)
        if key not in loaded_profiles:
            loaded_profiles[key] = _padded(Profile(str(paths[key])), Profile)
        profile = loaded_profiles[key]
        entry = {
            "chain": key,
            "mutation": mutation,
            "position": position,
            "author_number": author,
            "source_aa": source_aa,
            "target_aa": target_aa,
            "measured_ddg": float(row["DDG"]),
            "leakage": (
                "trained" if {"train", "valid"} & leakage.get(key[:4].upper(), set())
                else "held_only" if leakage.get(key[:4].upper())
                else "clean"
            ),
            "ddgun_seq": float(ddgun_seq(_Substitution(source_aa, target_aa, position), profile)),
            "blosum62": float(_BLOSUM62.get((source_aa, target_aa), -4)),
            "hydrophobicity_shift": -abs(
                KYTE_DOOLITTLE[target_aa] - KYTE_DOOLITTLE[source_aa]
            ),
        }
        entry["mutation_stability"] = (
            float(head["beneficial_training_percentile_0_to_1"])
            if head and head.get("ranking_eligible") else None
        )
        entry["mutation_fitness"] = fitness.get("fitness_probability_0_to_1")
        scored[f"{key}|{mutation}"] = entry

    log(f"  scored {len(scored)}; skipped {skipped or 'nothing'}")

    # --- the sign check ----------------------------------------------------
    values = [e for e in scored.values()]
    observed_sign = _spearman(
        [e["ddgun_seq"] for e in values], [e["measured_ddg"] for e in values]
    )
    agrees = (observed_sign > 0) == (EXPECTED_DDGUN_SIGN > 0)
    log(f"  sign check: DDGun against S669 DDG, Spearman {observed_sign:+.4f} "
        f"({'as expected' if agrees else 'CONTRADICTS'})")
    if not agrees:
        raise SystemExit(
            "DDGun disagrees in sign with S669's DDG column; one of the two "
            "conventions is wired backwards and every comparison would invert"
        )

    counts = Counter(e["leakage"] for e in values)
    payload = {
        "schema_version": "protein-audit-s669-scores/1.0",
        "source": {
            "dataset": "S669",
            "citation": "Pancotti et al., Briefings in Bioinformatics 2022, "
                        "doi:10.1093/bib/bbab555",
            "obtained_from": (
                "data_all/testing/s669_clean_dir.csv in Kuhlman-Lab/ThermoMPNN "
                "(MIT), committed with this record"
            ),
            "rows": len(rows),
        },
        "conventions": {
            "s669_ddg": "positive is stabilising",
            "evidence": (
                "499 of 669 values are negative with a mean of -0.96, which is a "
                "mostly-destabilising set under that reading, and DDGun agrees in "
                "sign at Spearman "
                f"{observed_sign:+.4f}"
            ),
            "position": (
                "PDB author numbering, mapped to chain index through the observed "
                "residues; every scored variant's wild type matches the structure"
            ),
        },
        "leakage": {
            "definition": (
                "a S669 chain whose PDB entry belongs to a FireProtDB parent in "
                "this package's train or valid split is 'trained'; one belonging "
                "only to a held parent is 'held_only'; otherwise 'clean'"
            ),
            "variants": dict(counts),
            "note": (
                "this package's heads may only be read on 'clean'. DDGun is "
                "untrained and is read everywhere"
            ),
        },
        "sign_check": {
            "spearman_ddgun_against_measured": observed_sign,
            "expected_sign": EXPECTED_DDGUN_SIGN,
            "agrees": agrees,
        },
        "skipped": skipped,
        "scores": scored,
    }
    OUTPUT.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8",
    )
    log(f"  leakage: {dict(counts)}")
    log(f"wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
