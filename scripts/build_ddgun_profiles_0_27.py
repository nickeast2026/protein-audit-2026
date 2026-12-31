"""Build the MSA profiles DDGun needs for the held campaign parents.

DDGun's sequence method is untrained, but it is not profile-free: every one of
its three terms multiplies by the frequency of a residue at that position in a
multiple alignment. Without a profile it cannot run at all, so a comparison
against DDGun starts here.

The published DDGun builds profiles with HHblits against UniClust30. That is a
multi-gigabyte asset, so this uses **Swiss-Prot** searched with phmmer through
``pyhmmer``, which is 94 MB and installs as a wheel. Shallower profiles are the
obvious risk: they would weaken DDGun and flatter this package's own head, which
is the wrong direction for a comparison to be biased in. The profile depth
actually achieved is therefore recorded per parent, and
``scripts/score_ddgun_0_27.py`` reports how sensitive the ranking is to it.

The profiles themselves are small - one row per residue, twenty-one columns -
so they are committed with the validation record. Swiss-Prot is not: it stays an
external development asset under ``STORAGE_POLICY.md``, located by
``PROTEIN_AUDIT_SWISSPROT`` or ``assets/swissprot`` beside the repository.

Run with::

    PYTHONPATH=src python scripts/build_ddgun_profiles_0_27.py

It needs ``pyhmmer``; the runtime does not, and nothing in ``protein_audit``
imports it.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

OUTPUT = ROOT / "validation" / "campaign-retrospective-0.27" / "ddgun-profiles"
SWISSPROT_VARIABLE = "PROTEIN_AUDIT_SWISSPROT"
SWISSPROT_FALLBACK = ROOT / "assets" / "swissprot" / "uniprot_sprot.fasta.gz"

# A standard homology cutoff for profile construction, stated rather than tuned.
E_VALUE = 1e-3
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
COLUMNS = list(AMINO_ACIDS) + ["-"]


def log(message: str) -> None:
    print(message, flush=True)


def _digest(path: Path) -> str:
    """Chunked, because the database is hundreds of megabytes."""
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            sha.update(block)
    return sha.hexdigest()


def _swissprot() -> tuple[Path, Path]:
    """The archive kept for provenance, and the plain FASTA the search reads.

    Easel shells out to gzip for compressed input, which fails on a path
    containing spaces - and this repository lives under one. The archive is
    therefore expanded once beside itself and the search reads that.
    """
    value = os.environ.get(SWISSPROT_VARIABLE)
    archive = Path(value) if value else SWISSPROT_FALLBACK
    if not archive.is_file():
        raise SystemExit(
            f"Swiss-Prot not found at {archive}. Set {SWISSPROT_VARIABLE} or "
            "place uniprot_sprot.fasta.gz in assets/swissprot/. It is an "
            "external development asset and is never downloaded at runtime."
        )
    expanded = archive.with_suffix("") if archive.suffix == ".gz" else archive
    if not expanded.is_file():
        import gzip
        import shutil

        log(f"  expanding {archive.name} once for the search ...")
        with gzip.open(archive, "rb") as source, expanded.open("wb") as target:
            shutil.copyfileobj(source, target, 1 << 20)
    return archive, expanded


def _campaign_parents() -> dict[str, dict[str, str]]:
    """Every parent carrying an eligible campaign, with the split it belongs to.

    Non-held parents are built too, and only for one purpose: DDGun's output is
    a free energy of unfolding, so positive means stabilising, which is the
    opposite of the FireProtDB column's convention. Reading that off the
    documentation is not the same as checking it, and an inverted sign would
    turn the comparison upside down. The check runs on parents this package's
    heads already trained on, so it costs no held information.
    """
    import campaign_retrospective_0_27 as benchmark

    rows = benchmark._load_rows()
    splits = benchmark._family_splits(rows)
    parents: dict[str, dict[str, str]] = {}
    for endpoint in benchmark.ENDPOINTS:
        for campaign in benchmark._campaigns(rows, splits, endpoint):
            if not benchmark._eligible(campaign, "all", 10):
                continue
            accession = campaign["accession"]
            entry = parents.setdefault(
                accession,
                {
                    "sequence": campaign["variants"][0]["parent"],
                    "split": "held" if campaign["split"] == "test" else "not_held",
                },
            )
            if campaign["split"] == "test":
                entry["split"] = "held"
    return dict(sorted(parents.items()))


def _profile_from_hits(query: str, aligned: list[tuple[int, str]]) -> list[dict[str, float]]:
    """Residue frequencies per query position, in DDGun's profile convention.

    ``aligned`` holds ``(query_index, residue)`` pairs gathered from every domain
    alignment. The query counts itself, matching ``Profile.from_msa`` where the
    first row of the alignment is the query.
    """
    counts: list[Counter] = [Counter() for _ in query]
    for index, residue in aligned:
        counts[index][residue] += 1
    for index, residue in enumerate(query):
        counts[index][residue] += 1
    return counts


def main() -> int:
    try:
        import pyhmmer
        from pyhmmer import easel, plan7
    except ImportError:
        raise SystemExit(
            "pyhmmer is required to build profiles: pip install pyhmmer. "
            "It is a development dependency; the runtime does not use it."
        )

    archive, database = _swissprot()
    parents = _campaign_parents()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    held = sum(1 for entry in parents.values() if entry["split"] == "held")
    log(f"  {len(parents)} campaign parents ({held} held, {len(parents) - held} "
        f"for the sign check), database {database.name}")

    alphabet = easel.Alphabet.amino()
    log("  loading Swiss-Prot ...")
    started = time.perf_counter()
    with easel.SequenceFile(
        str(database), format="fasta", digital=True, alphabet=alphabet
    ) as handle:
        targets = handle.read_block()
    log(f"    {len(targets):,} sequences in {time.perf_counter() - started:.1f}s")

    queries = [
        easel.TextSequence(
            name=accession.encode(), sequence=entry["sequence"]
        ).digitize(alphabet)
        for accession, entry in parents.items()
    ]

    log("  searching ...")
    started = time.perf_counter()
    results = list(pyhmmer.hmmer.phmmer(queries, targets, E=E_VALUE, cpus=0))
    log(f"    done in {time.perf_counter() - started:.1f}s")

    manifest: dict[str, Any] = {}
    for (accession, entry), hits in zip(parents.items(), results, strict=True):
        sequence = entry["sequence"]
        aligned: list[tuple[int, str]] = []
        sequences = 1  # the query itself
        for hit in hits:
            for domain in hit.domains:
                alignment = domain.alignment
                position = alignment.hmm_from - 1
                for query_char, target_char in zip(
                    alignment.hmm_sequence, alignment.target_sequence, strict=True
                ):
                    if query_char in ".-":
                        continue  # an insertion in the target, not a query position
                    if 0 <= position < len(sequence):
                        residue = target_char.upper()
                        aligned.append(
                            (position, residue if residue in AMINO_ACIDS else "-")
                        )
                    position += 1
            sequences += 1

        counts = _profile_from_hits(sequence, aligned)
        lines = ["POS " + " ".join(COLUMNS) + " SEQ"]
        for index, residue in enumerate(sequence):
            row = counts[index]
            values = " ".join(
                f"{row.get(column, 0) / sequences:.6f}" for column in COLUMNS
            )
            lines.append(f"{index + 1} {values} {residue}")
        path = OUTPUT / f"{accession}.profile"
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

        # Depth is the number of aligned sequences; coverage is the share of
        # positions that saw any homologue at all. A shallow profile is not an
        # error, but it must be visible when the comparison is read.
        covered = sum(1 for index in range(len(sequence)) if counts[index].total() > 1)
        manifest[accession] = {
            "split": entry["split"],
            "length": len(sequence),
            "sequences_in_profile": sequences,
            "positions_with_a_homologue": covered,
            "coverage": covered / len(sequence),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        log(f"    {accession}  {entry['split']:<8s} length {len(sequence):>5d}  "
            f"depth {sequences:>6d}  coverage {covered / len(sequence):.3f}")

    payload = {
        "schema_version": "protein-audit-ddgun-profiles/1.0",
        "purpose": (
            "MSA profiles for the held campaign parents, without which DDGun's "
            "sequence method cannot be evaluated at all"
        ),
        "database": {
            "name": "UniProtKB/Swiss-Prot",
            "file": archive.name,
            "bytes": archive.stat().st_size,
            "sha256": _digest(archive),
            "sequences": len(targets),
        },
        "search": {
            "tool": f"pyhmmer {pyhmmer.__version__} phmmer",
            "e_value": E_VALUE,
        },
        "deviation_from_published_ddgun": (
            "published DDGun profiles come from HHblits against UniClust30; "
            "these come from phmmer against Swiss-Prot, which is 94 MB rather "
            "than multiple gigabytes. Shallower profiles would weaken DDGun and "
            "so flatter this package, which is why depth and coverage are "
            "recorded per parent and the scoring script reports the sensitivity"
        ),
        "parents": manifest,
    }
    path = OUTPUT / "profile-manifest.json"
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    depths = [entry["sequences_in_profile"] for entry in manifest.values()]
    log("")
    log(f"  depth: min {min(depths)}, median {sorted(depths)[len(depths) // 2]}, "
        f"max {max(depths)}")
    log(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
