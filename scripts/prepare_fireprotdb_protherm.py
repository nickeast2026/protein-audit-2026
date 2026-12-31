"""Prepare a compact, sequence-validated FireProtDB/ProTherm training table.

The official FireProtDB CSV intentionally does not repeat full source sequences for
every mutant.  This script resolves the linked UniProt accessions in bounded batches,
checks that the stated wild-type residue is present at the stated position, applies
the single substitution, and retains the assay conditions beside each endpoint.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Iterable


CANONICAL = frozenset("ACDEFGHIKLMNPQRSTVWY")
ACCESSION_RE = re.compile(r"[A-Z0-9]+(?:-[0-9]+)?")
SUBSTITUTION_RE = re.compile(r"^([ACDEFGHIKLMNPQRSTVWY])(\d+)([ACDEFGHIKLMNPQRSTVWY])$")
FIELDS = (
    "experiment_id", "accession", "parent_sequence", "candidate_sequence",
    "mutation", "position", "source_aa", "target_aa", "delta_tm_c",
    "delta_delta_g_kcal_mol", "ph", "temperature_c", "method", "protein",
    "organism", "interpro", "publication_doi", "publication_pmid",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _accessions(value: str) -> list[str]:
    return list(dict.fromkeys(ACCESSION_RE.findall(value.upper())))


def _parse_fasta(text: str) -> dict[str, str]:
    records: dict[str, str] = {}
    accession: str | None = None
    sequence: list[str] = []
    for line in text.splitlines():
        if line.startswith(">"):
            if accession is not None:
                records[accession] = "".join(sequence).upper()
            token = line[1:].split(maxsplit=1)[0]
            pieces = token.split("|")
            accession = pieces[1] if len(pieces) >= 3 else pieces[0]
            sequence = []
        elif accession is not None:
            sequence.append(line.strip())
    if accession is not None:
        records[accession] = "".join(sequence).upper()
    return records


def _read_fasta(path: Path) -> dict[str, str]:
    return _parse_fasta(path.read_text(encoding="utf-8")) if path.exists() else {}


def _write_fasta(path: Path, sequences: dict[str, str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for accession in sorted(sequences):
            handle.write(f">{accession}\n")
            sequence = sequences[accession]
            for start in range(0, len(sequence), 80):
                handle.write(sequence[start : start + 80] + "\n")


def _batches(values: list[str], size: int) -> Iterable[list[str]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def _download_uniprot(accessions: list[str], cache: dict[str, str]) -> dict[str, str]:
    missing = [value for value in sorted(set(accessions)) if value not in cache]
    for number, batch in enumerate(_batches(missing, 75), start=1):
        query = " OR ".join(f"accession:{value}" for value in batch)
        url = "https://rest.uniprot.org/uniprotkb/stream?" + urllib.parse.urlencode({
            "compressed": "false", "format": "fasta", "query": f"({query})",
        })
        request = urllib.request.Request(
            url, headers={"User-Agent": "Protein-Audit-training-preparation/1.0"}
        )
        error: Exception | None = None
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=90) as response:
                    cache.update(_parse_fasta(response.read().decode("utf-8")))
                error = None
                break
            except Exception as exc:  # pragma: no cover - network behavior
                error = exc
                time.sleep(2 ** attempt)
        if error is not None:
            raise RuntimeError(f"UniProt batch {number} failed") from error
        print(f"UniProt batch {number}: requested {len(batch)}, cache now {len(cache)}")
    return cache


def _finite(value: str, *, lower: float, upper: float) -> str:
    if not value.strip():
        return ""
    try:
        number = float(value)
    except ValueError:
        return ""
    return str(number) if math.isfinite(number) and lower <= number <= upper else ""


def prepare(source: Path, sequence_cache: Path, output: Path, *, offline: bool) -> dict[str, object]:
    with source.open(encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))
    requested_accessions = [
        accession
        for row in raw_rows if SUBSTITUTION_RE.fullmatch(str(row.get("SUBSTITUTION") or ""))
        for accession in _accessions(str(row.get("UNIPROTKB") or ""))
    ]
    sequences = _read_fasta(sequence_cache)
    if not offline:
        _download_uniprot(requested_accessions, sequences)
        _write_fasta(sequence_cache, sequences)

    skipped: Counter[str] = Counter()
    retained: list[dict[str, str | int]] = []
    for row in raw_rows:
        mutation = str(row.get("SUBSTITUTION") or "")
        match = SUBSTITUTION_RE.fullmatch(mutation)
        if not match or row.get("INSERTION") or row.get("DELETION"):
            skipped["not_a_single_substitution"] += 1
            continue
        delta_tm = _finite(str(row.get("DTM") or ""), lower=-50.0, upper=50.0)
        delta_delta_g = _finite(str(row.get("DDG") or ""), lower=-30.0, upper=30.0)
        if not delta_tm and not delta_delta_g:
            skipped["no_supported_endpoint"] += 1
            continue
        source_aa, position_text, target_aa = match.groups()
        position = int(position_text)
        matches: list[tuple[str, str]] = []
        for accession in _accessions(str(row.get("UNIPROTKB") or "")):
            sequence = sequences.get(accession)
            if (
                sequence and set(sequence) <= CANONICAL and position <= len(sequence)
                and sequence[position - 1] == source_aa
            ):
                matches.append((accession, sequence))
        unique_sequences = {sequence for _, sequence in matches}
        if not matches:
            skipped["no_sequence_or_residue_mismatch"] += 1
            continue
        if len(unique_sequences) > 1:
            skipped["ambiguous_accession_sequence"] += 1
            continue
        accession, parent = sorted(matches)[0]
        candidate = parent[: position - 1] + target_aa + parent[position:]
        retained.append({
            "experiment_id": str(row.get("EXPERIMENT_ID") or ""),
            "accession": accession, "parent_sequence": parent,
            "candidate_sequence": candidate, "mutation": mutation,
            "position": position, "source_aa": source_aa, "target_aa": target_aa,
            "delta_tm_c": delta_tm, "delta_delta_g_kcal_mol": delta_delta_g,
            "ph": _finite(str(row.get("PH") or ""), lower=0.0, upper=14.0),
            "temperature_c": _finite(
                str(row.get("EXP_TEMPERATURE") or ""), lower=-20.0, upper=150.0
            ),
            "method": str(row.get("MEASURE") or ""),
            "protein": str(row.get("PROTEIN") or ""),
            "organism": str(row.get("ORGANISM") or ""),
            "interpro": str(row.get("INTERPRO") or ""),
            "publication_doi": str(row.get("PUBLICATION_DOI") or ""),
            "publication_pmid": str(row.get("PUBLICATION_PMID") or ""),
        })
    output.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(output, "wt", encoding="utf-8", newline="", compresslevel=9) as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(retained)
    return {
        "schema_version": "protein-audit-fireprotdb-preparation/1.0",
        "source_file": source.name, "source_bytes": source.stat().st_size,
        "source_sha256": _sha256(source), "sequence_cache_file": sequence_cache.name,
        "sequence_cache_count": len(sequences), "requested_accession_count": len(set(requested_accessions)),
        "source_row_count": len(raw_rows), "retained_row_count": len(retained),
        "retained_parent_count": len({str(row["accession"]) for row in retained}),
        "delta_tm_row_count": sum(bool(row["delta_tm_c"]) for row in retained),
        "delta_delta_g_row_count": sum(bool(row["delta_delta_g_kcal_mol"]) for row in retained),
        "skipped": dict(skipped), "output_bytes": output.stat().st_size,
        "sign_convention": {
            "delta_tm_c": "positive is stabilizing",
            "delta_delta_g_kcal_mol": "negative is stabilizing (FireProtDB convention)",
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--uniprot-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    manifest = prepare(
        args.input, args.uniprot_cache, args.output, offline=args.offline
    )
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline=""
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
