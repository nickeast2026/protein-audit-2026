"""Local, reproducible import of InterProScan TSV annotations."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path
from typing import Any

from .models import Annotation, MetricResult, SequenceRecord


INTERPRO_TSV_COLUMNS = (
    "sequence_id", "sequence_md5", "sequence_length", "analysis",
    "signature_accession", "signature_description", "start", "end", "score",
    "status", "date", "interpro_accession", "interpro_description",
    "go_terms", "pathways",
)


def _optional(value: str) -> str | None:
    stripped = value.strip()
    return None if stripped in {"", "-"} else stripped


@lru_cache(maxsize=4)
def _parse_interpro_text(text: str) -> dict[str, list[dict[str, Any]]]:
    by_sequence: dict[str, list[dict[str, Any]]] = {}
    for line_number, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip() or raw.startswith("#"):
            continue
        fields = raw.rstrip("\r\n").split("\t")
        if fields[0].strip().lower() in {"protein_accession", "sequence_id"}:
            continue
        if len(fields) < 13:
            raise ValueError(
                f"InterProScan TSV line {line_number} has {len(fields)} columns; expected at least 13"
            )
        fields.extend([""] * (len(INTERPRO_TSV_COLUMNS) - len(fields)))
        record = dict(zip(INTERPRO_TSV_COLUMNS, fields[: len(INTERPRO_TSV_COLUMNS)], strict=True))
        try:
            length = int(record["sequence_length"])
            start = int(record["start"])
            end = int(record["end"])
        except ValueError as exc:
            raise ValueError(f"InterProScan TSV line {line_number} has invalid coordinates") from exc
        if length < 1 or not 1 <= start <= end <= length:
            raise ValueError(f"InterProScan TSV line {line_number} has out-of-range coordinates")
        parsed = {
            "sequence_id": record["sequence_id"].strip(),
            "sequence_md5": record["sequence_md5"].strip().upper(),
            "sequence_length": length,
            "analysis": record["analysis"].strip(),
            "signature_accession": record["signature_accession"].strip(),
            "signature_description": _optional(record["signature_description"]),
            "start": start,
            "end": end,
            "score": _optional(record["score"]),
            "status": _optional(record["status"]),
            "date": _optional(record["date"]),
            "interpro_accession": _optional(record["interpro_accession"]),
            "interpro_description": _optional(record["interpro_description"]),
            "go_terms": _optional(record["go_terms"]),
            "pathways": _optional(record["pathways"]),
        }
        if not parsed["sequence_id"] or not parsed["analysis"] or not parsed["signature_accession"]:
            raise ValueError(f"InterProScan TSV line {line_number} is missing a required identifier")
        by_sequence.setdefault(str(parsed["sequence_id"]), []).append(parsed)
    if not by_sequence:
        raise ValueError("InterProScan TSV contains no match rows")
    return by_sequence


@lru_cache(maxsize=4)
def _load_interpro_path(path: str, modified_ns: int, size: int) -> dict[str, list[dict[str, Any]]]:
    del modified_ns, size
    return _parse_interpro_text(Path(path).read_text(encoding="utf-8-sig"))


def load_interpro_tsv(path: str | Path) -> dict[str, list[dict[str, Any]]]:
    source = Path(path).resolve()
    if not source.is_file():
        raise ValueError(f"InterProScan TSV file does not exist: {source}")
    stat = source.stat()
    return _load_interpro_path(str(source), stat.st_mtime_ns, stat.st_size)


def _candidate_identifiers(identifier: str) -> list[str]:
    values = [identifier]
    parts = identifier.split("|")
    if len(parts) >= 3:
        values.extend([parts[1], parts[2]])
    return list(dict.fromkeys(values))


def interpro_evidence(
    record: SequenceRecord,
    interpro_tsv_path: str | None,
) -> tuple[list[MetricResult], list[Annotation]]:
    if not interpro_tsv_path:
        return [], []
    library = load_interpro_tsv(interpro_tsv_path)
    matched_identifier = next(
        (identifier for identifier in _candidate_identifiers(record.identifier) if identifier in library),
        None,
    )
    if matched_identifier is None:
        return [MetricResult(
            metric_id="interpro_domain_analysis",
            label="Imported InterProScan signature analysis",
            value={
                "status": "not_found",
                "query_identifiers": _candidate_identifiers(record.identifier),
                "accepted_hits": [],
                "interpro_entries": [],
                "pfam_hits": [],
            },
            unit=None,
            method="exact query-identifier lookup in a user-supplied local InterProScan TSV",
            applicability="missing TSV rows mean not analyzed or not matched, not absence of domains",
            evidence_level="local imported analysis status",
            citation_keys=("interpro2021",),
            notes="No remote request was made by Protein Audit.",
        )], []
    hits = library[matched_identifier]
    expected_md5 = hashlib.md5(record.sequence.encode("ascii"), usedforsecurity=False).hexdigest().upper()
    lengths = {int(hit["sequence_length"]) for hit in hits}
    md5_values = {str(hit["sequence_md5"]) for hit in hits if hit["sequence_md5"]}
    if lengths != {len(record.sequence)}:
        raise ValueError(
            f"InterProScan sequence length mismatch for {record.identifier}: TSV {sorted(lengths)}, FASTA {len(record.sequence)}"
        )
    if md5_values and md5_values != {expected_md5}:
        raise ValueError(f"InterProScan sequence MD5 mismatch for {record.identifier}")
    deduplicated: dict[tuple[str, str, int, int, str], dict[str, Any]] = {}
    for hit in hits:
        key = (
            str(hit["analysis"]), str(hit["signature_accession"]),
            int(hit["start"]), int(hit["end"]), str(hit.get("interpro_accession") or ""),
        )
        deduplicated[key] = hit
    accepted = sorted(
        deduplicated.values(),
        key=lambda item: (int(item["start"]), int(item["end"]), str(item["analysis"]), str(item["signature_accession"])),
    )
    interpro_entries = sorted({
        (str(hit["interpro_accession"]), str(hit.get("interpro_description") or ""))
        for hit in accepted if hit.get("interpro_accession")
    })
    pfam_hits = [hit for hit in accepted if str(hit["analysis"]).lower() == "pfam"]
    annotations = [
        Annotation(
            annotation_id=f"interpro.{str(hit['analysis']).lower()}.{hit['signature_accession']}",
            category="domain/family signature",
            label=str(
                hit.get("interpro_description")
                or hit.get("signature_description")
                or hit["signature_accession"]
            ),
            description=(
                f"Imported {hit['analysis']} signature {hit['signature_accession']}"
                + (f" integrated as {hit['interpro_accession']}" if hit.get("interpro_accession") else "")
                + "."
            ),
            start=int(hit["start"]),
            end=int(hit["end"]),
            matched_sequence=record.sequence[int(hit["start"]) - 1 : int(hit["end"])],
            confidence="medium",
            evidence_level="imported InterProScan member-database signature",
            citation_keys=("interpro2021",),
            details=hit,
        )
        for hit in accepted
    ]
    metric = MetricResult(
        metric_id="interpro_domain_analysis",
        label="Imported InterProScan signature analysis",
        value={
            "status": "matched",
            "matched_identifier": matched_identifier,
            "accepted_hits": accepted,
            "interpro_entries": [
                {"accession": accession, "description": description}
                for accession, description in interpro_entries
            ],
            "pfam_hits": pfam_hits,
        },
        unit=None,
        method="validated sequence MD5/length plus local InterProScan TSV signature import",
        applicability="family/domain/site hypotheses; exact activity and substrate specificity remain unresolved",
        evidence_level="imported InterProScan member-database signatures",
        citation_keys=("interpro2021",),
        notes="The TSV is local input; Protein Audit made no remote request.",
    )
    return [metric], annotations
